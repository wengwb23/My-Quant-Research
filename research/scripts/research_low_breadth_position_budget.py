"""Monthly low-breadth exposure budgets on two frozen selection universes.

No intramonth exits, new ranking, or fitted cash threshold. All account costs real.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import ledger
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_low_breadth_position_budget_results'
PREV=ROOT/'research/results/research_low_breadth_resilience_accounts_results'
STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'etf_dashboard_backtest_results'
RULES=['原配置','波动预算','趋势预算','趋势同仓位对照','趋势加波动','低广度半仓']
POOLS=['原行业池','广指数池']


def account_metrics(values,output,k,dates,rf,market):
    r=pd.Series(values,index=dates).pct_change(fill_method=None)
    daily_rf=rf.reindex(dates);ex=r-daily_rf
    z=pd.concat([ex.rename('y'),(market.reindex(dates)-daily_rf).rename('x')],axis=1).iloc[1:].dropna()
    beta,alpha=np.polyfit(z.x,z.y,1) if len(z)>2 else (np.nan,np.nan)
    curve=np.r_[10000.,values];draw=curve/np.maximum.accumulate(curve)-1
    t=int(draw.argmin());peak=int(np.flatnonzero(curve[:t+1]==curve[:t+1].max())[-1])
    hits=np.flatnonzero(curve[t+1:]>=curve[peak]);repair=int(hits[0]+1) if len(hits) else None
    elapsed=(dates[-1]-dates[0]).days;first=int(output[7][k])
    return dict(start=str(dates[0].date()),end=str(dates[-1].date()),first_trade=str(dates[first].date()) if first>=0 else None,
        final=values[-1],net_return=values[-1]/10000-1,cagr=(values[-1]/10000)**(365.25/elapsed)-1,
        volatility=r.std()*np.sqrt(252),sharpe=ex.mean()/ex.std()*np.sqrt(252) if ex.notna().sum()==len(dates)-1 and r.std()>1e-12 else np.nan,
        alpha=alpha*252,beta=beta,regression_observations=len(z),regression_first=str(z.index.min().date()) if len(z) else None,
        max_drawdown=draw[t],peak=str(dates[max(0,peak-1)].date()),trough=str(dates[max(0,t-1)].date()),peak_to_trough_trading_days=t-peak,
        recovery=str(dates[t+repair-1].date()) if repair is not None else None,recovery_trading_days=repair,
        peak_to_recovery_trading_days=t-peak+repair if repair is not None else None,
        unrecovered_observation_days=len(values)-t if repair is None and draw[t]<0 else None,
        turnover=output[2][k]/(2*np.mean(values)),orders=int(output[3][k]),fees=output[1][k],
        rebalance_days=int(output[4][k]),rebalance_per_year=output[4][k]*365.25/elapsed)


def main():
    OUT.mkdir(exist_ok=True)
    fee_policy=json.loads((ROOT/'etf_fee_policy.json').read_text())
    assert fee_policy['commission_rate_each_side']==.0005 and fee_policy['minimum_commission_cny_per_order']==5 and fee_policy['strategy_simulated_sell_stamp_duty_rate']==0
    protocol=dict(selection='Two frozen target sets: original S001 industry selections, and last study broad A-share index lowvol control. Their high-B branches identical; do not select new ETFs.',
        scope='Monthly exposure only in original archived B<.7; current monthend prices for budgets, next monthly firstsession close execute; hold intra-month.',
        trend='T_i=(1[R_i20>0]+1[R_i60>0])/2; zero means absolute direction, not fitted stop; weight=w_i*T_i; unallocated cash.',
        vol='V=min(1,stdev(last60returns of current prescribed basket)/stdev(last20basketreturns)); weight=w_i*V, sample std, no leverage.',
        controls='Trend equal-exposure control scales all original w_i by sum(w_i*T_i); same prescribed total equity, different sleeve allocation. Additional fixed50percent low-B control.',
        combined='w_i*T_i*V only lowB; highB all rules preserve original target weights.',
        parameters='20/60 inherited known trend scales, equal votes and volatility ratio are explicit design choices, not derived optimal parameters; no grid search.',
        costs='10000CNY each independent account,100shares,rate.0005 min5 each order,ETFstamp0; double fees .001 min10; no interest on cash, no terminal sale.',
        end='2026-11-13 frozen common broad cutoff, not latest Nov25',no_live_change=True,no_new_OOS=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    months=pd.read_parquet(CACHE/'months.parquet');end=pd.Timestamp('2026-11-13')
    source={POOLS[0]:pd.read_parquet(PREV/'targets_原策略.parquet'),POOLS[1]:pd.read_parquet(PREV/'targets_广池低波.parquet')}
    codes=sorted(set().union(*[set(t.code) for t in source.values()])|{'510300.SH'})
    parts=[pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes]
    p=pd.concat(parts,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');all_days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();all_days=all_days[all_days<=end]
    adj=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(all_days)
    returns=adj.pct_change(fill_method=None)
    exposures=[];skipped=[];targets={}
    for pool,base in source.items():
        for rule in RULES:targets[pool,rule]=[]
        for r in months[months.entry.le(end)].itertuples():
            chosen=base[base.entry.eq(r.entry)]
            if chosen.empty:continue
            weights=chosen.weight.to_numpy();cs=chosen.code.to_list();i=all_days.get_loc(r.signal)
            trend=np.ones(len(chosen));vol=1.;status='not_low_breadth'
            if r.breadth<.7:
                obs=returns.iloc[max(0,i-59):i+1][cs]
                past20=(adj.loc[r.signal,cs]/adj.iloc[i-20][cs]-1).to_numpy()
                past60=(adj.loc[r.signal,cs]/adj.iloc[i-60][cs]-1).to_numpy()
                if len(obs)!=60 or not np.isfinite(obs.to_numpy()).all() or not np.isfinite(past20).all() or not np.isfinite(past60).all():
                    status='budget_unknown_original_exposure';skipped.append(dict(pool=pool,signal=r.signal,reason='missing60jointreturns_or_endpoints'))
                else:
                    trend=(past20>0).astype(float)/2+(past60>0).astype(float)/2
                    basket=obs.to_numpy()@weights
                    short=basket[-20:].std(ddof=1);long=basket.std(ddof=1)
                    vol=min(1.,long/short) if short>1e-12 else 1.
                    status='known_low_breadth'
            trend_total=float(weights@trend)
            scales={'原配置':np.ones(len(chosen)),'波动预算':np.repeat(vol,len(chosen)),
                    '趋势预算':trend,'趋势同仓位对照':np.repeat(trend_total/weights.sum(),len(chosen)),
                    '趋势加波动':trend*vol,'低广度半仓':np.repeat(.5 if r.breadth<.7 else 1.,len(chosen))}
            for rule,scale in scales.items():
                w=weights*scale
                assert w.sum()<=1+1e-10 and (w>=0).all()
                targets[pool,rule].extend(dict(entry=r.entry,signal=r.signal,code=c,weight=float(a)) for c,a in zip(cs,w))
                exposures.append(dict(pool=pool,rule=rule,signal=r.signal,entry=r.entry,breadth=r.breadth,status=status,equity_target=float(w.sum()),vol_multiplier=vol))
    targets={k:pd.DataFrame(v) for k,v in targets.items()};settings=list(targets)
    ex=pd.DataFrame(exposures);ex.to_csv(OUT/'monthly_exposure.csv',index=False);pd.DataFrame(skipped,columns=['pool','signal','reason']).to_csv(OUT/'budget_unknown.csv',index=False)
    all_targets=pd.concat([t.assign(pool=pool,rule=rule) for (pool,rule),t in targets.items()],ignore_index=True);all_targets.to_parquet(OUT/'targets.parquet',index=False)
    for pool in POOLS:
        a=ex[ex.pool.eq(pool)].pivot(index='entry',columns='rule',values='equity_target')
        assert np.allclose(a['趋势预算'],a['趋势同仓位对照'])
        high=a.index.isin(months.loc[months.breadth.ge(.7),'entry']);assert np.allclose(a.loc[high],1.)
    days=all_days[all_days>=pd.Timestamp('2010-01-01')]
    close=p.pivot(index='date',columns='ts_code',values='close').reindex(index=days,columns=codes)
    opening=p.pivot(index='date',columns='ts_code',values='open').reindex_like(close)
    marks=close.ffill()
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
    div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date)
    conflict=div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))
    div=div[~(conflict&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    SPLITS[('512040.SH','20231011')]=2.
    sp=np.ones(close.shape);rd=np.zeros(close.shape,dtype=np.int32);dv=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
    for (c,stamp),ratio in SPLITS.items():
        date=pd.Timestamp(stamp)
        if c in codes and date in days:sp[days.get_loc(date),codes.index(c)]=ratio;rd[days.get_loc(date),codes.index(c)]=ROUNDING.get((c,stamp),0)
    for row in div.itertuples():
        if row.ex_date in days:dv[days.get_loc(row.ex_date),codes.index(row.ts_code)]=row.div_cash;pay[days.get_loc(row.ex_date),codes.index(row.ts_code)]=days.searchsorted(row.pay_date)
    # Same validated engine; correct rebalance count for first actual entry after waiting cash.
    engine=(ROOT/'research/results/research_stage_execution_review_results/passive_engine.py').read_text(encoding='utf-8')
    engine=engine.replace('def simulate_passive(','def simulate_budget(')
    engine=engine.replace('skipped_actions=np.zeros','first_trade=np.full(count,-1,dtype=np.int32)\n skipped_actions=np.zeros')
    engine=engine.replace('if month>0 and orders>before and not terminal:rebals+=1','if orders>before and first_trade[s]<0:first_trade[s]=t\n     if before>0 and orders>before and not terminal:rebals+=1')
    engine=engine.replace('diagnostics,skipped_actions\n','diagnostics,skipped_actions,first_trade\n')
    ep=OUT/'budget_engine.py'
    if not ep.exists() or ep.read_text(encoding='utf-8')!=engine:ep.write_text(engine,encoding='utf-8')
    sys.path.insert(0,str(OUT));from budget_engine import simulate_budget
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(CACHE/'rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    known=pd.merge_asof(pd.DataFrame({'date':days}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf=(1+known.shift()/100)**(1/252)-1
    market=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    windows=[('2010请求',pd.Timestamp('2010-01-01'),end),('近五年',end-pd.DateOffset(years=5),end),('近三年',end-pd.DateOffset(years=3),end),('近一年',end-pd.DateOffset(years=1),end),('2026六月',pd.Timestamp('2026-06-01'),end)]
    windows += [(f'{year}独立',pd.Timestamp(year,1,1),min(end,pd.Timestamp(year,12,31))) for year in range(2020,2027)]
    summaries=[];curves=[];outputs={};count=len(settings)
    for label,start,stop in windows:
        dd=days[(days>=start)&(days<=stop)];offset=days.get_loc(dd[0]);finish=offset+len(dd)
        mm=months[months.entry.between(dd[0],dd[-1])];ids=np.full((count,len(mm),5),-1,dtype=np.int32);w=np.zeros(ids.shape)
        for k,key in enumerate(settings):
            for j,date in enumerate(mm.entry):
                z=targets[key][targets[key].entry.eq(date)];ids[k,j,:len(z)]=[codes.index(c) for c in z.code];w[k,j,:len(z)]=z.weight
        entries=np.tile(np.array([dd.get_loc(d) for d in mm.entry],dtype=np.int32),(count,1));pi=pay[offset:finish].copy();pi[pi>=0]-=offset
        for cost,rate,minimum in [('standard',.0005,5.),('double',.001,10.)]:
            output=simulate_budget(ids,w,entries,np.full(count,len(dd)-1,dtype=np.int32),np.zeros(count,dtype=np.int32),np.tile([rate,0.],(count,1)),np.full(count,minimum),marks.fillna(0).to_numpy()[offset:finish],opening.fillna(0).to_numpy()[offset:finish],close.fillna(0).to_numpy()[offset:finish],sp[offset:finish],rd[offset:finish],dv[offset:finish],pi,np.zeros((count,len(mm))),np.ones(count,dtype=np.int32),np.ones((count,len(mm),len(codes))),np.zeros(count))
            outputs[label,cost]=output
            for k,(pool,rule) in enumerate(settings):
                v=output[0][k];assert np.isfinite(v).all()
                row=account_metrics(v,output,k,dd,rf,market);row.update(window=label,pool=pool,rule=rule,cost=cost,requested_start=str(start.date()),unavailable_months=int(mm.status.ne('ok').sum()),first_signal=str(mm.loc[mm.status.eq('ok'),'signal'].min().date()))
                summaries.append(row);curves.extend(dict(window=label,pool=pool,rule=rule,cost=cost,date=d,value=value) for d,value in zip(dd,v))
        print('ACCOUNT',label,flush=True)
    stats=pd.DataFrame(summaries);stats.to_csv(OUT/'metrics.csv',index=False);cv=pd.DataFrame(curves);cv.to_parquet(OUT/'daily_nav.parquet',index=False)
    # Independent ledgers include all cash/lot paths, first real trade and actual rebalance dates.
    checks=[]
    for label,start,stop in [z for z in windows if z[0] in ['2022独立','2026六月']]:
        dd=days[(days>=start)&(days<=stop)]
        for k,key in enumerate(settings):
            t=targets[key];t=t[t.entry.between(dd[0],dd[-1])];prices={c:pd.DataFrame({'close':marks[c].reindex(dd).fillna(0.)}) for c in t.code.unique()}
            nav,trades,pnl,positions=ledger(prices,t,dd,div)
            fast=outputs[label,'standard'];assert np.allclose(nav.value,fast[0][k],atol=1e-6)
            if len(trades):
                assert np.isclose(trades.fee.sum(),fast[1][k]);assert dd[int(fast[7][k])]==trades.date.min()
                assert int(fast[4][k])==trades.loc[trades.date.ne(trades.date.min()),'date'].nunique()
            else:assert fast[7][k]==-1 and fast[4][k]==0
            checks.append(dict(window=label,pool=key[0],rule=key[1],daily_ledger_match=True))
            if label=='2026六月':trades.to_csv(OUT/f'june_trades_{key[0]}_{key[1]}.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'ledger_checks.csv',index=False)
    previous=pd.read_csv(PREV/'metrics.csv')
    for pool,name in zip(POOLS,['原策略','广池低波']):
        old=previous[previous.rule.eq(name)].set_index(['window','cost'])
        for row in stats[stats.pool.eq(pool)&stats.rule.eq('原配置')&stats.window.ne('2010请求')].itertuples():assert np.isclose(row.final,old.at[(row.window,row.cost),'final'],atol=1e-6)
    coverage=dict(local_catalog_products=1870,broad_selection_source_ETF=467,broad_selection_index_groups=358,original_metadata_ETF=720,
        original_selected_ETF=source[POOLS[0]].code.nunique(),broad_selected_ETF=source[POOLS[1]].code.nunique(),price_ETF=len(codes),
        source_months=int(months.entry.le(end).sum()),source_valid_months=int((months.entry.le(end)&months.status.eq('ok')).sum()),unknown_budget_rows=len(skipped),
        end=str(end.date()),rates_last=str(rates.date.max().date()),target_hash=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest(),
        no_live_change=True,no_new_OOS=True,independent_ledgers=len(checks))
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    (OUT/'checks.json').write_text(json.dumps(dict(same_high_B_targets=True,same_exposure_control=True,originals_reproduced=True,all24_daily_ledgers_match=True,first_actual_entry_and_rebalance_counts_match=True),indent=2))
    write_report(stats,ex,coverage)
    plot_results(cv)
    print(stats[stats.cost.eq('standard')&stats.pool.eq(POOLS[0])].pivot(index='window',columns='rule',values='net_return').to_string())
    print(stats[stats.cost.eq('standard')&stats.pool.eq(POOLS[1])].pivot(index='window',columns='rule',values='net_return').to_string())


def plot_results(cv):
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    for pool in POOLS:
        fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for ax,label in zip(axs.flat,['近五年','近三年','近一年','2026六月']):
            for rule in RULES:
                z=cv[cv.window.eq(label)&cv.pool.eq(pool)&cv.rule.eq(rule)&cv.cost.eq('standard')];ax.plot(z.date,z.value/10000-1,label=rule,lw=1.1)
            ax.set_title(label+'独立1万元');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
        fig.suptitle(pool+'｜仅低广度月初投入预算｜至2026-11-13');fig.savefig(OUT/f'nav_{pool}.png',dpi=160);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,label in zip(axs,['近五年','2026六月']):
            for rule in RULES:
                z=cv[cv.window.eq(label)&cv.pool.eq(pool)&cv.rule.eq(rule)&cv.cost.eq('standard')];v=np.r_[10000.,z.value];ax.plot(z.date,(v/np.maximum.accumulate(v)-1)[1:],label=rule,lw=1.1)
            ax.set_title(label+'回撤');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
        fig.savefig(OUT/f'drawdown_{pool}.png',dpi=160);plt.close(fig)


def write_report(stats,ex,coverage):
    standard=stats[stats.cost.eq('standard')]
    text=['# 低广度仓位预算：固定选行业后的投入比例验证','',
        '本轮只改月初投入预算，不新增买卖时点或选行业分数。两类冻结选择：原行业池S001，以及上一轮经资产范围/同指数去重/流动性审计的广A股指数低波对照。强势分支原样保留，不修改实盘/看板。','',
        '## 规则与数学定义','',
        '低广度月B<70%，原目标权重w(i)。R(i,L)=P_adj(i,t)/P_adj(i,t-L)-1；T(i)=(1[R20>0]+1[R60>0])/2；T只能取0、0.5、1。趋势预算w*=w*T，空缺不归一化，留现金。它是绝对趋势方向预算，不要求A正值，20/60和等票是研究设计，不是最优参数推导。',
        '风险预算先以当前已知目标权重w构造过去60日每日虚拟篮子收益b(d)=sum_i w(i)*r(i,d)，V=min(1,sd60(b)/sd20(b))。波动预算w*=w*V；合并预算w*=w*T*V。虚拟篮子只用于事前风险估计，不假设过去真的买过这些ETF。无杠杆，sd20近零则V=1，未知不推断减仓。',
        '趋势同仓位对照：E=sum_i w(i)T(i)，对原目标统一乘E/sum_i w(i)。每期名义股票总目标与趋势预算完全相同，但不区别五个持仓。低广度半仓固定乘0.5。两者用于区分“少承担股票风险”与“按趋势分配给谁”；整手和费用会使实际仓位略有差异，不声称完全匹配Beta。',
        '所有预算都只在当月原计划执行日生效；信号月末收盘后已知，次月首交易日收盘成交。没有周度提前退出、止损后追买或月内频繁调仓。高广度下所有候选原权重相同。','',
        '## 独立账户净收益','']
    for pool in POOLS:
        table=standard[standard.pool.eq(pool)].pivot(index='window',columns='rule',values='net_return').reindex(columns=RULES)
        for c in table:table[c]=table[c].map(lambda v:f'{v:.2%}')
        text.extend(['### '+pool,'',table.to_markdown(),''])
    text.extend(['2010请求有原归档缺信号，2014年才首次可执行；该档仅受限回放，不作正式长期绩效。所有窗口独立空仓一万元，非调仓日等下个计划日；2020—2026为逐年独立账户，2026未满年。','',
        '## 月度投入与缺失','',ex.groupby(['pool','rule','status']).equity_target.agg(['count','mean','min','max']).to_markdown(),'',
        '## 完整账户指标','',stats.to_markdown(index=False,floatfmt='.6f'),'',
        '买卖佣金万五最低5元、ETF印花税零、100份取整、实际卖后买现金约束、分红应收到账/折算入账、现金不计息、期末不强制清仓。double情景佣金及最低费同时加倍，不包含额外滑点。无风险利率用已发布中国1年国债滞后值，不用零；最新源11月11日，14日容忍。年化按自然日，波动/夏普按252日；Alpha/Beta为510300复权超额收益带截距OLS，Alpha日截距乘252。修复未完成单列谷底后观察天数，初始本金入高点；换手=买卖额/(2平均净值)，实际调仓次数排除首次真实建仓日。首次费用入总收益、日风险沿用相邻日终收益口径。',
        '## 覆盖与证据限制','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '原池720元数据到61历史入选代表，广池源1283相关股票ETF、上一轮可计算且通过事前成交额门槛467只/358指数名称组。按冻结目标复核投入预算，不是只因少数ETF方便而选它们；不重新用未来收益选代表。广池逐期候选数和已知/未知行业映射继承上一轮monthly_pool.csv；本轮每期目标股票比例见monthly_exposure.csv。文本去重、行业代理、退市和历史指数身份不完全还原的限制仍在。',
        '广池明确剔除已知含港股的混合指数，按上一轮精确指数代码/上证50与180全称别名去重，流动性沿用S001过去20日平均5000千元门槛；原目标高广度分支共同。未引入当前股票持仓快照。两个池结果仍来自相同市场历史，不是两个独立样本外。',
        '价格/分红/拆分与上一轮一致：512390分红冲突按官方公告每份0.1818元核对，512040按官方1:2拆分补充，仅研究进程使用。少数非调仓缺报价沿用上一已知收盘估值，原始成交价不填；任何计划成交未知快速引擎拒绝输出有效账户。风险预算60日联合价格缺失会回退原股票比例、记录未知，不补造风险信号。',
        '2022独立与2026六月、两池六规则共24个独立逐日现金/PnL账本核对快速引擎，每日净值、总费、首次真实成交和实际调仓日数一致；原配置两池全部区间期末复现上轮。初始零投入不是首次建仓；引擎已专门处理等现金后的真实建仓计数。旧历史反复探索，不叫新增样本外，未校正全部历史模型尝试。','',
        '![原池收益](nav_原行业池.png)','', '![广池收益](nav_广指数池.png)','', '![原池回撤](drawdown_原行业池.png)','',
        '[完整指标](metrics.csv) · [各月投入预算](monthly_exposure.csv) · [未知信号](budget_unknown.csv) · [24组独立账本核对](ledger_checks.csv) · [协议](protocol.json)'])
    (OUT/'低广度月度仓位预算回测.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
