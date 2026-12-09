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
OUT=ROOT/'research/results/research_low_breadth_defensive_budget_results'
PREV=ROOT/'research/results/research_low_breadth_resilience_accounts_results'
STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'etf_dashboard_backtest_results'
RULES=['原配置','趋势留现金','趋势补黄金','趋势补防守资产']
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
    protocol=dict(extension='Freed trend budget to cash, positive20/60gold representative, or positive20/60best gold/government representative by score; prior20liquidity first; no future selection.',selection='Two frozen target sets: original S001 industry selections, and last study broad A-share index lowvol control. Their high-B branches identical; do not select new ETFs.',
        scope='Monthly exposure only in original archived B<.7; current monthend prices for budgets, next monthly firstsession close execute; hold intra-month.',
        trend='T_i=(1[R_i20>0]+1[R_i60>0])/2; zero means absolute direction, not fitted stop; weight=w_i*T_i; unallocated cash.',
        vol='V=min(1,stdev(last60returns of current prescribed basket)/stdev(last20basketreturns)); weight=w_i*V, sample std, no leverage.',
        controls='Trend equal-exposure control scales all original w_i by sum(w_i*T_i); same prescribed total equity, different sleeve allocation. Additional fixed50percent low-B control.',
        combined='w_i*T_i*V only lowB; highB all rules preserve original target weights.',
        parameters='20/60 inherited known trend scales, equal votes and volatility ratio are explicit design choices, not derived optimal parameters; no grid search.',
        costs='10000CNY each independent account,100shares,rate.0005 min5 each order,ETFstamp0; double fees .001 min10; no interest on cash, no terminal sale.',
        end='2026-11-13 frozen common broad cutoff, not latest Nov25',no_live_change=True,no_new_OOS=True)
    protocol.pop('vol',None);protocol.pop('combined',None)
    protocol['controls']='Cash versus gold-only versus best gold/government; keep stock targets identical.'
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    months=pd.read_parquet(CACHE/'months.parquet');end=pd.Timestamp('2026-11-13')
    catalog=pd.read_parquet(STORE/'catalog.parquet').drop_duplicates('ts_code').set_index('ts_code')
    gold=catalog.name.str.contains('黄金',na=False)&~catalog.name.str.contains('股票',na=False)
    government=catalog.name.str.contains('国债',na=False)&~catalog.name.str.contains('政策',na=False)
    defensive=catalog[gold|government].copy();defensive['asset_class']=np.where(gold.reindex(defensive.index),'gold','government')
    defensive['quote_file']=defensive.index.map(lambda c:(STORE/f'daily/{c}.parquet').exists())
    defensive.reset_index().to_csv(OUT/'defensive_inventory.csv',index=False,encoding='utf-8-sig')
    source={POOLS[0]:pd.read_parquet(PREV/'targets_原策略.parquet'),POOLS[1]:pd.read_parquet(PREV/'targets_广池低波.parquet')}
    codes=sorted(set().union(*[set(t.code) for t in source.values()])|{'510300.SH'}|set(defensive.index[defensive.quote_file]))
    parts=[pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes]
    p=pd.concat(parts,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');all_days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();all_days=all_days[all_days<=end]
    adj=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(all_days)
    returns=adj.pct_change(fill_method=None)
    amount=p.pivot(index='date',columns='ts_code',values='amount').reindex(all_days)
    amount20=amount.rolling(20).mean()
    defensive_signals={};defensive_rows=[]
    for row in months[months.entry.le(end)].itertuples():
        i=all_days.get_loc(row.signal);eligible=[]
        if i>=60:
            for code,r in defensive.iterrows():
                if not r.quote_file or pd.to_datetime(r.list_date)>row.signal:continue
                if pd.notna(r.delist_date) and pd.to_datetime(r.delist_date)<=row.signal:continue
                prices=adj[code].iloc[i-60:i+1];a=amount20.at[row.signal,code]
                if len(prices)!=61 or not prices.gt(0).all() or not (a>=5000):continue
                r20=float(prices.iloc[-1]/prices.iloc[-21]-1);r60=float(prices.iloc[-1]/prices.iloc[0]-1)
                vol=float(returns[code].iloc[i-19:i+1].std())
                if not np.isfinite(vol) or vol<=1e-12:continue
                eligible.append(dict(code=code,asset_class=r.asset_class,amount20=a,R20=r20,R60=r60,score=(r20+r60/3)/2/(vol*np.sqrt(20))))
        g=pd.DataFrame(eligible)
        reps=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('asset_class') if len(g) else pd.DataFrame(columns=['code','asset_class','amount20','R20','R60','score'])
        # Representative selection uses liquidity before inspecting returns or the forward outcome.
        positive=reps[reps.R20.gt(0)&reps.R60.gt(0)]
        golden=positive[positive.asset_class.eq('gold')]
        gold_code=golden.code.iloc[0] if len(golden) else None
        best=positive.sort_values(['score','code'],ascending=[False,True]).code.iloc[0] if len(positive) else None
        defensive_signals[row.signal]=(gold_code,best)
        for r in reps.itertuples():defensive_rows.append(dict(signal=row.signal,code=r.code,asset_class=r.asset_class,amount20=r.amount20,R20=r.R20,R60=r.R60,score=r.score,positive=bool(r.R20>0 and r.R60>0),chosen_gold=r.code==gold_code,chosen_best=r.code==best))
    pd.DataFrame(defensive_rows).to_csv(OUT/'defensive_monthly_signals.csv',index=False)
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
            scales={'原配置':np.ones(len(chosen)),'趋势留现金':trend,'趋势补黄金':trend,'趋势补防守资产':trend}
            gold_code,best_code=defensive_signals[r.signal]
            for rule,scale in scales.items():
                w=weights*scale
                assert w.sum()<=1+1e-10 and (w>=0).all()
                targets[pool,rule].extend(dict(entry=r.entry,signal=r.signal,code=c,weight=float(a)) for c,a in zip(cs,w))
                defensive_code=gold_code if rule=='趋势补黄金' else best_code if rule=='趋势补防守资产' else None
                extra=max(0.,1-float(w.sum())) if r.breadth<.7 and defensive_code else 0.
                if extra>1e-10:targets[pool,rule].append(dict(entry=r.entry,signal=r.signal,code=defensive_code,weight=extra))
                exposures.append(dict(pool=pool,rule=rule,signal=r.signal,entry=r.entry,breadth=r.breadth,status=status,equity_target=float(w.sum()),defensive_code=defensive_code if extra else None,defensive_target=extra,cash_target=1-float(w.sum())-extra))
    targets={k:pd.DataFrame(v) for k,v in targets.items()};settings=list(targets)
    ex=pd.DataFrame(exposures);ex.to_csv(OUT/'monthly_exposure.csv',index=False);pd.DataFrame(skipped,columns=['pool','signal','reason']).to_csv(OUT/'budget_unknown.csv',index=False)
    all_targets=pd.concat([t.assign(pool=pool,rule=rule) for (pool,rule),t in targets.items()],ignore_index=True);all_targets.to_parquet(OUT/'targets.parquet',index=False)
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
        mm=months[months.entry.between(dd[0],dd[-1])];ids=np.full((count,len(mm),6),-1,dtype=np.int32);w=np.zeros(ids.shape)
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
    coverage=dict(defensive_catalog_products=len(defensive),gold_catalog=int(gold.sum()),government_catalog=int(government.sum()),defensive_quote_files=int(defensive.quote_file.sum()),local_catalog_products=1870,broad_selection_source_ETF=467,broad_selection_index_groups=358,original_metadata_ETF=720,
        original_selected_ETF=source[POOLS[0]].code.nunique(),broad_selected_ETF=source[POOLS[1]].code.nunique(),price_ETF=len(codes),
        source_months=int(months.entry.le(end).sum()),source_valid_months=int((months.entry.le(end)&months.status.eq('ok')).sum()),unknown_budget_rows=len(skipped),
        end=str(end.date()),rates_last=str(rates.date.max().date()),target_hash=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest(),
        no_live_change=True,no_new_OOS=True,independent_ledgers=len(checks))
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    (OUT/'checks.json').write_text(json.dumps(dict(same_high_B_targets=True,originals_reproduced=True,all16_daily_ledgers_match=True,first_actual_entry_and_rebalance_counts_match=True),indent=2))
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
        fig.suptitle(pool+'｜低广度股票预算与防守资产｜至2026-11-13');fig.savefig(OUT/f'nav_{pool}.png',dpi=160);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,label in zip(axs,['近五年','2026六月']):
            for rule in RULES:
                z=cv[cv.window.eq(label)&cv.pool.eq(pool)&cv.rule.eq(rule)&cv.cost.eq('standard')];v=np.r_[10000.,z.value];ax.plot(z.date,(v/np.maximum.accumulate(v)-1)[1:],label=rule,lw=1.1)
            ax.set_title(label+'回撤');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
        fig.savefig(OUT/f'drawdown_{pool}.png',dpi=160);plt.close(fig)


def write_report(stats,ex,coverage):
    text=['# 趋势预算后的资金去向：现金、黄金与国债ETF','',
          '探索性扩展：保留原月频和强势分支、原选行业。低广度时，股票目标乘以20/60日正收益票数T=(1[R20>0]+1[R60>0])/2；分别留现金、补入合格黄金，或补入黄金/国债中合格防守代表。不得仅凭某一年较好改实盘。','',
          '全目录审查名称含黄金且非黄金产业股票ETF，及纯国债ETF（排除国债/政策债混合），保留历史退市。黄金与国债各按当时20日平均成交额选一只代表；代表需60日完整历史、成交额至少5000千元、当时已上市且未退市。黄金代表在正20/60收益时承接空出的股票资金；防守方案在两类合格代表中以S=(R20+R60/3)/(2*sigma20*sqrt20)选择最高者。没有合格代表就留现金。',
          '20/60、双正条件与收益/波动评分是固定研究设计，不是理论最优配置。没有在已知回报后换代表；国债不同久期的流动性代表可能变化，不假装它们是同一个指数。黄金股票ETF不等于黄金现货ETF，未混入；货币ETF的每日收益分配需另行审计，本轮未当作已核实现金收益。','',
          '股票与防守ETF买卖均一万元独立、100份、万五最低5元、ETF印花税0，现金不计息。国债ETF单份约百元、100份约万元，预算不够时引擎不买、现金保留，不假装能按任意小额配置；实际订单与目标权重必须区分。所有信号月末已知，次月首交易日收盘交易，期末不强制卖出。','',
          '## 独立净收益','']
    for pool in POOLS:
        z=stats[stats.pool.eq(pool)&stats.cost.eq('standard')].pivot(index='window',columns='rule',values='net_return').reindex(columns=RULES)
        text.extend(['### '+pool,'',z.map(lambda v:f'{v:.2%}').to_markdown(),''])
    text.extend(['## 完整指标','',stats.to_markdown(index=False,floatfmt='.6f'),'','## 覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '原行业与广指数冻结目标沿用上轮资产范围、上市、历史和流动性审计；广池是467相关历史ETF/358指数或名称组，不是新增样本外。2010请求88个月缺目标，仅受限回放，2014年才首次可执行。共同完整截止2026-11-13，不声称11月25日最新。','',
        '回测包括分红与拆分；任何未知执行价拒绝输出有效账户。Alpha/Beta对510300复权超额收益OLS、Alpha日截距乘252，国债1年期历史滞后利率，风险252日/年化自然日，回撤含初始本金及修复日期；换手与实际调仓数、首次真实买入单列。两池四规则在2022独立及2026六月共16个独立日账本核对，固定原策略期末复现旧结果。费用加倍情景另列，不含额外滑点。','',
        '![原池](nav_原行业池.png)','', '![广池](nav_广指数池.png)','',
        '[防守资产目录](defensive_inventory.csv) · [逐月代表与信号](defensive_monthly_signals.csv) · [目标投入](monthly_exposure.csv) · [完整指标](metrics.csv) · [独立日账本](ledger_checks.csv)'])
    (OUT/'趋势预算后现金黄金与国债的回测.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
