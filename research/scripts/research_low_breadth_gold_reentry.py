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
from review_strategy_2026 import ledger as original_ledger
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_low_breadth_gold_reentry_results'
PREV=ROOT/'research/results/research_low_breadth_resilience_accounts_results'
STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'etf_dashboard_backtest_results'
RULES=['原配置','月初趋势预算','趋势预算日回补','月初趋势补黄金','黄金加日回补']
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
    protocol=dict(combination='Exploratory combination after separate trend-cash, gold-only, and daily-stock-reentry tests. Restore stock exposures by selling only initial selected gold complement; no gold purchases on reentry.',reentry='Low-B month only, keep same five original ETFs. Trend vote T20/60 can only rise intra-month, buy-only nextsession close when vote rises. Daily vs completed-week checkpoints; no new ranks, sell only nextmonthly reset.',selection='Two frozen target sets: original S001 industry selections, and last study broad A-share index lowvol control. Their high-B branches identical; do not select new ETFs.',
        scope='Monthly exposure only in original archived B<.7; current monthend prices for budgets, next monthly firstsession close execute; hold intra-month.',
        trend='T_i=(1[R_i20>0]+1[R_i60>0])/2; zero means absolute direction, not fitted stop; weight=w_i*T_i; unallocated cash.',
        vol='V=min(1,stdev(last60returns of current prescribed basket)/stdev(last20basketreturns)); weight=w_i*V, sample std, no leverage.',
        controls='Trend equal-exposure control scales all original w_i by sum(w_i*T_i); same prescribed total equity, different sleeve allocation. Additional fixed50percent low-B control.',
        combined='w_i*T_i*V only lowB; highB all rules preserve original target weights.',
        parameters='20/60 inherited known trend scales, equal votes and volatility ratio are explicit design choices, not derived optimal parameters; no grid search.',
        costs='10000CNY each independent account,100shares,rate.0005 min5 each order,ETFstamp0; double fees .001 min10; no interest on cash, no terminal sale.',
        end='2026-11-13 frozen common broad cutoff, not latest Nov25',no_live_change=True,no_new_OOS=True)
    protocol.pop('vol',None);protocol.pop('combined',None)
    protocol['scope']='Low-B monthly initial trend budget, optionally gold complement, one-way daily stock recovery funded by gold/cash, nextsession close.'
    protocol['controls']='Original, trendcash, cash+dailyreentry, goldmonthly, gold+dailyreentry; no fitted checkpoints or windows.'
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    months=pd.read_parquet(CACHE/'months.parquet');end=pd.Timestamp('2026-11-13')
    source={POOLS[0]:pd.read_parquet(PREV/'targets_原策略.parquet'),POOLS[1]:pd.read_parquet(PREV/'targets_广池低波.parquet')}
    gold_signals=pd.read_csv(ROOT/'research/results/research_low_breadth_defensive_budget_results/defensive_monthly_signals.csv',parse_dates=['signal'])
    gold_signals=gold_signals[gold_signals.asset_class.eq('gold')&gold_signals.positive]
    gold_by_signal=gold_signals.set_index('signal').code.to_dict()
    codes=sorted(set().union(*[set(t.code) for t in source.values()])|{'510300.SH'}|set(gold_by_signal.values()))
    parts=[pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes]
    p=pd.concat(parts,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');all_days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();all_days=all_days[all_days<=end]
    adj=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(all_days)
    returns=adj.pct_change(fill_method=None)
    exposures=[];skipped=[];targets={};buyonly={};funding={}
    monthly_dates=set(months.entry[months.entry.le(end)])
    completed_week_ends=set(pd.Series(all_days,index=all_days).groupby(all_days.to_period('W-SUN')).last())
    for pool,base in source.items():
        for rule in RULES:targets[pool,rule]=[];buyonly[pool,rule]=set();funding[pool,rule]={}
        for r in months[months.entry.le(end)].itertuples():
            chosen=base[base.entry.eq(r.entry)]
            if chosen.empty:continue
            weights=chosen.weight.to_numpy();cs=chosen.code.to_list();i=all_days.get_loc(r.signal)
            trend=np.ones(len(chosen));status='not_low_breadth'
            if r.breadth<.7:
                past20=(adj.loc[r.signal,cs]/adj.iloc[i-20][cs]-1).to_numpy()
                past60=(adj.loc[r.signal,cs]/adj.iloc[i-60][cs]-1).to_numpy()
                if not np.isfinite(past20).all() or not np.isfinite(past60).all():
                    status='unknown_original_exposure';skipped.append(dict(pool=pool,signal=r.signal,reason='missing_endpoints'))
                else:
                    trend=(past20>0).astype(float)/2+(past60>0).astype(float)/2;status='known_low_breadth'
            gold_code=gold_by_signal.get(r.signal) if r.breadth<.7 else None
            for rule in RULES:
                w=weights if rule=='原配置' else weights*trend
                targets[pool,rule].extend(dict(entry=r.entry,signal=r.signal,code=c,weight=float(a)) for c,a in zip(cs,w))
                if gold_code and rule in ['月初趋势补黄金','黄金加日回补'] and w.sum()<1-1e-10:targets[pool,rule].append(dict(entry=r.entry,signal=r.signal,code=gold_code,weight=1-float(w.sum())))
                exposures.append(dict(pool=pool,rule=rule,signal=r.signal,entry=r.entry,breadth=r.breadth,status=status,equity_target=float(w.sum()),buy_only=False))
            if status!='known_low_breadth':continue
            following=months.entry[months.entry.gt(r.entry)];stop=min(end,following.min()) if len(following) else end
            for rule in ['趋势预算日回补','黄金加日回补']:
                current=trend.copy()
                for signal in all_days[(all_days>=r.entry)&(all_days<stop)]:
                    if rule=='趋势预算周回补' and signal not in completed_week_ends:continue
                    j=all_days.get_loc(signal)
                    if j+1>=len(all_days):continue
                    entry=all_days[j+1]
                    if entry>=stop or entry in monthly_dates:continue
                    r20=(adj.loc[signal,cs]/adj.iloc[j-20][cs]-1).to_numpy();r60=(adj.loc[signal,cs]/adj.iloc[j-60][cs]-1).to_numpy()
                    if not np.isfinite(r20).all() or not np.isfinite(r60).all():continue
                    new=(r20>0).astype(float)/2+(r60>0).astype(float)/2
                    new=np.maximum(current,new)
                    if not (new>current).any():continue
                    w=weights*new
                    targets[pool,rule].extend(dict(entry=entry,signal=signal,code=c,weight=float(a)) for c,a in zip(cs,w))
                    if rule=='黄金加日回补' and gold_code:
                        targets[pool,rule].append(dict(entry=entry,signal=signal,code=gold_code,weight=max(0.,1-float(w.sum()))))
                        funding[pool,rule][entry]=gold_code
                    buyonly[pool,rule].add(entry);current=new
                    exposures.append(dict(pool=pool,rule=rule,signal=signal,entry=entry,breadth=r.breadth,status='trend_recovery',equity_target=float(w.sum()),buy_only=True))
    targets={k:pd.DataFrame(v).sort_values(['entry','code']) for k,v in targets.items()};settings=list(targets)
    ex=pd.DataFrame(exposures);ex.to_csv(OUT/'planned_exposure.csv',index=False);pd.DataFrame(skipped,columns=['pool','signal','reason']).to_csv(OUT/'budget_unknown.csv',index=False)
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
    engine=(ROOT/'research/results/research_low_breadth_reentry_budget_results/reentry_engine.py').read_text(encoding='utf-8')
    engine=engine.replace('def simulate_reentry(','def simulate_gold_reentry(').replace('probabilities,buy_only):','probabilities,buy_only,funding_ids):')
    needle='if current_weight<=previous_weight+1e-10:targets[c]=positions[c]'
    assert engine.count(needle)==1
    engine=engine.replace(needle,'if c==funding_ids[s,month]:targets[c]=min(targets[c],positions[c])\n      elif current_weight<=previous_weight+1e-10:targets[c]=positions[c]')
    ep=OUT/'gold_reentry_engine.py'
    if not ep.exists() or ep.read_text(encoding='utf-8')!=engine:ep.write_text(engine,encoding='utf-8')
    sys.path.insert(0,str(OUT));from gold_reentry_engine import simulate_gold_reentry
    import inspect
    ref=inspect.getsource(original_ledger).replace('def ledger(','def reentry_ledger(').replace('early_exits=None):','early_exits=None,buyonly_dates=None,funding_by_date=None):')
    ref=ref.replace('                previous_weights=current_weights','''                if buyonly_dates is not None and entry and date in buyonly_dates:
                    for c in codes:
                        if funding_by_date and c==funding_by_date.get(date):desired[c]=min(desired[c],q[c])
                        elif current_weights.get(c,0)<=previous_weights.get(c,0)+1e-10:desired[c]=q[c]
                        else:desired[c]=max(desired[c],q[c])
                previous_weights=current_weights''')
    exec(compile(ref,'independent_gold_reentry_ledger','exec'),globals())
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(CACHE/'rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    known=pd.merge_asof(pd.DataFrame({'date':days}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf=(1+known.shift()/100)**(1/252)-1
    market=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    windows=[('2010请求',pd.Timestamp('2010-01-01'),end),('近五年',end-pd.DateOffset(years=5),end),('近三年',end-pd.DateOffset(years=3),end),('近一年',end-pd.DateOffset(years=1),end),('2026六月',pd.Timestamp('2026-06-01'),end)]
    windows += [(f'{year}独立',pd.Timestamp(year,1,1),min(end,pd.Timestamp(year,12,31))) for year in range(2020,2027)]
    summaries=[];curves=[];outputs={};count=len(settings)
    for label,start,stop in windows:
        dd=days[(days>=start)&(days<=stop)];offset=days.get_loc(dd[0]);finish=offset+len(dd)
        mm=months[months.entry.between(dd[0],dd[-1])]
        first_month=mm.entry.min()
        schedules={key:sorted(set(mm.entry)|{date for date in buyonly[key] if first_month<=date<=dd[-1]}) for key in settings}
        capacity=max(len(a) for a in schedules.values())
        ids=np.full((count,capacity,6),-1,dtype=np.int32);w=np.zeros(ids.shape);entries=np.full((count,capacity),len(dd)+1,dtype=np.int32);bo=np.zeros((count,capacity),dtype=np.bool_);fundids=np.full((count,capacity),-1,dtype=np.int32)
        for k,key in enumerate(settings):
            for j,date in enumerate(schedules[key]):
                z=targets[key][targets[key].entry.eq(date)];ids[k,j,:len(z)]=[codes.index(c) for c in z.code];w[k,j,:len(z)]=z.weight
                entries[k,j]=dd.get_loc(date);bo[k,j]=date in buyonly[key]
                if date in funding[key]:fundids[k,j]=codes.index(funding[key][date])
        pi=pay[offset:finish].copy();pi[pi>=0]-=offset
        for cost,rate,minimum in [('standard',.0005,5.),('double',.001,10.)]:
            output=simulate_gold_reentry(ids,w,entries,np.full(count,len(dd)-1,dtype=np.int32),np.zeros(count,dtype=np.int32),np.tile([rate,0.],(count,1)),np.full(count,minimum),marks.fillna(0).to_numpy()[offset:finish],opening.fillna(0).to_numpy()[offset:finish],close.fillna(0).to_numpy()[offset:finish],sp[offset:finish],rd[offset:finish],dv[offset:finish],pi,np.zeros((count,capacity)),np.ones(count,dtype=np.int32),np.ones((count,capacity,len(codes))),np.zeros(count),bo,fundids)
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
            t=targets[key];first_month=months.loc[months.entry.between(dd[0],dd[-1]),'entry'].min();t=t[t.entry.between(first_month,dd[-1])];prices={c:pd.DataFrame({'close':marks[c].reindex(dd).fillna(0.)}) for c in t.code.unique()}
            nav,trades,pnl,positions=reentry_ledger(prices,t,dd,div,buyonly_dates=buyonly[key],funding_by_date=funding[key])
            fast=outputs[label,'standard'];assert np.allclose(nav.value,fast[0][k],atol=1e-6)
            if len(trades):
                assert np.isclose(trades.fee.sum(),fast[1][k]);assert dd[int(fast[7][k])]==trades.date.min()
                assert int(fast[4][k])==trades.loc[trades.date.ne(trades.date.min()),'date'].nunique()
            else:assert fast[7][k]==-1 and fast[4][k]==0
            checkpoint=trades[trades.date.isin(buyonly[key])]
            for trade in checkpoint.itertuples():
                if trade.side=='sell':assert trade.code==funding[key].get(trade.date)
                else:assert trade.code!=funding[key].get(trade.date)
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
    (OUT/'checks.json').write_text(json.dumps(dict(same_high_B_targets=True,originals_reproduced=True,all20_daily_ledgers_match=True,equity_buy_only_and_gold_funding_verified=True,first_actual_entry_and_rebalance_counts_match=True),indent=2))
    write_report(stats,ex,coverage)
    plot_results(cv)
    from build_low_breadth_budget_review import main as build_review
    build_review()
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
        fig.suptitle(pool+'｜低广度趋势预算、黄金承接与日回补｜至2026-11-13');fig.savefig(OUT/f'nav_{pool}.png',dpi=160);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,label in zip(axs,['近五年','2026六月']):
            for rule in RULES:
                z=cv[cv.window.eq(label)&cv.pool.eq(pool)&cv.rule.eq(rule)&cv.cost.eq('standard')];v=np.r_[10000.,z.value];ax.plot(z.date,(v/np.maximum.accumulate(v)-1)[1:],label=rule,lw=1.1)
            ax.set_title(label+'回撤');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
        fig.savefig(OUT/f'drawdown_{pool}.png',dpi=160);plt.close(fig)


def write_report(stats,ex,coverage):
    text=['# 低广度组合候选：趋势预算、黄金承接与日回补','',
          '本轮是看到单独仓位预算/黄金/回补实验后的探索性组合，不是独立新增样本外。固定原月度选行业和高广度分支。低广度月初股票乘T=(1[R20>0]+1[R60>0])/2；黄金代表按此前全目录8只黄金现货ETF的事前成交额选择，要求20/60收益均正，才接股票空出的预算。','',
          '日回补：当本月原五只ETF的T增加，次日收盘只买对应股票ETF；从初始黄金头寸或现金筹资。黄金目标是1-股票目标，股票T月内只升不降；不增买黄金，不为普通权重漂移买卖其他股票，下一月度日才重置。若月初黄金不合格，全月没有新买黄金信号，回补仅动现金。',
          '五组分别隔离：原版、趋势现金、趋势现金+日回补、趋势黄金、趋势黄金+日回补。每日观察不是按当天收盘信号立刻成交，严格下一交易日收盘，提前结束窗口不使用未来价格。','',
          '## 独立扣费净收益','']
    for pool in POOLS:
        z=stats[stats.pool.eq(pool)&stats.cost.eq('standard')].pivot(index='window',columns='rule',values='net_return').reindex(columns=RULES)
        text.extend(['### '+pool,'',z.map(lambda v:f'{v:.2%}').to_markdown(),''])
    text.extend(['## 完整账户指标','',stats.to_markdown(index=False,floatfmt='.6f'),'','## 覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '一万元独立起始，100份、万五最低5元、ETF印花税0、分红与份额折算、现金不计息、期末不清仓；double佣金/最低费加倍。中国1年国债滞后利率，Alpha/Beta对510300复权超额收益带截距OLS、Alpha年化252；回撤修复/换手/真实调仓次数齐备。共同截止2026-11-13，2010请求88个月原目标缺失，只作受限回放。','',
        '沿用两池上市/流动性/去重审计，冻结目标并集和广池467ETF/358指数名称组；黄金选择来自全部8个现货ETF历史目录，最终流动性代表不是按未来收益选。20个独立逐日账本核对股票买单与黄金筹资卖单、现金、费用和首次成交；旧历史探索、多种组合未作全研究校正，不修改实盘/看板。','',
        '![原池](nav_原行业池.png)','', '![广池](nav_广指数池.png)','',
        '[全部指标](metrics.csv) · [目标与日回补](planned_exposure.csv) · [逐日账本核对](ledger_checks.csv)'])
    (OUT/'低广度趋势黄金与日回补回测.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
