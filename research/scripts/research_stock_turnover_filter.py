"""Monthly long-only account comparison for the weak abnormal-turnover exclusion."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import numpy as np
import pandas as pd
from research_weekly_stocks import load, simulate, ROOT
from research_stock_turnover_direction import OUT


def main():
    d,dates,_=load()
    source=ROOT/'research/results/research_monthly_hierarchy_results'
    candidates=pd.read_parquet(source/'feature_panel.parquet').query("entry>='2020-01-01'")
    picks=pd.read_csv(source/'sector_choices.csv',parse_dates=['signal']).query('selected')
    picks=picks.groupby('signal').industry.apply(list)
    members=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet').dropna(subset=['industry'])
    keys=pd.MultiIndex.from_frame(members[['date','code']])
    turnover=d['turn']; prices=d['adj_close']
    for name,wide in [('ratio',turnover/turnover.shift().rolling(20,min_periods=20).median().where(lambda x:x>0)),
                      ('r',prices.pct_change(fill_method=None))]:
        members[name]=wide.rename_axis(index='date',columns='code').stack().reindex(keys).to_numpy()
    members=members.dropna(subset=['ratio','r'])
    peer=members.groupby(['date','industry'])
    n=peer.r.transform('size')
    bad=(n.ge(8)&members.ratio.ge(1.5)&members.ratio.ge(1.5*peer.ratio.transform('median'))&
         members.r.lt((peer.r.transform('sum')-members.r)/(n-1)))
    flags=members[bad].groupby('date').code.apply(set).to_dict()
    plans=[]
    for signal,g in candidates.groupby('signal'):
        if signal not in picks.index:continue
        industries=picks[signal]
        if len(industries)!=5 or not set(industries).issubset(g.industry):continue
        i=dates.get_loc(signal)
        recent={lookback:set().union(*(flags.get(date,set()) for date in dates[max(0,i-lookback+1):i+1]))
                for lookback in (3,10)}
        for industry in industries:
            pool=g[g.industry.eq(industry)].sort_values(['turn20','code'])
            base=pool.iloc[0]
            choices=[('baseline',base)]
            for rule,lookback in [('filter_3d',3),('filter',10)]:
                alternative=pool[~pool.code.isin(recent[lookback])]
                choices.append((rule,alternative.iloc[0] if not alternative.empty else base))
            for rule,row in choices:
                plans.append((rule,signal,row.entry,row.exit,row.code,industry,.2))
    h=pd.DataFrame(plans,columns=['rule','signal','entry','exit','code','industry','weight'])
    h.to_parquet(OUT/'filter_holdings.parquet',index=False)
    picks_wide=h.pivot(index=['entry','industry'],columns='rule',values='code')
    for rule in ('filter_3d','filter'):
        changed=picks_wide.baseline.ne(picks_wide[rule])
        print(rule,'months',h.entry.nunique(),'slots changed',changed.sum(),
              'months changed',changed.groupby(level=0).any().sum())
    market=pd.read_parquet(ROOT/'data/benchmark.parquet').set_index('date').close.pct_change()
    rf=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
    r=pd.merge_asof(pd.DataFrame({'date':dates}),rf,on='date',direction='backward',allow_exact_matches=False,
                    tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    r=(1+r.shift()/100)**(1/252)-1
    summary=[]; ledgers=[]; windows=[]
    for capital in [10000,100000]:
        for label,g in [('all',h),*[(str(y),x) for y,x in h.groupby(h.entry.dt.year)]]:
            for rule,plan in g.groupby('rule'):
                nav,trades=simulate(d,dates,plan,.0005,.0005,capital=capital,stale_haircut_days=20,
                     sell_tax=lambda date:.001 if date<pd.Timestamp('2023-08-28') else .0005)
                values=nav.set_index('date').wealth
                daily=pd.DataFrame({'strategy':values.pct_change(),'market':market,'rf':r}).reindex(values.index).dropna()
                ex=daily.strategy-daily.rf
                beta,alpha=np.polyfit(daily.market-daily.rf,ex,1)
                wealth=np.r_[1.,values]; dd=wealth/np.maximum.accumulate(wealth)-1
                trough=dd.argmin(); peak=np.flatnonzero(wealth[:trough+1]==wealth[:trough+1].max())[-1]
                hit=np.flatnonzero(wealth[trough+1:]>=wealth[peak])
                done=trades[trades.side.isin(['buy','sell'])]
                turnover=(done.value.sum()-done.loc[done.side.eq('buy'),'fee'].sum())/(2*values.mean())
                summary.append(dict(capital=capital,period=label,rule=rule,net=values.iloc[-1]-1,
                    cagr=values.iloc[-1]**(365.25/(values.index[-1]-values.index[0]).days)-1,
                    vol=values.pct_change().std()*np.sqrt(252),sharpe=ex.mean()/ex.std()*np.sqrt(252),
                    alpha=252*alpha,beta=beta,drawdown=dd[trough],
                    recovery=int(hit[0]+1) if len(hit) else None,underwater=int(trough-peak+hit[0]+1) if len(hit) else None,
                    unrecovered=len(wealth)-1-trough if not len(hit) else None,turnover=turnover,rebalance='monthly',
                    entries=plan.entry.nunique(),filled_entry_days=done.loc[done.side.eq('buy'),'date'].nunique(),
                    skipped=trades.side.eq('skip_buy').sum(),observations=len(daily)))
                ledgers.append(nav.assign(capital=capital,period=label,rule=rule))
                if label=='all':
                    for entry,exit in plan[['entry','exit']].drop_duplicates().itertuples(index=False,name=None):
                        i=dates.get_loc(entry)
                        before=values.get(dates[i-1],1.)
                        day10=dates[min(i+9,dates.get_loc(exit))]
                        windows.append(dict(capital=capital,rule=rule,entry=entry,
                                            first10=values.at[day10]/before-1,
                                            full_month=values.at[exit]/before-1))
    out=pd.DataFrame(summary)
    out.to_parquet(OUT/'filter_summary.parquet',index=False)
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/'filter_nav.parquet',index=False)
    pd.DataFrame(windows).to_parquet(OUT/'filter_window_returns.parquet',index=False)
    print(out.round(4).to_string(index=False))


if __name__=='__main__':
    main()
