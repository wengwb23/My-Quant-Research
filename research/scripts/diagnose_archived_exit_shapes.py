"""Point-in-time exit diagnostics over archived industry representatives."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from research_fast_slow_A import ROOT, STORE, EXT, END

OUT=ROOT/'research/results/diagnose_archived_exit_shapes_results'


def main():
    OUT.mkdir(exist_ok=True)
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    reps=reps[reps.scope.eq('原720重建遗留版')&reps.entry.ge('2020-01-01')].copy()
    days=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet').index
    days=days[days<=END]
    codes=set(reps.code)|{'510300.SH','510500.SH'}
    quotes={c:pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').reindex(days) for c in codes}
    px=pd.DataFrame({c:q.adj_close for c,q in quotes.items()})
    logs=np.log(px).diff()
    r20=px/px.shift(20)-1
    r5=px/px.shift(5)-1
    week_end=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last())
    rows=[]; coverage=[]
    months=list(sorted(reps.entry.unique()))
    for month,stop in zip(months,months[1:]+[END+pd.Timedelta(days=1)]):
        universe=reps[reps.entry.eq(month)]
        triggers=set()
        for d in days[(days>=month)&(days<stop)]:
            i=days.get_loc(d)
            if d not in week_end or i+1>=len(days) or days[i+1]>=stop:continue
            market=r20.loc[d,universe.code]
            coverage.append(dict(month=month,signal=d,candidates=len(universe),valid_market=market.notna().sum()))
            for r in universe.itertuples():
                c=r.code
                block=logs.iloc[i-19:i+1]
                u=block[c]-r.beta_market*block['510300.SH']-r.beta_size*(block['510500.SH']-block['510300.SH'])
                if len(u)!=20 or u.isna().any():continue
                slow=u.iloc[:15].sum();fast=u.iloc[15:].sum()
                if slow>=0 or fast>=0 or c in triggers:continue
                triggers.add(c)
                amt=quotes[c].amount
                recent=amt.iloc[i-4:i+1];older=amt.iloc[i-24:i-4]
                ratio=recent.mean()/older.mean() if recent.notna().all() and older.notna().all() and older.mean()>0 else np.nan
                raw_losses=-logs[c].iloc[i-4:i+1].clip(upper=0)
                concentration=raw_losses.max()/raw_losses.sum() if raw_losses.sum()>0 else np.nan
                future=px.at[stop,c]/px.iloc[i+1][c]-1 if stop in days else np.nan
                rows.append(dict(code=c,industry=r.category,index_key=r.benchmark_key,month=month,signal=d,entry=days[i+1],
                    stop=stop,breadth=r.breadth,market_median=market.median(),slow=slow,fast=fast,
                    absolute5=r5.at[d,c],absolute20=r20.at[d,c],amount_ratio=ratio,
                    loss_concentration=concentration,hold_return=future))
    events=pd.DataFrame(rows)
    events.to_csv(OUT/'events.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'weekly_coverage.csv',index=False)
    pairs=[]
    for kind,feature,threshold in [('放量','amount_ratio',1.),('单日急跌','loss_concentration',.5)]:
        for d,g in events.dropna(subset=[feature,'hold_return','absolute5','absolute20']).groupby('signal'):
            a=g[g[feature].gt(threshold)];b=g[g[feature].le(threshold)]
            if a.empty or b.empty:continue
            diff5=np.abs(a.absolute5.to_numpy()[:,None]-b.absolute5.to_numpy())
            diff20=np.abs(a.absolute20.to_numpy()[:,None]-b.absolute20.to_numpy())
            eligible=(diff5<=.03)&(diff20<=.03)
            ai,bi=linear_sum_assignment(np.where(eligible,diff5+diff20,100.))
            for x,y in zip(ai,bi):
                if not eligible[x,y]:continue
                up,down=a.iloc[x],b.iloc[y]
                pairs.append(dict(kind=kind,signal=d,year=d.year,weak_market=up.market_median<0,
                    high_breadth_month=up.breadth>=.7,first_code=up.code,second_code=down.code,
                    difference=up.hold_return-down.hold_return,absolute5_gap=diff5[x,y],absolute20_gap=diff20[x,y]))
    p=pd.DataFrame(pairs)
    p.to_csv(OUT/'paired_events.csv',index=False)
    def summary(by):
        by=by.copy()
        if by.empty:return dict(pairs=0,weeks=0,mean=np.nan,median=np.nan)
        w=by.groupby('signal').difference.mean()
        return dict(pairs=len(by),weeks=len(w),mean=w.mean(),median=w.median())
    stats=[]
    for kind,g in p.groupby('kind'):
        scopes={'全部':g,'实际高广度分支':g[g.high_breadth_month],
                '市场走弱':g[g.weak_market],'市场其余':g[~g.weak_market],
                '高广度后转弱':g[g.high_breadth_month&g.weak_market],
                '高广度且市场未转弱':g[g.high_breadth_month&~g.weak_market],
                '2021–2022':g[g.year.isin([2021,2022])],
                '排除2020':g[g.year.ne(2020)]}
        scopes.update({str(y):h for y,h in g.groupby('year')})
        stats.extend(dict(kind=kind,scope=k,**summary(v)) for k,v in scopes.items())
    pd.DataFrame(stats).to_csv(OUT/'summary.csv',index=False)
    print(len(reps),reps.code.nunique(),reps.category.nunique(),reps.benchmark_key.nunique(),len(coverage),len(events),events.hold_return.isna().sum())


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
