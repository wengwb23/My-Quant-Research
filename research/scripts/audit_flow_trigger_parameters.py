"""Sensitivity surface for research alert thresholds, without choosing a winner."""
from itertools import product
import pandas as pd
from diagnose_etf_flow_signatures import ROOT, STORE, END, BENCH
from review_flow_factor_overlay import OUT as REVIEW


def main():
    out=ROOT/'research/results/audit_flow_trigger_parameters_results'
    out.mkdir(exist_ok=True)
    q=pd.read_parquet(STORE/f'daily/{BENCH}.parquet').set_index('date').sort_index().loc[:END]
    px=q.adj_close
    r=px.pct_change(fill_method=None)
    future=px.shift(-6)/px.shift(-1)-1
    start=pd.Timestamp('2020-01-02')
    events=[]
    for vol,k,window,min_days,amount_window,ratio in product(
            [40,60,120],[1.5,2.,2.5],[3,5,10],[.5,.6,.8],[10,20,40],[1.,1.2]):
        z=r/r.rolling(vol).std().shift()
        v=q.amount/q.amount.rolling(amount_window).mean().shift()
        up=(r.gt(0)&v.gt(ratio)).rolling(window).mean().shift()
        dates=q.index[(q.index>=start)&z.ge(k)&up.ge(min_days)]
        for date in dates:
            events.append(dict(vol=vol,k=k,window=window,min_days=min_days,amount_window=amount_window,
                               ratio=ratio,date=date,future5=future.at[date]))
    e=pd.DataFrame(events)
    keys=['vol','k','window','min_days','amount_window','ratio']
    grid=pd.MultiIndex.from_product([[40,60,120],[1.5,2.,2.5],[3,5,10],[.5,.6,.8],[10,20,40],[1.,1.2]],names=keys).to_frame(index=False)
    e['year']=e.date.dt.year
    e['month']=e.date.dt.to_period('M')
    e=e.sort_values('date')
    unique=e.drop_duplicates(keys+['month'])
    stats=[]
    for scope,a,b in [('全部',e,unique),('排除2020',e[e.year.ne(2020)],unique[unique.year.ne(2020)]),
                      *[(str(y),e[e.year.eq(y)],unique[unique.year.eq(y)]) for y in range(2020,2027)]]:
        raw=a.groupby(keys).future5.agg(raw_days='size',raw_valid='count',raw_mean5='mean')
        monthly=b.groupby(keys).future5.agg(months='size',valid_months='count',first_mean5='mean',first_median5='median')
        s=grid.merge(raw.reset_index(),how='left',on=keys).merge(monthly.reset_index(),how='left',on=keys)
        stats.append(s.assign(scope=scope))
    s=pd.concat(stats,ignore_index=True)
    for c in ['raw_days','raw_valid','months','valid_months']:
        s[c]=s[c].fillna(0).astype(int)
    s.to_csv(out/'parameter_surface.csv',index=False)
    e.drop(columns='month').to_parquet(out/'trigger_events.parquet',index=False)
    base=s[(s.vol==60)&(s.k==2)&(s.window==5)&(s.min_days==.6)&(s.amount_window==20)&(s.ratio==1)]
    prior=pd.read_csv(REVIEW/'review_signals.csv',parse_dates=['signal_date'])
    replay=e[(e.vol==60)&(e.k==2)&(e.window==5)&(e.min_days==.6)&(e.amount_window==20)&(e.ratio==1)]
    assert set(replay.date)==set(prior.loc[prior.flow_review,'signal_date'])
    base.to_csv(out/'current_thresholds.csv',index=False)
    one_step=s[(s[keys]!=[60,2,5,.6,20,1]).sum(axis=1).le(1)]
    one_step.to_csv(out/'one_parameter_at_a_time.csv',index=False)
    print(base[['scope','raw_days','months','raw_mean5','first_mean5']].to_string(index=False))
    print(one_step[one_step.scope.eq('全部')].to_string(index=False))


if __name__=='__main__':
    main()
