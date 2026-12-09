"""Decompose delayed entry and confirmation on identical event horizons."""
import pandas as pd
from validate_flow_factor_interaction import OUT as INPUT, ROOT, STORE, END
from validate_flow_path_factors import OUT as PATH, INPUT as DAILY

OUT=ROOT/'research/results/audit_flow_confirmation_timing_results'


def main():
    OUT.mkdir(exist_ok=True)
    e=pd.read_csv(INPUT/'events.csv',parse_dates=['shock','confirm','execution'])
    px=pd.read_parquet(STORE/'daily/510300.SH.parquet').set_index('date').adj_close.sort_index().loc[:END]
    dates=pd.Series(px.index,index=px.index)
    e['early_entry']=dates.shift(-1).reindex(e.shock).to_numpy()
    e['exit_date']=dates.shift(-8).reindex(e.shock).to_numpy()
    def get(column):
        return px.reindex(e[column]).to_numpy()
    e['early']=get('exit_date')/get('early_entry')-1
    e['late']=get('exit_date')/get('execution')-1
    assert e[['early','late']].notna().all().all()
    assert (e.late-e.forward5).abs().max()<1e-12
    assert (e.early_entry<e.confirm).all() and (e.confirm<e.execution).all()
    e['confirmed']=e.late.where(e.high,0.)
    e['delay_effect']=e.late-e.early
    e['selection_effect']=e.confirmed-e.late
    # Estimate day-one thresholds from the same upstream universe, with dates
    # compared by when each feature was actually visible.
    daily=pd.read_csv(DAILY/'daily_signals.csv',index_col=0,parse_dates=True)
    history=pd.read_csv(PATH/'events.csv',parse_dates=['shock'])
    history['visible']=dates.shift(-1).reindex(history.shock).to_numpy()
    history['breadth']=daily.breadth.reindex(history.visible).to_numpy()
    e['day1_breadth']=daily.breadth.reindex(e.early_entry).to_numpy()
    e['day1_threshold']=e.year.map({
        year:history.loc[history.visible.lt(pd.Timestamp(year=year,month=1,day=1)),'breadth'].median()
        for year in e.year.unique()})
    e['day1_entry']=e.confirm
    e['day1_selected']=e.day1_breadth.gt(e.day1_threshold)
    assert e[['day1_breadth','day1_threshold']].notna().all().all()
    e['day1_all']=get('exit_date')/get('day1_entry')-1
    e['day1_gated']=e.day1_all.where(e.day1_selected,0.)
    e.to_csv(OUT/'events.csv',index=False)
    rows=[]
    scopes={'全部':e,'此前弱市':e[e.market_weak],'2025以来':e[e.year.ge(2025)],
            '有前期放量':e[e.prep]}
    scopes.update({f'剔除{year}':e[e.year.ne(year)] for year in sorted(e.year.unique())})
    for scope,g in scopes.items():
        accepted=g[g.high]
        rows.append(dict(scope=scope,events=len(g),accepted=len(accepted),early_mean=g.early.mean(),
                         late_mean=g.late.mean(),confirmed_mean=g.confirmed.mean(),
                         delay=g.delay_effect.mean(),selection=g.selection_effect.mean(),
                         accepted_early=accepted.early.mean(),accepted_late=accepted.late.mean(),
                         day1_accept=int(g.day1_selected.sum()),day1_all=g.day1_all.mean(),
                         day1_gated=g.day1_gated.mean(),day1_trade_mean=g.loc[g.day1_selected,'day1_all'].mean()))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/'summary.csv',index=False)
    print(s.to_string(index=False))


if __name__=='__main__':
    main()
