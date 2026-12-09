"""Direct raw-price and historical-membership checks of yearly paired samples."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_industry_depth import OUT,STORE
from research_limitup_flow_history import read_members
from research_limitup_flow import classify

def main():
    p=pd.read_parquet(OUT/'pair_panel.parquet');members=read_members();dates=pd.DatetimeIndex(pd.to_datetime(json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))['dates']));samples=[]
    for year in range(2022,2027):
        r=p[p.kind.eq('primary_l2')&p.date.dt.year.eq(year)&p.date.dt.month.ge(6)].iloc[0];t=dates.get_loc(r.date)
        near=r.near_codes.split(',');far=r.far_codes.split(',');codes=near+far
        m=members[members.start.lt(r.date)&(members.end.isna()|members.end.gt(r.date))].sort_values('start').drop_duplicates('ts_code',keep='last').set_index('ts_code')
        assert m.reindex(codes).l1_code.eq(r.l1).all()
        assert m.reindex(near).l2_code.eq(r.unit).all() and m.reindex(far).l2_code.ne(r.unit).all()
        def daily(day):
            q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet');return classify(q.merge(pd.read_parquet(STORE/'stk_limit'/f'{day:%Y%m%d}.parquet'),on=['ts_code','trade_date'],how='left',validate='one_to_one')).set_index('ts_code')
        now=daily(r.date);old=daily(dates[t-1]);events=r.event_codes.split(',')
        assert now.reindex(events).close_up.all() and not old.reindex(events).close_up.any()
        assert old.reindex(events).limit_eligible.all() and not now.reindex(codes).close_up.any()
        previous=np.ones(len(codes))
        for j in range(t-5,t):
            q0=pd.read_parquet(STORE/'daily'/f'{dates[j]:%Y%m%d}.parquet').set_index('ts_code').reindex(codes)
            previous*=(q0.close/q0.pre_close).to_numpy()
        assert np.isclose(np.nanmean(previous[:len(near)]-1)-np.nanmean(previous[len(near):]-1),r.prior5_diff,atol=1e-12)
        current=(now.reindex(codes).close/now.reindex(codes).pre_close-1).to_numpy()
        assert np.isclose(np.nanmean(current[:len(near)])-np.nanmean(current[len(near):]),r.ret_diff,atol=1e-12)
        growth=np.ones(len(codes))
        for j in range(1,6):
            q=pd.read_parquet(STORE/'daily'/f'{dates[t+j]:%Y%m%d}.parquet').set_index('ts_code').reindex(codes)
            growth*=(q.close/q.open if j==1 else q.close/q.pre_close).to_numpy()
        a=growth[:len(near)]-1;b=growth[len(near):]-1;va=a[np.isfinite(a)];vb=b[np.isfinite(b)]
        assert np.isclose(va.mean()-vb.mean(),r.next5_diff,atol=1e-12)
        assert np.isclose(np.median(va)-np.median(vb),r.median5_diff,atol=1e-12)
        assert np.isclose(len(va)/len(a),r.near_coverage) and np.isclose(len(vb)/len(b),r.far_coverage)
        assert r.entry_date==dates[t+1] and r.exit_date==dates[t+5]
        samples.append(dict(date=str(r.date.date()),unit=r.unit,near=len(a),far=len(b)))
    checks=dict(raw_prices_match=True,historical_hierarchy_matches=True,first_event_verified=True,entry_dates_verified=True,samples=samples)
    (OUT/'raw_audit.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(checks,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
