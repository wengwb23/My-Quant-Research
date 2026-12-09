"""Independently recompute feature samples directly from 21 raw daily files."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
import numpy as np
from research_limitup_acceptance import OUT,BASE,STORE

def main():
    f=pd.read_parquet(OUT/'acceptance_features.parquet');p=pd.read_parquet(BASE/'sector_peer_panel.parquet')
    dates=pd.DatetimeIndex(pd.to_datetime(json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))['dates']))
    checked=[]
    for year in range(2022,2027):
        rows=f.index[f.v.notna()&p.reindex(f.index).date.dt.year.eq(year)&p.reindex(f.index).date.dt.month.ge(6)]
        row=rows[0];r=p.loc[row];codes=r.peer_codes.split(',');t=dates.get_loc(r.date)
        prior=[]
        for day in dates[t-20:t]:
            s=pd.read_parquet(STORE/'daily_basic'/f'{day:%Y%m%d}.parquet').set_index('ts_code').turnover_rate.reindex(codes)
            prior.append(s.where(np.isfinite(s)&s.ge(0)))
        mean=pd.concat(prior,axis=1).sum(axis=1,min_count=20)/20
        b=pd.read_parquet(STORE/'daily_basic'/f'{r.date:%Y%m%d}.parquet').set_index('ts_code').turnover_rate.reindex(codes)
        q=pd.read_parquet(STORE/'daily'/f'{r.date:%Y%m%d}.parquet').set_index('ts_code').reindex(codes)
        ratio=b/mean;span=q.high-q.low
        good=np.isfinite(ratio)&ratio.gt(0)&mean.gt(0)&span.gt(0)&q.close.between(q.low,q.high)&q.open.between(q.low,q.high)&q.pre_close.gt(0)
        a=q[good];width=span[good]
        values=dict(v=np.log(ratio[good]).mean(),c=((a.close-a.low)/width).mean(),wick=((a.high-a[['open','close']].max(axis=1))/width).mean(),day_range=(width/a.pre_close).mean())
        assert int(good.sum())==f.at[row,'feature_count']
        assert np.isclose(good.mean(),f.at[row,'feature_coverage'])
        for key,value in values.items():assert np.isclose(value,f.at[row,key],atol=1e-8), (row,key,value,f.at[row,key])
        checked.append(dict(row=int(row),date=f'{r.date:%Y-%m-%d}',stocks=len(codes),usable=int(good.sum())))
    checks=dict(independent_raw_recomputation_matches=True,strict_prior20_confirmed=True,samples=checked)
    (OUT/'raw_feature_audit.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks))

if __name__=='__main__':main()
