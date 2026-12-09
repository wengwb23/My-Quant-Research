"""Synthetic replay checks confirmation timing, missing prices and fixed cohorts."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import research_limitup_confirmation as study

def main():
    x=study.confirmation_stats(np.ones(6),np.zeros(6),1)
    assert x['category']=='grow_hold'
    x=study.confirmation_stats(np.ones(6)*1.01,np.ones(6)*np.log(.8),1)
    assert x['category']=='shrink_hold'
    x=study.confirmation_stats(np.array([1.01]*4+[np.nan]*2),np.ones(6)*np.log(.8),1)
    assert x['category']=='unknown' and np.isclose(x['confirm_coverage'],4/6)
    dates=pd.bdate_range('2024-01-01',periods=8);codes=[f'S{i}' for i in range(6)]
    raw={};prior=10.
    for age,date in enumerate(dates):
        close=10. if age==0 else (11. if age==1 else prior*1.01)
        opening=close if age<=2 else prior
        q=pd.DataFrame(dict(ts_code=codes,open=opening,close=close,pre_close=prior))
        if age==4:q.loc[q.ts_code.eq('S5'),'close']=np.nan
        raw[('daily',f'{date:%Y%m%d}')]=q
        raw[('daily_basic',f'{date:%Y%m%d}')]=pd.DataFrame(dict(ts_code=codes,turnover_rate=10. if age==0 else (8. if age==1 else 7.)))
        prior=close
    panel=pd.DataFrame([dict(origin_date=dates[0],peer_codes=','.join(codes),peer_next5=1.01**4-1)])
    original_read=pd.read_parquet;original_out=study.OUT;fixture=original_out/'unit_fixture';fixture.mkdir(parents=True,exist_ok=True)
    def read(path,**kwargs):return raw[(Path(path).parent.name,Path(path).stem)].copy()
    try:
        pd.read_parquet=read;study.OUT=fixture
        labels=study.replay(panel,dates).set_index('horizon')
    finally:pd.read_parquet=original_read;study.OUT=original_out
    assert labels.at[1,'confirm_date']==dates[1] and labels.at[1,'entry_date']==dates[2]
    assert labels.at[2,'confirm_date']==dates[2] and labels.at[2,'entry_date']==dates[3]
    assert np.isclose(labels.at[1,'next5'],1.01**4-1)
    assert np.isclose(labels.at[2,'next5'],1.01**5-1)
    assert np.isclose(labels.at[1,'future_coverage'],5/6) and np.isclose(labels.at[2,'future_coverage'],5/6)
    assert labels.category.eq('shrink_hold').all()
    checks=dict(confirm_then_next_open=True,waiting_return_excluded=True,missing_peer_not_replaced=True,horizons_have_distinct_correct_entries=True,joint_confirmation_missingness=True,zero_boundary_defined=True)
    (original_out/'unit_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
