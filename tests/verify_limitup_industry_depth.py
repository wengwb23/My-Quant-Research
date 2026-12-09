"""Disjoint peers, minimum sizes, next-open timing, persistent missingness."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_industry_depth import make_pair,advance,OUT

def main():
    pool=pd.DataFrame({'l2_code':['A']*5+['B']*5},index=[str(i) for i in range(10)])
    a,b=make_pair(pool,'l2_code','A');assert len(a)==len(b)==5 and not set(a.index)&set(b.index)
    assert make_pair(pool.iloc[:-1],'l2_code','A') is None
    r={};codes=['a','b','c','d'];state=dict(age=0,codes=codes,growth=np.ones(4),groups=[(0,2,4,r)])
    q=pd.DataFrame(dict(open=[12.,12.,10.,10.],close=[12.6,12.6,10.1,10.1],pre_close=10.),index=codes)
    pending=advance([state],q,pd.Timestamp('2024-01-02'));assert np.isclose(r['gap_diff'],.2)
    later=pd.DataFrame(dict(open=10.,close=[10.1,np.nan,10.,10.],pre_close=10.),index=codes)
    pending=advance(pending,later,pd.Timestamp('2024-01-03'))
    later.loc['b','close']=11.
    for i in range(3):pending=advance(pending,later,pd.Timestamp('2024-01-04')+pd.Timedelta(days=i))
    assert not pending and np.isclose(r['near5'],1.05*1.01**4-1)
    assert np.isclose(r['far5'],.01) and np.isclose(r['near_coverage'],.5)
    assert r['far_coverage']==1 and state['codes']==codes
    checks=dict(groups_disjoint=True,min5_each=True,entry_next_open=True,missing_not_resurrected=True,original_codes_fixed=True)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'unit_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks)

if __name__=='__main__':main()
