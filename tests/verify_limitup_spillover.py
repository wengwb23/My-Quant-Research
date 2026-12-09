"""Fixed cohorts, next-open timing, missing quotes and two-way FE checks."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_spillover import update_cohorts,two_way_within,OUT

def main():
    record={};codes=['A','B','C'];state=dict(record=record,codes=codes.copy(),growth=np.ones(3),age=0)
    pending=[state]
    first=pd.DataFrame(dict(open=[12.,24.,np.nan,10.],close=[12.6,25.2,np.nan,20.],pre_close=[10.,20.,np.nan,10.],up_limit=[13.2,26.4,np.nan,22.]),index=['A','B','C','D'])
    pending=update_cohorts(pending,first)
    assert np.isclose(record['peer_next1'],.05) and np.isclose(record['coverage1'],2/3)
    later=pd.DataFrame(dict(open=[12.,24.,1.],close=[12.12,24.24,1.01],pre_close=[12.,24.,1.],up_limit=[13.2,26.4,1.1]),index=['A','B','C'])
    for _ in range(4):pending=update_cohorts(pending,later)
    assert not pending and np.isclose(record['peer_next5'],1.05*1.01**4-1)
    assert np.isclose(record['coverage5'],2/3) and state['codes']==codes
    rows=[]
    for d in range(6):
        for s in range(4):
            if d==0 and s==0:continue
            x=(d+1)*(s-1)+.1*d*s*s
            rows.append(dict(date=d,sector=s,x=x,y=2*x+3*d-4*s))
    frame=pd.DataFrame(rows);v,iterations=two_way_within(frame,['y','x'])
    assert np.isclose(np.dot(v.x,v.y)/np.dot(v.x,v.x),2.,atol=1e-8)
    for group in ['date','sector']:assert v.groupby(frame[group]).mean().abs().to_numpy().max()<1e-8
    checks=dict(next_open_not_prior_close=True,missing_peer_not_replaced=True,missing_does_not_reappear=True,new_stocks_not_added=True,five_day_chain_correct=True,unbalanced_two_way_fe_correct=True,within_iterations=iterations)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'unit_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
