"""Past-only features, fixed control labels and nearest-neighbor equivalence."""
from pathlib import Path
import sys,json
from collections import deque
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from research_limitup_flow_history import prior_features,update_pending,nearest,OUT

def main():
    history=deque(maxlen=20)
    for i in range(20):
        history.append(pd.DataFrame(dict(log_return=[np.log1p(.01)],daily_return=[.01],turnover_rate=[i+1.],circ_mv=[100.],large_ratio=[i/100],active_ratio=[-i/100]),index=['A']))
    f=prior_features(history);assert np.isclose(f.at['A','return20'],1.01**20-1);assert np.isclose(f.at['A','pre5_large_ratio'],.17);assert f.at['A','turn20']==10.5
    record={};pending=[dict(record=record,codes=['A','B','C','D','E','F'],growth=np.ones(6),age=0)]
    r=pd.Series([.01,.005,.005,.005,.005,.005],index=['A','B','C','D','E','F'])
    for i in range(5):pending=update_pending(pending,r)
    assert not pending and np.isclose(record['excess_next5'],1.01**5-1.005**5)
    record2={};pending=[dict(record=record2,codes=['A','B','C','D','E','F'],growth=np.ones(6),age=0)]
    for i in range(5):pending=update_pending(pending,r.drop('C') if i==1 else r)
    assert np.isnan(record2['control_next5']) and np.isfinite(record2['next5'])
    rng=np.random.default_rng(91);cols=['a','b','c','d'];control=pd.DataFrame(rng.normal(size=(100,4)),columns=cols,index=[f'{i:03}' for i in range(100)]);scale=pd.Series([1,2,3,4],index=cols);v=rng.normal(size=4)
    chosen,distance=nearest(control,v,scale,cols,cKDTree(control.to_numpy()/scale.to_numpy()));exact=np.square((control-v)/scale).sum(axis=1).sort_values(kind='stable').head(5)
    assert chosen==exact.index.tolist() and np.isclose(distance,exact.mean())
    tied=pd.DataFrame(np.zeros((8,4)),columns=cols,index=list('ABCDEFGH'));chosen,_=nearest(tied,np.zeros(4),scale,cols,cKDTree(tied.to_numpy()));assert chosen==list('ABCDE')
    results=dict(prior20_only=True,pre5_excludes_event_day=True,fixed_controls_next5_correct=True,missing_future_not_replaced=True,tree_matches_exact=True,ties_use_fixed_code_order=True)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'unit_checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps(results))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
