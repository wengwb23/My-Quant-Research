"""Check fixed-weight contribution accounting and ex-post diagnostic behavior."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
from research_limitup_leaders import cohort_stats

def main():
    values=np.array([.10,-.02,.03,.04]);tags=np.array([False,False,False,True])
    a=cohort_stats(values,tags)
    assert np.isclose(a['all_next5'],.0375)
    assert np.isclose(a['leader_contribution'],.01)
    assert np.isclose(a['peer_contribution'],.0275)
    assert np.isclose(a['peer_ex_top20'],.005)
    a=cohort_stats(np.array([.10,np.nan,.03,.04]),tags)
    assert np.isnan(a['all_next5']) and np.isnan(a['leader_contribution'])
    assert np.isclose(a['peer_coverage'],2/3)
    a=cohort_stats(np.array([.10,-.02,.03]),np.zeros(3,dtype=bool))
    assert np.isnan(a['leader_next5']) and a['leader_contribution']==0
    assert np.isclose(a['all_next5'],a['peer_next5'])
    print('PASS: fixed weights, exact contribution identity, missing not cash, no-leader sectors, ex-post trim')

if __name__=='__main__':main()
