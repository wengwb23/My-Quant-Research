"""Cash/quote boundaries for the research-only buy-only simulator."""
from pathlib import Path
import sys,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research/results/research_low_breadth_reentry_budget_results'


def main():
    sys.path.insert(0,str(OUT))
    from reentry_engine import simulate_reentry
    count=1;days=3;codes=2;months=2

    def run(weights,raw,buyonly):
        ids=np.tile(np.array([0,1],dtype=np.int32),(count,months,1))
        return simulate_reentry.py_func(
            ids,np.array([weights],dtype=float),np.array([[0,1]],dtype=np.int32),
            np.array([2],dtype=np.int32),np.array([0],dtype=np.int32),
            np.array([[.0005,0.]]),np.array([5.]),raw.copy(),raw.copy(),raw.copy(),
            np.ones((days,codes)),np.zeros((days,codes),dtype=np.int32),
            np.zeros((days,codes)),np.full((days,codes),-1,dtype=np.int32),
            np.zeros((count,months)),np.ones(count,dtype=np.int32),
            np.ones((count,months,codes)),np.zeros(count),np.array([buyonly],dtype=bool))

    raw=np.array([[1.,0.],[1.,0.],[1.,0.]])
    valid=run([[.1,0.],[.2,0.]],raw,[False,True])
    assert np.isfinite(valid[0]).all() and valid[3][0]==2
    assert valid[7][0]==0 and valid[4][0]==1
    invalid_buy=run([[.1,0.],[.2,.2]],raw,[False,True])
    assert np.isnan(invalid_buy[0][0,1])
    halted=np.array([[1.,1.],[1.,0.],[1.,1.]])
    invalid_sell=run([[0.,.1],[0.,0.]],halted,[False,False])
    assert np.isnan(invalid_sell[0][0,1])
    drift=np.array([[1.,0.],[.5,0.],[.5,0.]])
    unchanged=run([[.1,0.],[.1,0.]],drift,[False,True])
    assert np.isfinite(unchanged[0]).all() and unchanged[3][0]==1
    result=dict(zero_weight_unheld_missing_quote_allowed=True,
                positive_target_missing_quote_rejected=True,
                held_missing_exit_quote_rejected=True,
                unchanged_weight_no_incidental_rebalance=True,
                first_actual_buy_and_rebalance_counts=True)
    (OUT/'boundary_checks.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
