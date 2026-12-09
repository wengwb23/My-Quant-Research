"""Independent full fixed-effect WLS versus reduced FWL, plus identification safeguards."""
from pathlib import Path
import numpy as np
import pandas as pd
from research_A_persistence_controls import design,slope,SPECS

def main():
    root=Path(__file__).resolve().parents[1];p=pd.read_parquet(root/'research/results/research_A_persistence_controls_results/controlled_common_events.parquet');g=p[p.state.eq('low')].copy();cats=sorted(p.category.unique());X,w=design(g,SPECS['prior_strength_too'],cats);y=g.future4-g.groupby('signal').future4.transform('mean');b=float(slope(X.T@(X*w[:,None]),X.T@(y.to_numpy()*w)))
    date=pd.get_dummies(g.signal,drop_first=False,dtype=float);sector=pd.get_dummies(pd.Categorical(g.category,categories=cats),drop_first=True,dtype=float).set_axis(g.index);raw=pd.concat([date,g[['continuing','rank_A20','rank_priorA20','rank_vol20']],sector],axis=1).to_numpy(dtype=float);coef=np.linalg.lstsq(raw*np.sqrt(w)[:,None],g.future4.to_numpy()*np.sqrt(w),rcond=None)[0];assert np.isclose(coef[date.shape[1]],b,atol=1e-9)
    changed=g.future4+g.signal.map({d:i*100. for i,d in enumerate(sorted(g.signal.unique()))});changed=changed-changed.groupby(g.signal).transform('mean');new=float(slope(X.T@(X*w[:,None]),X.T@(changed.to_numpy()*w)));assert np.isclose(new,b,atol=1e-8),'Date-level shifts must be absorbed'
    assert np.isnan(slope(np.ones((2,2)),np.array([1.,1.]))),'Unidentified indicator cannot be reported as zero'
    print('PASS: full fixed-effect WLS parity, date-shift invariance, unidentified coefficient stays missing')

if __name__=='__main__':main()
