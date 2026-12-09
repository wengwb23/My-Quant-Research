"""Future turnover labels cannot change earlier monthly forecasts."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_turnover_surprise import rolling_forecast,FEATURES,OUT

def main():
    rng=np.random.default_rng(1245);calendar=pd.bdate_range('2022-01-03',periods=310);records=[]
    for i,day in enumerate(calendar[:300]):
        for j,sector in enumerate(['A','B']):
            f=rng.normal(size=len(FEATURES));row=dict(zip(FEATURES,f))
            row.update(origin_date=day,confirm_date=calendar[i+1],horizon=1,sector=sector,confirm_turn=.2*f[0]+.03*j+.001*rng.normal(),row=2*i+j)
            records.append(row)
    z=pd.DataFrame(records);pred,audit=rolling_forecast(z,calendar,252)
    assert pred.train_max_confirmation.lt(pred.origin_date).all()
    cutoff=calendar[220];changed=z.copy();changed.loc[changed.confirm_date.ge(cutoff),'confirm_turn']=999.
    alternative,_=rolling_forecast(changed,calendar,252)
    a=pred[pred.origin_date.lt(cutoff)].sort_values('row');b=alternative[alternative.origin_date.lt(cutoff)].sort_values('row')
    assert a.row.equals(b.row) and np.allclose(a.forecast,b.forecast,atol=1e-12)
    assert pred.groupby(pred.origin_date.dt.to_period('M')).train_asof.nunique().eq(1).all()
    checks=dict(future_label_perturbation_does_not_change_past_forecast=True,training_confirmation_strictly_before_origin=True,monthly_freeze=True,minimum_train_dates=126)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'unit_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks)

if __name__=='__main__':main()
