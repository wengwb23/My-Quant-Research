"""Boundary checks for forecast revision snapshots."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import sys,json,hashlib
import numpy as np
import pandas as pd
from research_etf_expectations import OUT,ROOT,revision_at

def main():
 rows=[dict(org_name=o,quarter=q,date=pd.Timestamp(d),np=n) for o in ['a','b'] for q,d,n in [
  ('2023Q4','2022-08-01',100),('2023Q4','2022-09-28',110),
  ('2024Q4','2022-09-29',9999),('2023Q4','2022-10-01',9999)]]
 z=pd.DataFrame(rows);signal=pd.Timestamp('2022-09-30');earlier=pd.Timestamp('2022-09-01')
 assert np.isclose(revision_at(z,signal,earlier)['revision'],2*10/210)
 assert revision_at(z,signal,earlier,lag=5)['revision']==0
 assert revision_at(z[z.org_name.eq('a')],signal,earlier) is None
 assert revision_at(z,pd.Timestamp('2022-09-20'),earlier)['revision']==0
 assert revision_at(z,pd.Timestamp('2022-01-01'),pd.Timestamp('2021-12-01')) is None
 zero=z.copy();zero['np']=0;assert revision_at(zero,signal,earlier)['revision']==0
 negative=z.copy();negative.loc[negative.date.eq(pd.Timestamp('2022-08-01')),'np']=-100
 assert np.isclose(revision_at(negative,signal,earlier)['revision'],2)
 keys=['same_fiscal_target','future_report_excluded','delay5_changes_availability','two_broker_minimum','no_update_zero','missing_not_zero','zero_denominator','negative_to_positive_bounded']
 checks={k:True for k in keys}
 protected=['etf_daily_review.py','etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']
 checks['live_hashes']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in protected}
 p=OUT/'forecast_panel.parquet'
 if p.exists():
  panel=pd.read_parquet(p);assert panel.coverage.between(0,1+1e-12).all()
  assert not panel.duplicated(['lag','entry','etf']).any();checks['coverage_and_unique_rows']=True
 p=OUT/'stock_pilot_panel.parquet'
 if p.exists():
  panel=pd.read_parquet(p);assert panel.brokers.ge(2).all()
  assert panel.revision.between(-2-1e-12,2+1e-12).all()
  assert (panel.latest<=panel.signal-pd.to_timedelta(panel.lag,unit='D')).all()
  assert not panel.duplicated(['code','lag','entry']).any();checks['stock_panel_boundaries']=True
 (OUT/'unit_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
