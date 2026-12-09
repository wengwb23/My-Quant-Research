"""Check that genuinely unavailable prices and labels cannot change current signals."""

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

import json,hashlib
import numpy as np
import pandas as pd
from research_etf_weak_transitions import OUT,context,features,forecasts

def main():
 base,groups,px,_=context();j=int(np.flatnonzero(base.entry.eq(pd.Timestamp('2024-09-02')))[0]);signal=base.signal.iloc[j]
 codes=groups[j].index.tolist();small=px[codes+['510300.SH']].copy()
 before=features(small,codes,'510300.SH',signal);small.loc[small.index>signal]*=100
 after=features(small,codes,'510300.SH',signal)
 assert all(np.isclose(before[k],after[k]) for k in before)
 f=pd.read_parquet(OUT/'feature_panel.parquet').query("sample=='ETF_2020_2026'").reset_index(drop=True)
 artifact=OUT/'chronological_forecasts.csv';digest=hashlib.sha256(artifact.read_bytes()).hexdigest()
 original=forecasts(f,save=False);changed=f.copy();changed.loc[changed.exit>signal,'forward_lowvol']=100.
 alternate=forecasts(changed,save=False)
 a=original[original.j.eq(j)].set_index('model').forecast;b=alternate[alternate.j.eq(j)].set_index('model').forecast
 assert len(a)==2 and np.allclose(a,b,atol=1e-15)
 assert digest==hashlib.sha256(artifact.read_bytes()).hexdigest()
 p=OUT/'checks.json';checks=json.loads(p.read_text());checks.update(future_price_feature_invariance=True,unavailable_label_forecast_invariance=True,forecast_file_preserved=True)
 p.write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks,flush=True)

if __name__=='__main__':main()
