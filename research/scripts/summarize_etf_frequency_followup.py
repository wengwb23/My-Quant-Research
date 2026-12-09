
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

from pathlib import Path
import numpy as np,pandas as pd
from research_context import hac
q=Path('research/results/research_etf_frequency_followup_results')
v=pd.read_parquet(q/'net_and_hybrid_nav.parquet')
v=v[v.oneway_bp.eq(5)].pivot(index='date',columns='rule',values='nav')
assert v.notna().all().all()
m=pd.read_parquet(q/'holdings.parquet').query("rule == 'monthly'")
monthly=v.loc[sorted(set(m.entry)|set(m.exit))].pct_change(fill_method=None).dropna()
rows=[]
for name in ['confirm_twice','weekly_short']:
 d=monthly[name]-monthly.monthly
 for label,x in [('all',d),('before2023',d[d.index.year<2023]),('2023plus',d[d.index.year>=2023])]:
  rows.append([name,label,len(x),x.mean(),hac(x,3)])
r=pd.DataFrame(rows,columns=['rule','period','months','active_monthly','hac_t'])
r.to_parquet(q/'monthly_comparisons.parquet',index=False)
print(r.to_string(index=False))
print('trailing mark-to-market',v.iloc[-1]/v.loc['2025-11-03']-1)
