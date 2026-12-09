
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
import pandas as pd,numpy as np
base=Path('research/results/research_etf_calendar_year_results')
src=source_path('research_etf_calendar_year.py').read_text(encoding='utf-8-sig').split("w=s[s.years.lt(2026)]")[0]
q=Path('research/results/research_etf_pressure_cash_results');q.mkdir(exist_ok=True)
z=pd.read_parquet('research/results/research_etf_breadth_calibration_results/features.parquet').set_index('entry')
p=pd.read_parquet('data/etf_broad_validation/daily.parquet')
b=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index()
v=b.pct_change(fill_method=None).rolling(20).std()
stress=(b.pct_change(20,fill_method=None)<0)&(v>v.shift().rolling(252,min_periods=120).quantile(.75))
m=pd.read_parquet(base/'monthly.parquet').query("rule=='adjusted_switch'")
days=set(m.loc[m.signal.map(stress).fillna(False)&m.entry.map(z.breadth).lt(.7),'entry'])
print('trigger',sorted(days))
parts=[]
for exposure in [1,.75,.5]:
 sub=q/str(exposure)
 s=src.replace("Q=Path('research/results/research_etf_calendar_year_results')",f"Q=Path('{sub.as_posix()}');Q.mkdir(exist_ok=True)")
 s=s.replace("B=Path('research/results/research_etf_calendar_year_results')","B=Path('research/results/research_etf_calendar_year_results')")
 s=s.replace('int(value/len(codes)/px.at[d,c]/100)', 'int(value*(exposure if d in days and rule=="adjusted_switch" else 1)/len(codes)/px.at[d,c]/100)')
 assert 'd in days' in s
 exec(compile(s,'research_etf_calendar_year.py','exec'),dict(days=days,exposure=exposure))
 parts.append(pd.read_parquet(sub/'summary.parquet').query("rule=='adjusted_switch'").assign(exposure=exposure))
r=pd.concat(parts);r.to_parquet(q/'comparison.parquet',index=False)
print(r.pivot(index='years',columns='exposure',values='return').round(4))
print(r.pivot(index='years',columns='exposure',values='drawdown').round(4))
