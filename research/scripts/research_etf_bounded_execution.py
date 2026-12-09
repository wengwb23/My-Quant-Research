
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
import pandas as pd
src=source_path('research_etf_calendar_year.py').read_text(encoding='utf-8-sig')
src=src[:src.index("w=s[s.years.lt(2026)]")]
q=Path('research/results/research_etf_bounded_execution_results')
src=src.replace("Q=Path('research/results/research_etf_calendar_year_results')",f"Q=Path('{q}')",1)
needle='    for c,n in list(pos.items()):'
src=src.replace(needle,"""    existing=set(pos)
    if rule=='adjusted_switch':
     for c in existing&set(codes):
      price=px.at[d,c];trade_value=abs(tgt[c]-pos[c])*price
      if trade_value and max(minimum,trade_value*rate)/trade_value>.01:
       cap=int(.25*value/price/100)*100
       tgt[c]=min(pos[c],cap)
"""+needle,1)
src=src.replace('    for c in codes:',"    for c in sorted(codes,key=lambda c:(c in existing,c)) if rule=='adjusted_switch' else codes:")
exec(compile(src,'research_etf_calendar_year.py','exec'),{})
a=pd.read_parquet(q/'summary.parquet');print(a[a.rule.eq('adjusted_switch')][['years','return','fees','drawdown']].to_string(index=False))
