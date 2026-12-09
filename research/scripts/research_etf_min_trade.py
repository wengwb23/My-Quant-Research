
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
root=Path('research/results/research_etf_calendar_year_results')
base=pd.read_parquet(root/'summary.parquet')
for pct in [.005,.01]:
 q=Path(f'research/results/research_etf_min_trade_{pct}')
 s=src.replace("Q=Path('research/results/research_etf_calendar_year_results')",f"Q=Path('{q}')")
 needle='    for c,n in list(pos.items()):'
 assert needle in s
 s=s.replace(needle,f"""    if rule=='adjusted_switch':
     for c in set(codes)&set(pos):
      trade_value=abs(tgt[c]-pos[c])*px.at[d,c]
      if trade_value and max(minimum,trade_value*rate)/trade_value>{pct}:
       tgt[c]=pos[c]
"""+needle,1)
 s=s[:s.index("w=s[s.years.lt(2026)]")]
 exec(compile(s,'research_etf_calendar_year.py','exec'),{})
 t=pd.read_parquet(q/'summary.parquet')
 a=base[base.rule.eq('adjusted_switch')].merge(t[t.rule.eq('adjusted_switch')],on='years',suffixes=('_base','_filter'))
 a['return_diff']=a.return_filter-a.return_base;a['fee_saved']=a.fees_base-a.fees_filter
 a.to_parquet(q/'comparison.parquet',index=False)
 print(pct,a[['years','return_base','return_filter','return_diff','fee_saved','drawdown_filter']].to_string(index=False),flush=True)
