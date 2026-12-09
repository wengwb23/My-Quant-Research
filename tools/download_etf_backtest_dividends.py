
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
import os,pandas as pd
from tushare.pro.client import DataApi
q=Path('research/results/research_etf_1_3_5_year_results')
t=pd.read_parquet(q/'trades.parquet')
codes=sorted(t.loc[t.signed_shares.eq(0),'code'].unique())
token=os.getenv('TUSHARE_TOKEN') or Path('token.txt').read_text(encoding='utf8').strip()
a=DataApi(token,timeout=25)
rows=[]
try:
 for c in codes:rows.append(a.query('fund_div',ts_code=c))
except Exception as e:raise SystemExit(str(e).replace(token,'[REDACTED]')) from None
p=pd.concat(rows,ignore_index=True)
p.to_parquet(q/'dividends.parquet',index=False)
print(p.columns.tolist());print(p.tail(5).to_string(index=False))
