"""Download corporate actions for the paired A experiment without altering live data."""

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
import os,argparse
import pandas as pd
import requests

parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=Path('research/results/research_etf_A01_industry_factor_results'))
parser.add_argument('--reuse-source',type=Path)
args=parser.parse_args()
out=args.out
codes=sorted(pd.read_parquet(out/'holdings.parquet').code.unique())
token=os.getenv('TUSHARE_TOKEN') or Path('token.txt').read_text(encoding='utf8').strip()
frames=[]
if args.reuse_source:
 frames.append(pd.read_parquet(args.reuse_source/'dividends.parquet'))
 known=set(pd.read_parquet(args.reuse_source/'holdings.parquet').code)
 codes=[c for c in codes if c not in known]
with requests.Session() as session:
 session.trust_env=False
 for code in codes:
  response=session.post('https://api.tushare.pro',json=dict(api_name='fund_div',token=token,params=dict(ts_code=code),fields=''),timeout=40)
  response.raise_for_status()
  payload=response.json()
  if payload.get('code')!=0:
   raise RuntimeError(str(payload.get('msg')).replace(token,'[REDACTED]'))
  data=payload['data']
  frames.append(pd.DataFrame(data['items'],columns=data['fields']))
pd.concat([f for f in frames if len(f)],ignore_index=True).drop_duplicates().to_parquet(out/'dividends.parquet',index=False)
print('Downloaded corporate actions for',len(codes),'ETFs')
