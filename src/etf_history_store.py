"""Read the separate full-history warehouse; does not alter live strategy inputs."""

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
import pyarrow.dataset as ds
ROOT=PROJECT_ROOT/'data/etf_full_history_2010'

def prices(codes=None,start='2010-01-01',end=None,columns=None):
 dataset=ds.dataset(ROOT/'daily_by_year',format='parquet',partitioning='hive')
 expr=ds.field('date')>=pd.Timestamp(start).to_pydatetime()
 if end is not None:expr=expr&(ds.field('date')<=pd.Timestamp(end).to_pydatetime())
 if codes is not None:expr=expr&ds.field('ts_code').isin([codes] if isinstance(codes,str) else list(codes))
 return dataset.to_table(filter=expr,columns=columns).to_pandas()

def catalog():return pd.read_parquet(ROOT/'catalog.parquet')
