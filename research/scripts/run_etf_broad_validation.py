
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
import research_etf_residual as core
from threadpoolctl import threadpool_limits
ROOT=PROJECT_ROOT
DATA=ROOT/'data/etf_broad_validation'
OUT=ROOT/'research/results/research_etf_broad_validation_results'
OUT.mkdir(exist_ok=True)
p=pd.read_parquet(DATA/'daily.parquet')
meta=pd.read_parquet(DATA/'selected_metadata.parquet')
assert p.ts_code.nunique()==len(meta)
calendar=pd.DatetimeIndex(sorted(p.date.unique()))
frames=[]
for code,g in p.groupby('ts_code'):
    s=pd.read_parquet(DATA/'raw'/f'{code}_fund_share.parquet')
    g=g.sort_values('date')
    if len(s):
        s=s.assign(record=pd.to_datetime(s.trade_date)).sort_values('record')
        g=pd.merge_asof(g,s[['record','fd_share']].rename(columns={'fd_share':'prior_record_shares'}),left_on='date',right_on='record',allow_exact_matches=False)
        valid=g.record.notna()
        age=calendar.searchsorted(g.date)-calendar.searchsorted(g.record)
        g['share_age_sessions']=pd.Series(age,index=g.index).where(valid)
        g['turnover_quality_proxy_pct']=(g.vol/g.prior_record_shares.where(g.prior_record_shares>0)).where(valid&(age<=5))
    else:
        g['turnover_quality_proxy_pct']=float('nan')
    frames.append(g)
pd.concat(frames,ignore_index=True).to_parquet(DATA/'research_ready.parquet',index=False)
print('Coverage',len(meta),len(p),p.date.min(),p.date.max(),flush=True)
core.DATA=DATA;core.OUT=OUT
with threadpool_limits(limits=1):
    core.build()
print('Monthly panel ready',flush=True)
source=(source_path('research_etf_alpha_objective.py')).read_text(encoding='utf-8-sig')
source=source.replace("ROOT/'research/results/research_etf_alpha_objective_results'","ROOT/'research/results/research_etf_broad_validation_results'")
# This comparison freezes the existing adjusted-strength switch; no rule search.
exec(compile(source,'research_etf_alpha_objective.py','exec'),{'__name__':'__main__'})
