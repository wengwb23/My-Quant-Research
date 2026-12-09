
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

import json
import pandas as pd
from research_etf_rotation_flow import ROOT,DATA,OUT
from research_etf_extended_history import OUT as HISTORY
from etf_strategy_weights import RANK_WEIGHTS

policy=json.loads((ROOT/'etf_rotation_frozen_v1.json').read_text(encoding='utf-8-sig'))
monthly=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'").set_index('entry')
px=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close']).pivot(index='date',columns='ts_code',values='adj_close')
monthly['baseline']=monthly.adjusted_switch
for day,r in monthly[monthly.breadth.ge(policy['breadth_below'])].iterrows():
    codes=r.adjusted_switch_codes.split(',')
    monthly.at[day,'baseline']=(px.loc[r.exit,codes]/px.loc[day,codes]-1).dot(RANK_WEIGHTS)
results=pd.read_parquet(OUT/'exit_comparison.parquet')
results=results[(results.signal_rule==policy['signal']) & (results.exit_rule==policy['exit']) & (results.cost_bp==policy['extra_sleeve_cost_bp'])].set_index('entry')
assert results.index.is_unique and monthly.loc[results.index,'breadth'].lt(policy['breadth_below']).all()
monthly['trigger']=monthly.index.isin(results.index)
monthly['active']=results.active.reindex(monthly.index).fillna(0)
monthly['overlay']=monthly.baseline+monthly.active
monthly[['baseline','overlay','active','trigger']].to_parquet(OUT/'frozen_v1_monthly.parquet')
for label,g in [('all',monthly),*[(str(y),g) for y,g in monthly.groupby(monthly.index.year)]]:
    nav=(1+g[['baseline','overlay']]).cumprod()
    dd=(nav/nav.cummax().clip(lower=1)-1).min()
    print(label,len(g),g.trigger.sum(),(100*(nav.iloc[-1]-1)).round(3).to_dict(),(100*dd).round(3).to_dict(),round(100*g.active.mean(),3))
