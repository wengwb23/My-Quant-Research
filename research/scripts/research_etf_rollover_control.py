"""Fixed month/quarter sign risk scenarios after cross-era descriptive replication."""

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

from datetime import datetime
import json,hashlib,sys
import pandas as pd
import research_etf_weak_transitions as study

def main():
 folder=study.OUT/'rollover_control';folder.mkdir(exist_ok=True)
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),after_phase_group_means_seen=True,
  purpose='Directly test the simplest replicated phase instead of adding more participation conditions.',
  condition='Only original low breadth B<.7 AND market20<0 AND market60>=0.',
  scenarios=['unchanged','half original low target weights','zero original low target weights; cash0'],
  restrictions='No window or threshold optimization, high branch unchanged, passive-only500 common execution. Retrospective control, not fresh OOS or a replacement recommendation.',
  input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [study.source_path('research_etf_weak_transitions.py'),study.OUT/'feature_panel.parquet']})
 p=folder/'protocol.json'
 if not p.exists():p.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 base,_,_,codes=study.context();panel=pd.read_parquet(study.OUT/'feature_panel.parquet').query("sample=='ETF_2020_2026'").reset_index(drop=True)
 pred=pd.read_csv(study.OUT/'chronological_forecasts.csv')
 study.OUT=folder;study.RULES=['passive500','rollover_half','rollover_cash']
 result=study.accounts(base,panel,codes,pred)
 print(result.query("cost=='standard' and test=='full'")[['rule','net_return','sharpe','beta','max_drawdown','fees']].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
