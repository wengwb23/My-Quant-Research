"""Freeze the rule and a priori validation protocol before examining new tests."""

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

import ast
import hashlib
import json
from datetime import datetime,timezone,timedelta
from pathlib import Path
import pandas as pd

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_frozen_validation_results'
FORWARD=ROOT/'etf_frozen_forward'


def digest(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
 OUT.mkdir(exist_ok=True);FORWARD.mkdir(exist_ok=True)
 protocol=dict(version='A_validation_v1',capital=10000,history_start='2020-01-02',history_end='2026-11-02',
  permutation=dict(draws_each=5000,seed=2026111101,modes=['joint_pair_global','joint_pair_vol_tercile','qualified_order_only'],
                   primary_statistic='net_total_return',secondary_statistic='net_sharpe'),
  grid=dict(A_windows=[15,20,25],positions=[4,5,6],breadth_thresholds=[.6,.7,.8],
            breadth_window=20,lowvol_window=20,beta_windows=[60,252],rank_weight_step=.05),
  excluded_sectors=['telecom','oil_gas','metals'],sector_tests=['fixed_original_breadth','recompute_breadth'],
  excluded_years=[2024,2025,2026],year_method='liquidate_to_cash_during_excluded_year; no splicing',
  stress=['commission_x2_including_minimum','first_session_open','one_session_delayed_open','adverse_15bp_each_side','combined'],
  live_rule_changes=False,statistics_warning='Conditional permutation does not correct earlier research or prove causal predictability.')
 path=OUT/'protocol.json'
 if path.exists():
  assert json.loads(path.read_text(encoding='utf-8'))['protocol']==protocol
 else:
  path.write_text(json.dumps(dict(registered_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol=protocol),
                             ensure_ascii=False,indent=2),encoding='utf-8')
 manifest=FORWARD/'manifest.json'
 if manifest.exists():
  print('Existing frozen manifest retained:',manifest);return
 snapshots=FORWARD/'snapshot';snapshots.mkdir(exist_ok=True)
 sources=['etf_daily_review.py','research_etf_residual.py','etf_strategy_weights.py','etf_fee_policy.json']
 hashes={}
 for name in sources:
  p=source_path(name);(snapshots/name).write_bytes(p.read_bytes());hashes[name]=digest(p)
 # A standalone selection kernel contains no imports from mutable strategy modules.
 source=(source_path('etf_daily_review.py')).read_text(encoding='utf-8-sig')
 tree=ast.parse(source)
 constants=['PROXIES','CATEGORIES','ORIGINAL_EXCLUDE','EXTRA_EXCLUDE']
 pieces=['import numpy as np\nimport pandas as pd\nimport re,json\n',
         'RANK_WEIGHTS_5=(.30,.25,.20,.15,.10)\nEQUAL_WEIGHTS=(.20,)*5\n']
 for node in tree.body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):
   pieces.append(ast.get_source_segment(source,node))
 residual=(source_path('research_etf_residual.py')).read_text(encoding='utf-8-sig')
 pieces.extend(ast.get_source_segment(residual,n) for n in ast.parse(residual).body if isinstance(n,ast.FunctionDef) and n.name=='frames')
 pieces.extend(ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['select','apply_target_weights'])
 kernel=snapshots/'frozen_selection.py';kernel.write_text('\n\n'.join(pieces)+'\n',encoding='utf-8')
 base=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet')
 extra=pd.read_parquet(ROOT/'data/etf_broad_validation/coverage_expansion/metadata.parquet')
 meta=pd.concat([base,extra],ignore_index=True)
 assert meta.ts_code.is_unique
 meta.to_parquet(snapshots/'metadata.parquet',index=False)
 now=datetime.now(timezone(timedelta(hours=8)))
 payload=dict(version='breadth_A_rank5_frozen_v1',frozen_at=now.isoformat(),source_hashes=hashes,
              kernel_sha256=digest(kernel),metadata_sha256=digest(snapshots/'metadata.parquet'),
              capital=10000,commission=.0005,minimum_commission=5,etf_stamp_duty=0,
              first_entry_month=str(pd.Timestamp(now.date()).to_period('M')+1),
              universe_count=len(meta),universe_rule='Fixed registered catalog; point-in-time eligibility and liquidity representative selection',
              data_already_seen_through='2026-11-10',minimum_high_breadth_entries_for_initial_review=5,
              evaluation_rule='No rule changes or parameter reselection; descriptive monitoring until at least five new high-breadth entries',
              status='waiting_for_first_unseen_month_end_signal')
 manifest.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
 print('Frozen:',payload['frozen_at'],'first entry month',payload['first_entry_month'],'universe',len(meta))


if __name__=='__main__':main()
