"""2010-2016 index-price mechanism diagnostic; never an ETF execution backtest."""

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

import sys
import numpy as np
import pandas as pd
from research_etf_lowvol_rotation import ROOT,OUT,RULES,plans

def main():
 sectors=['000928.SH','399929.SZ','399930.SZ','000932.SH','000933.SH','000934.SH','000935.SH','399936.SZ','399937.SZ']
 raw=[]
 for code in sectors:
  for path in sorted((ROOT/'data/industry/extension_index').glob(f'{code}_*.parquet')):
   frame=pd.read_parquet(path)
   if len(frame):raw.append(frame[['trade_date','ts_code','close']])
 raw=pd.concat(raw,ignore_index=True);raw['date']=pd.to_datetime(raw.trade_date);raw['close']=pd.to_numeric(raw.close)
 assert not raw.duplicated(['date','ts_code']).any()
 px=raw.pivot(index='date',columns='ts_code',values='close').sort_index()
 base=pd.read_parquet(ROOT/'research/results/research_etf_extended_history_results/early_proxy_monthly.parquet').query("entry >= '2010-01-01'").reset_index(drop=True)
 groups=[];codes=sorted(sectors);ids=[];weights=[]
 for r in base.itertuples():
  vol=np.log(px.loc[:r.signal,sectors]).diff().tail(20).std(skipna=False)
  g=pd.DataFrame({'vol20':vol,'code':vol.index}).set_index('code');groups.append(g)
  original=r.adjusted_switch_codes.split(',') if r.breadth>=.7 else r.lowvol_codes.split(',')
  ids.append([codes.index(c) for c in original]);weights.append([.3,.25,.2,.15,.1] if r.breadth>=.7 else [.2]*5)
  if r.breadth<.7:assert original==g.sort_values(['vol20','code']).head(5).index.tolist()
 selected,w,trace=plans(base,groups,px,np.array(ids),np.array(weights),codes,0,None,'index2010',trace=True)
 rows=[]
 for s,rule in enumerate(RULES):
  for j,r in enumerate(base.itertuples()):
   names=[codes[c] for c in selected[s,j]];prices=px.loc[r.entry:r.exit,names]
   assert prices.notna().all().all()
   nav=(prices/prices.iloc[0]*w[s,j]).sum(axis=1);daily=nav.pct_change().dropna()
   rows.append(dict(rule=rule,entry=r.entry,exit=r.exit,low=r.breadth<.7,gross_return=nav.iloc[-1]-1,realized_volatility=daily.std()*np.sqrt(252)))
 pd.DataFrame(rows).to_csv(OUT/'early_index_diagnostic.csv',index=False,encoding='utf-8-sig');pd.DataFrame(trace).to_csv(OUT/'early_selection_trace.csv',index=False,encoding='utf-8-sig')
 print('EARLY DIAGNOSTIC',len(base),'months; prices only, no ETF net-performance claim',flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
