"""Same-account controls: A versus raw momentum, low volatility and market holding."""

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
import numpy as np
import pandas as pd
from research_etf_extended_history import ROOT,DATA,CATEGORIES
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_return_sources_results/ablation'
NAMES={'original':'原广度择势A','raw_momentum':'相同规则／原始动量','lowvol':'始终低波五行业','market_hold':'沪深300ETF持有'}


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'strategy_names.json').write_text(json.dumps(NAMES,ensure_ascii=False,indent=2),encoding='utf-8')
 original=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/monthly.parquet').query("rule=='original'")
 h0=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/holdings.parquet').query("rule=='original'")
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 px=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close']).pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 rows=[];holds=[]
 for record in original.itertuples():
  g=z[z.signal.eq(record.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  i=px.index.get_loc(record.signal)
  now=px.iloc[i]/px.iloc[i-20]-1;past=px.iloc[i-20]/px.iloc[i-40]-1
  flag=now[g.index].gt(now[g.index].median())&past[g.index].gt(past[g.index].median())
  low=g.sort_values(['vol20','code'])
  order=g.assign(score=now[g.index]).sort_values(['score','vol20','code'],ascending=[False,True,True])
  order=pd.concat([order.loc[flag.reindex(order.index)],low.loc[~flag.reindex(low.index)]])
  for name in NAMES:
   if name=='original':
    selected=h0[h0.entry.eq(record.entry)]
    codes=selected.code.tolist();weights=selected.weight.to_numpy();gross=record.gross
   elif name=='market_hold':
    codes=['510300.SH'];weights=[1.];gross=px.at[record.exit,codes[0]]/px.at[record.entry,codes[0]]-1
   else:
    selected=(order if name=='raw_momentum' and record.breadth>=.7 else low).head(5)
    codes=selected.index.tolist();weights=RANK_WEIGHTS_5 if name=='raw_momentum' and record.breadth>=.7 else np.repeat(.2,5)
    gross=np.dot(weights,selected.forward_return)
   rows.append(dict(signal=record.signal,entry=record.entry,exit=record.exit,rule=name,breadth=record.breadth,gross=gross,n=len(g)))
   holds.extend(dict(signal=record.signal,entry=record.entry,rule=name,code=code,weight=float(w)) for code,w in zip(codes,weights))
 pd.DataFrame(rows).to_parquet(OUT/'monthly.parquet',index=False)
 pd.DataFrame(holds).to_parquet(OUT/'holdings.parquet',index=False)
 m=pd.DataFrame(rows)
 print(m.groupby(['rule',m.breadth.ge(.7)]).gross.agg(['size','mean']).round(5))


if __name__=='__main__':main()
