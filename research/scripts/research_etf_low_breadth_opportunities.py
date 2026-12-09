"""One-slot absolute-trend opportunities during low market breadth."""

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

import pandas as pd,numpy as np
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY,CATEGORIES

OUT=ROOT/'research/results/research_etf_low_breadth_opportunities_results'


def main():
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 m=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(m.name.fillna('')+' '+m.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(m.index[foreign])]
 raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 a=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and breadth<.7")
 rows=[]
 for r in a.itertuples():
  b=z[z.signal.eq(r.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  x=px.loc[:r.signal]
  r20=x.iloc[-1][b.index]/x.iloc[-21][b.index]-1
  r5=x.iloc[-1][b.index]/x.iloc[-6][b.index]-1
  baseline=r.lowvol_codes.split(',')
  filters={'positive20_lowvol':r20.gt(0),
           'positive20and5_lowvol':r20.gt(0)&r5.gt(0),
           'positive20and5_adjusted':r20.gt(0)&r5.gt(0),
           'positive20and5_lowrisk_adjusted':r20.gt(0)&r5.gt(0)&b.vol20.le(b.vol20.median())}
  for name,flag in filters.items():
   pool=b[flag].copy()
   if name.endswith('lowvol'):
    pool=pool.sort_values(['vol20','code'])
   else:
    pool=pool.sort_values(['resid_ret20','vol20','code'],ascending=[False,True,True])
   candidate=pool.index[0] if len(pool) else None
   change=candidate is not None and candidate not in baseline
   d=.2*(b.at[candidate,'forward_return']-b.at[baseline[-1],'forward_return']) if change else 0.
   rows.append(dict(entry=r.entry,rule=name,breadth=r.breadth,candidates=len(pool),
                    candidate=candidate,changed=change,active=d,stress_active=d-(.0006 if change else 0.)))
 result=pd.DataFrame(rows)
 OUT.mkdir(exist_ok=True)
 result.to_parquet(OUT/'monthly.parquet',index=False)
 for label,g in [('early',result[result.entry.dt.year.lt(2020)]),('recent',result[result.entry.dt.year.ge(2020)]),
                  ('recent_extreme',result[result.entry.dt.year.ge(2020)&result.breadth.lt(.2)])]:
  for rule,k in g.groupby('rule'):
   active=k[k.changed]
   print(label,rule,len(k),len(active),int(active.active.gt(0).sum()),100*k.active.mean(),
          100*k.stress_active.mean(),100*active.active.mean())
 print(result[result.entry.ge('2026-06-01')].round(4).to_string(index=False))


if __name__=='__main__':main()
