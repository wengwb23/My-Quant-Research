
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

import pandas as p
from research_context import hac
from pathlib import Path
q=Path('research/results/research_monthly_event_repair_results')
z=p.read_parquet(q/'scored_panel.parquet')
d=p.read_parquet('data/weekly_stocks/daily.parquet',columns=['ts_code','trade_date','vol'])
d.trade_date=p.to_datetime(d.trade_date)
v=d.pivot(index='trade_date',columns='ts_code',values='vol').reindex(p.DatetimeIndex(sorted(p.read_parquet('data/benchmark.parquet').date.unique())))
a=v/v.shift().rolling(20).mean()
z['volume_ratio']=[a.at[r.signal,r.code] for r in z.itertuples()]
z=z.dropna(subset=['volume_ratio','anomaly1','ret1','forward_month']).copy()
z['excess']=z.forward_month-z.groupby(['signal','industry']).forward_month.transform('mean')
rows=[]
for scope,b in [('all',z),('five',z[z.selected_sector])]:
 for col in ['volume_ratio','anomaly1']:
  for direction,c in [('up',b[b.ret1>0]),('down',b[b.ret1<0])]:
   for date,g in c.groupby('signal'):
    high=g[col]>=1.5
    if high.sum()>=3 and (~high).sum()>=3:
     rows.append((scope,col,direction,date,high.sum(),g.loc[high,'excess'].mean()-g.loc[~high,'excess'].mean()))
o=Path('research/results/research_volume_direction_results');o.mkdir(exist_ok=True)
r=p.DataFrame(rows,columns=['scope','metric','direction','signal','events','spread'])
r.to_parquet(o/'monthly.parquet',index=False)
s=r.groupby(['scope','metric','direction']).spread.agg(['size','mean',lambda x:hac(x,lag=3)])
print(s.to_string())
print('rows',len(z),'rank correlation',z.volume_ratio.corr(z.anomaly1,method='spearman'))
