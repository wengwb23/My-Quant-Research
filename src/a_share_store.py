"""Local A-share research access. Raw prices and archived availability stay explicit."""
from pathlib import Path
import json
import pandas as pd
import pyarrow.dataset as ds

PROJECT=Path(__file__).resolve().parents[1]

class AShareStore:
 def __init__(self,root=None,project=None):
  self.project=Path(project) if project else PROJECT;self.root=Path(root) if root else self.project/'data/a_share_store'
 def manifest(self):
  path=self.root/'latest.json'
  if not path.exists():raise FileNotFoundError('A-share store not built; run python run.py a_share_data.py build')
  return json.loads(path.read_text(encoding='utf-8'))
 def _path(self,key):return self.project/self.manifest()['tables'][key]
 def bars(self,codes=None,start=None,end=None,columns=None):
  coverage=self.manifest()
  if end and coverage.get('last') and pd.Timestamp(end)>pd.Timestamp(coverage['last']):raise ValueError('Requested end exceeds local quote coverage: '+coverage['last'])
  if start and coverage.get('first') and pd.Timestamp(start).year<pd.Timestamp(coverage['first']).year:raise ValueError('Requested start predates full-market local coverage: '+coverage['first'])
  dataset=ds.dataset(self._path('bars'),format='parquet',partitioning='hive');expr=None
  for test in [ds.field('date')>=pd.Timestamp(start).to_pydatetime() if start else None,ds.field('date')<=pd.Timestamp(end).to_pydatetime() if end else None,ds.field('ts_code').isin([codes] if isinstance(codes,str) else list(codes)) if codes is not None else None]:
   if test is not None:expr=test if expr is None else expr&test
  result=dataset.to_table(filter=expr,columns=columns).to_pandas()
  keys=[c for c in ['ts_code','date'] if c in result]
  return result.sort_values(keys).reset_index(drop=True) if keys else result
 def adjusted_prices(self,codes=None,start=None,end=None,method='hfq',anchor=None):
  if method not in ['hfq','qfq']:raise ValueError('method must be hfq or qfq')
  cols=['ts_code','date','open','high','low','close','pre_close','adj_factor']
  result=self.bars(codes,start,end,cols)
  if result.empty:return result
  if result.adj_factor.isna().any() or result.adj_factor.le(0).any():raise ValueError('Missing/invalid adjustment factors; raw quotes available, adjusted prices blocked')
  factor=result.adj_factor.copy()
  if method=='qfq':
   if anchor is None and end is None:raise ValueError('qfq requires explicit end or anchor; no implicit future normalization')
   anchor=pd.Timestamp(anchor if anchor else end)
   if end is not None and anchor>pd.Timestamp(end):raise ValueError('qfq anchor after requested end is not allowed')
   if result.date.max()>anchor:raise ValueError('qfq anchor cannot precede returned prices; set end<=anchor')
   reference=self.bars(result.ts_code.unique(),end=anchor,columns=['ts_code','date','adj_factor']).dropna(subset=['adj_factor']).sort_values('date').drop_duplicates('ts_code',keep='last').set_index('ts_code').adj_factor
   denominator=result.ts_code.map(reference)
   if denominator.isna().any() or denominator.le(0).any():raise ValueError('No known qfq anchor factor')
   factor=factor/denominator
  for col in ['open','high','low','close']:result['adjusted_'+col]=result[col]*factor
  result.attrs['adjustment']=method;result.attrs['anchor']=str(anchor) if method=='qfq' else None
  return result
 def securities(self,as_of=None):
  z=pd.read_parquet(self._path('securities'))
  if as_of is not None:
   t=pd.Timestamp(as_of);listed=pd.to_datetime(z.list_date,errors='coerce');ended=pd.to_datetime(z.delist_date,errors='coerce')
   z=z[listed.notna()&listed.le(t)&(ended.isna()|ended.gt(t))]
  # Names, industry and current status are snapshot attributes, NOT point-in-time history.
  return z.reset_index(drop=True)
 def calendar(self,start=None,end=None,open_only=True):
  z=pd.read_parquet(self._path('calendar'));z=z.assign(date=pd.to_datetime(z.cal_date))
  if start:z=z[z.date.ge(pd.Timestamp(start))]
  if end:z=z[z.date.le(pd.Timestamp(end))]
  if open_only:z=z[z.is_open.eq(1)]
  return z.sort_values('date').reset_index(drop=True)
 def _fundamental(self,key,codes,as_of,latest):
  z=pd.read_parquet(self._path(key))
  if codes is not None:z=z[z.ts_code.isin([codes] if isinstance(codes,str) else list(codes))]
  if as_of is None:raise ValueError('Explicit as_of required for fundamental research')
  cutoff=self.manifest().get('fundamental_cutoff')
  if cutoff and pd.Timestamp(as_of)>pd.Timestamp(cutoff):raise ValueError('Requested as_of exceeds downloaded fundamental cutoff: '+cutoff)
  ann=pd.to_datetime(z.ann_date,errors='coerce');period=pd.to_datetime(z.end_date,errors='coerce');t=pd.Timestamp(as_of)
  valid=ann.notna()&ann.le(t)&period.notna()
  if key=='financials':valid=valid&period.le(t)
  # An already announced issuer forecast can legitimately target a future fiscal end.
  z=z[valid].copy()
  z['announcement_date']=pd.to_datetime(z.ann_date);z['period_end']=pd.to_datetime(z.end_date)
  if latest and len(z):
   z=z[z.period_end.eq(z.groupby('ts_code').period_end.transform('max'))]
   z=z[z.announcement_date.eq(z.groupby('ts_code').announcement_date.transform('max'))]
   if z.ts_code.duplicated().any():raise ValueError('Conflicting latest archived versions; request latest=False and resolve explicitly')
  return z.sort_values(['ts_code','period_end','announcement_date']).reset_index(drop=True)
 def financials(self,codes=None,as_of=None,latest=False):return self._fundamental('financials',codes,as_of,latest)
 def guidance(self,codes=None,as_of=None,latest=False):return self._fundamental('guidance',codes,as_of,latest)
 def industry_members(self,as_of,codes=None):
  z=pd.read_parquet(self._path('industry'));t=pd.Timestamp(as_of);start=pd.to_datetime(z.in_date,errors='coerce');end=pd.to_datetime(z.out_date,errors='coerce')
  z=z[start.notna()&start.lt(t)&(end.isna()|end.gt(t))]
  if codes is not None:z=z[z.ts_code.isin([codes] if isinstance(codes,str) else list(codes))]
  return z.reset_index(drop=True)
 def events(self,kind,start=None,end=None,codes=None):
  if kind not in ['top_list','top_inst']:raise ValueError('kind must be top_list or top_inst')
  folder=self.project/'data/limitup_flow'/kind;frames=[]
  for p in sorted(folder.glob('????????.parquet')):
   day=pd.Timestamp(p.stem)
   if start and day<pd.Timestamp(start):continue
   if end and day>pd.Timestamp(end):continue
   z=pd.read_parquet(p)
   if len(z):
    if codes is not None:z=z[z.ts_code.isin([codes] if isinstance(codes,str) else list(codes))]
    if len(z):frames.append(z.assign(date=day))
  return pd.concat([z.dropna(axis=1,how='all') for z in frames],ignore_index=True) if frames else pd.DataFrame()

STORE=AShareStore()
