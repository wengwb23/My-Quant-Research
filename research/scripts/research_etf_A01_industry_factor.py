"""A01: replace only the second factor with lagged equal-industry return minus CSI300."""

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
import numpy as np
import pandas as pd
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY,CATEGORIES
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_A01_industry_factor_results'


def main():
 OUT.mkdir(exist_ok=True)
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 px=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close']).pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 ret=px.pct_change(fill_method=None)
 # Each monthly selection is used only AFTER its signal day, in the following calendar month.
 industry=pd.DataFrame(index=px.index,columns=CATEGORIES,dtype=float)
 for date,g in z.groupby('signal'):
  representatives=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category')
  days=px.index[(px.index>date)&(px.index.to_period('M')==date.to_period('M')+1)]
  for r in representatives.itertuples():
   industry.loc[days,r.category]=ret.loc[days,r.code]
 n=industry.notna().sum(axis=1)
 # Persist known denominators separately: missing quotes do not silently change daily factor weights.
 expected=pd.Series(0,index=px.index,dtype=int)
 for date,g in z.groupby('signal'):
  g=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category')
  days=px.index[(px.index>date)&(px.index.to_period('M')==date.to_period('M')+1)]
  expected.loc[days]=len(g)
 peer_factors={}
 for category in CATEGORIES:
  others=industry.drop(columns=category)
  own_known=industry[category].notna().astype(int)
  valid=n.eq(expected)&expected.ge(5)
  peer_factors[category]=(others.sum(axis=1,min_count=1)/(expected-own_known)).where(valid)
 peers=pd.DataFrame(peer_factors)
 peers.to_parquet(OUT/'lagged_peer_industry_returns.parquet')
 original=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
 rows=[];holdings=[];audit=[];exposures=[];score_rows=[]
 for record in original.itertuples():
  g=z[z.signal.eq(record.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  i=px.index.get_loc(record.signal)
  now=px.iloc[i]/px.iloc[i-20]-1;previous=px.iloc[i-20]/px.iloc[i-40]-1
  results=[]
  for code,row in g.iterrows():
   e=peers[row.category]
   factors=pd.DataFrame({'market':ret['510300.SH'],'second':e-ret['510300.SH']})
   sample=factors.iloc[i-251:i+1].assign(y=ret[code]).dropna()
   short=sample.loc[sample.index>=px.index[i-59]]
   if len(sample)<200 or len(short)<50 or not e.iloc[i-39:i+1].notna().all():
    continue
   fit=lambda a:np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[['market','second']]]),a.y,rcond=None)[0][1:]
   bm,bs=(fit(sample)+fit(short))/2
   E0=(1+e.iloc[i-19:i+1]).prod()-1
   E1=(1+e.iloc[i-39:i-19]).prod()-1
   a0=now[code]-bm*now['510300.SH']-bs*(E0-now['510300.SH'])
   a1=previous[code]-bm*previous['510300.SH']-bs*(E1-previous['510300.SH'])
   old1=previous[code]-row.beta_market*previous['510300.SH']-row.beta_size*(previous['510500.SH']-previous['510300.SH'])
   results.append(dict(code=code,new_A=a0,new_previous=a1,old_A=row.resid_ret20,old_previous=old1))
   exposures.append(dict(entry=record.entry,code=code,bm=bm,bs=bs,sample=len(sample),short=len(short),
                         factor_correlation=sample.market.corr(sample.second)))
  audit.append(dict(entry=record.entry,original_n=len(g),candidate_valid_n=len(results)))
  if len(results)!=len(g):continue
  scores=pd.DataFrame(results).set_index('code')
  for code,s in scores.iterrows():
   score_rows.append(dict(entry=record.entry,code=code,category=g.at[code,'category'],breadth=record.breadth,
                          forward=g.at[code,'forward_return'],**s.to_dict()))
  low=g.sort_values(['vol20','code'])
  for name,prefix in [('original','old'),('industry_peer','new')]:
   current=scores[prefix+'_A'];past=scores[prefix+'_previous']
   flag=current.gt(current.median())&past.gt(past.median())
   order=g.assign(score=current).sort_values(['score','vol20','code'],ascending=[False,True,True])
   order=pd.concat([order.loc[flag.reindex(order.index)],low.loc[~flag.reindex(low.index)]])
   selected=(order if record.breadth>=.7 else low).head(5)
   weights=RANK_WEIGHTS_5 if record.breadth>=.7 else np.repeat(.2,5)
   gross=np.dot(weights,selected.forward_return)
   if name=='original':
    assert selected.index.tolist()==record.adjusted_switch_codes.split(',')
   rows.append(dict(signal=record.signal,entry=record.entry,exit=record.exit,rule=name,breadth=record.breadth,
                    gross=gross,n=len(g),ic=current.corr(g.forward_return,method='spearman'),
                    score_corr=current.corr(scores.old_A,method='spearman')))
   holdings.extend(dict(signal=record.signal,entry=record.entry,rule=name,code=code,weight=float(w)) for code,w in zip(selected.index,weights))
 pd.DataFrame(rows).to_parquet(OUT/'monthly.parquet',index=False)
 pd.DataFrame(holdings).to_parquet(OUT/'holdings.parquet',index=False)
 pd.DataFrame(audit).to_csv(OUT/'coverage_audit.csv',index=False)
 pd.DataFrame(exposures).to_parquet(OUT/'betas.parquet',index=False)
 pd.DataFrame(score_rows).to_parquet(OUT/'scores.parquet',index=False)
 result=pd.DataFrame(rows);w=result.pivot(index='entry',columns='rule',values='gross')
 print('COVERAGE',pd.DataFrame(audit).to_string(index=False))
 print('PAIRED',len(w), 'mean pp',100*(w.industry_peer-w.original).mean())
 print(result.groupby(['rule',result.breadth.ge(.7)])[['gross','ic','score_corr']].agg(['size','mean']).round(4))
 print((w.industry_peer-w.original).groupby(w.index.year).agg(['size','mean']).round(4))


if __name__=='__main__':main()
