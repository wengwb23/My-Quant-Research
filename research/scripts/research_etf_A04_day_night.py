"""Two time-of-day market factors, with arithmetic and exact-log controls."""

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
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY,CATEGORIES
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_A04_day_night_results'
NAMES={'original':'原A','original_log':'原双因子／对数口径',
       'split_simple':'隔夜＋日内／旧式累计口径','split_log':'隔夜＋日内／对数口径'}


def fit(frame):
 x=np.column_stack([np.ones(len(frame)),frame[['f1','f2']]])
 coef=np.linalg.lstsq(x,frame.y,rcond=None)[0]
 error=frame.y.to_numpy()-x@coef
 variance=((frame.y-frame.y.mean())**2).sum()
 r2=1-float(error@error)/variance
 return coef,r2


def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'strategy_names.json').write_text(json.dumps(NAMES,ensure_ascii=False,indent=2),encoding='utf-8')
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close','open','adj_factor'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 ret=px.pct_change(fill_method=None)
 logs=np.log(px/px.shift())
 market=raw[raw.ts_code.eq('510300.SH')].set_index('date').reindex(px.index)
 adjusted_open=(market.open*market.adj_factor).where(lambda x:x>0)
 night=adjusted_open/px['510300.SH'].shift()-1
 day=px['510300.SH']/adjusted_open-1
 night_log=np.log1p(night);day_log=np.log1p(day)
 check=pd.DataFrame({'r':ret['510300.SH'],'night':night,'day':day,'log_r':logs['510300.SH'],
                     'night_log':night_log,'day_log':day_log}).dropna()
 assert np.allclose(check.r,check.night+check.day+check.night*check.day,atol=1e-12)
 assert np.allclose(check.log_r,check.night_log+check.day_log,atol=1e-12)
 check.to_parquet(OUT/'market_day_night.parquet')
 factors={
  'original_log':pd.DataFrame({'f1':logs['510300.SH'],'f2':logs['510500.SH']-logs['510300.SH']}),
  'split_simple':pd.DataFrame({'f1':night,'f2':day}),
  'split_log':pd.DataFrame({'f1':night_log,'f2':day_log}),
 }
 # The same known benchmark dates are used for all newly estimated models.
 valid=np.isfinite(pd.concat(factors.values(),axis=1)).all(axis=1)
 baseline=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
 rows=[];holds=[];scores_all=[];exposures=[];audits=[]
 for record in baseline.itertuples():
  g=z[z.signal.eq(record.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  i=px.index.get_loc(record.signal)
  now=px.iloc[i]/px.iloc[i-20]-1;past=px.iloc[i-20]/px.iloc[i-40]-1
  result={name:[] for name in NAMES}
  for code,row in g.iterrows():
   if not valid.iloc[i-39:i+1].all():continue
   for name,factor in factors.items():
    target=ret[code] if name=='split_simple' else logs[code]
    frame=factor.where(valid).assign(y=target)
    long=frame.iloc[i-251:i+1].dropna()
    short=long.loc[long.index>=px.index[i-59]]
    if len(long)<200 or len(short)<50:continue
    long_coef,long_r2=fit(long);short_coef,short_r2=fit(short)
    alpha,b1,b2=(long_coef+short_coef)/2
    def score(start,stop):
     if name=='split_simple':
      compound=lambda v:(1+v.iloc[start:stop]).prod()-1
      ri=now[code] if stop==i+1 else past[code]
      return ri-b1*compound(night)-b2*compound(day)
     ri=np.log1p(now[code]) if stop==i+1 else np.log1p(past[code])
     return ri-b1*factor.f1.iloc[start:stop].sum()-b2*factor.f2.iloc[start:stop].sum()
    result[name].append(dict(code=code,A=score(i-19,i+1),previous=score(i-39,i-19)))
    row_out=dict(entry=record.entry,rule=name,code=code,b1=b1,b2=b2,alpha=alpha,
                 b1_short=short_coef[1],b1_long=long_coef[1],b2_short=short_coef[2],b2_long=long_coef[2],
                 n_long=len(long),n_short=len(short),r2_long=long_r2,r2_short=short_r2,
                 factor_corr=long.f1.corr(long.f2))
    if name=='split_log':
     x=np.column_stack([np.ones(len(long)),long.f1+long.f2])
     coef=np.linalg.lstsq(x,long.y,rcond=None)[0]
     err=long.y.to_numpy()-x@coef
     one_r2=1-float(err@err)/((long.y-long.y.mean())**2).sum()
     short_x=np.column_stack([np.ones(len(short)),short.f1+short.f2])
     short_one=np.linalg.lstsq(short_x,short.y,rcond=None)[0]
     one_beta=(coef[1]+short_one[1])/2
     one_score=np.log1p(now[code])-one_beta*logs['510300.SH'].iloc[i-19:i+1].sum()
     row_out.update(beta_common=(b1+b2)/2,beta_timing=(b1-b2)/2,
                    incremental_r2=long_r2-one_r2,night_vol=long.f1.std(),day_vol=long.f2.std(),
                    market_only_beta=one_beta,A_market_only=one_score)
    exposures.append(row_out)
  audits.append(dict(entry=record.entry,original_n=len(g),**{name:len(result[name]) for name in NAMES if name!='original'}))
  if any(len(result[name])!=len(g) for name in NAMES if name!='original'):continue
  result['original']=[dict(code=code,A=row.resid_ret20,previous=past[code]-row.beta_market*past['510300.SH']-row.beta_size*(past['510500.SH']-past['510300.SH'])) for code,row in g.iterrows()]
  low=g.sort_values(['vol20','code'])
  for name,values in result.items():
   s=pd.DataFrame(values).set_index('code')
   flag=s.A.gt(s.A.median())&s.previous.gt(s.previous.median())
   order=g.assign(score=s.A).sort_values(['score','vol20','code'],ascending=[False,True,True])
   order=pd.concat([order.loc[flag.reindex(order.index)],low.loc[~flag.reindex(low.index)]])
   selected=(order if record.breadth>=.7 else low).head(5)
   weights=RANK_WEIGHTS_5 if record.breadth>=.7 else np.repeat(.2,5)
   if name=='original':assert selected.index.tolist()==record.adjusted_switch_codes.split(',')
   rows.append(dict(signal=record.signal,entry=record.entry,exit=record.exit,rule=name,breadth=record.breadth,n=len(g),
                    gross=np.dot(weights,selected.forward_return),ic=s.A.corr(g.forward_return,method='spearman'),
                    top_bottom=g.loc[s.A.nlargest(5).index].forward_return.mean()-g.loc[s.A.nsmallest(5).index].forward_return.mean(),
                    score_corr=s.A.corr(g.resid_ret20,method='spearman')))
   holds.extend(dict(signal=record.signal,entry=record.entry,rule=name,code=code,weight=float(w)) for code,w in zip(selected.index,weights))
   scores_all.extend(dict(entry=record.entry,rule=name,code=code,A=s.at[code,'A'],previous=s.at[code,'previous'],forward=g.at[code,'forward_return'],breadth=record.breadth) for code in g.index)
 pd.DataFrame(rows).to_parquet(OUT/'monthly.parquet',index=False)
 pd.DataFrame(holds).to_parquet(OUT/'holdings.parquet',index=False)
 pd.DataFrame(scores_all).to_parquet(OUT/'scores.parquet',index=False)
 pd.DataFrame(exposures).to_parquet(OUT/'betas.parquet',index=False)
 pd.DataFrame(audits).to_csv(OUT/'coverage_audit.csv',index=False)
 m=pd.DataFrame(rows)
 assert m.groupby('entry').size().eq(len(NAMES)).all()
 print('PAIRED MONTHS',m.entry.nunique(),m.entry.min(),m.entry.max())
 print(m.groupby(['rule',m.breadth.ge(.7)])[['gross','ic','top_bottom','score_corr']].mean().round(5))


if __name__=='__main__':main()
