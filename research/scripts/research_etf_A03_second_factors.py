"""Freeze CSI300 as factor 1; compare predefined sector-level factor-2 mechanisms."""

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

OUT=ROOT/'research/results/research_etf_A03_second_factor_results'
NAMES={
 'original':'原A',
 'matched_size':'原价差／共同日样本',
 'peer':'其他行业整体−300',
 'activity':'异常活跃−安静',
 'momentum20':'20日强势−弱势',
 'short5':'5日强势−弱势',
 'vol20':'高波−低波',
 'downside20':'高下行波动−低下行波动',
 'vov20':'波动不稳−波动稳定',
 'illiquidity20':'高价格冲击−低价格冲击',
 'intraday20':'日内主导−隔夜主导',
}


def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'strategy_names.json').write_text(json.dumps(NAMES,ensure_ascii=False,indent=2),encoding='utf-8')
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close','open','adj_factor','amount'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 ret=px.pct_change(fill_method=None)
 amount=raw.pivot(index='date',columns='ts_code',values='amount').reindex_like(px).where(lambda a:a>0)
 adjusted_open=raw.assign(value=raw.open*raw.adj_factor).pivot(index='date',columns='ts_code',values='value').reindex_like(px)
 intraday=np.log(px/adjusted_open)
 overnight=np.log(adjusted_open/px.shift())
 v5=ret.rolling(5,min_periods=5).std()
 features={
  'activity':amount.shift()/amount.shift(2).rolling(20,min_periods=20).mean(),
  'momentum20':px.shift()/px.shift(21)-1,
  'short5':px.shift()/px.shift(6)-1,
  'vol20':ret.rolling(20,min_periods=20).std().shift(),
  'downside20':ret.clip(upper=0).pow(2).rolling(20,min_periods=20).mean().pow(.5).shift(),
  'vov20':(v5.rolling(20,min_periods=20).std()/v5.rolling(20,min_periods=20).mean()).shift(),
  'illiquidity20':(ret.abs()/amount).rolling(20,min_periods=20).mean().shift(),
  'intraday20':(intraday-overnight).rolling(20,min_periods=20).sum().shift(),
 }
 ind=pd.DataFrame(index=px.index,columns=CATEGORIES,dtype=float)
 state={key:ind.copy() for key in features}
 expected=pd.Series(0,index=px.index,dtype=int)
 for signal,g in z.groupby('signal'):
  reps=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category')
  days=px.index[(px.index>signal)&(px.index.to_period('M')==signal.to_period('M')+1)]
  expected.loc[days]=len(reps)
  for row in reps.itertuples():
   ind.loc[days,row.category]=ret.loc[days,row.code]
   for key,frame in features.items():state[key].loc[days,row.category]=frame.loc[days,row.code]
 valid=ind.notna().sum(axis=1).eq(expected)&expected.ge(5)
 for frame in state.values():valid &= np.isfinite(frame).sum(axis=1).eq(expected)
 pd.DataFrame({'expected':expected,'valid':valid}).to_parquet(OUT/'daily_coverage.parquet')
 # Group membership for day d is determined entirely by information through day d-1.
 legs={}
 for category in CATEGORIES:
  other=ind.drop(columns=category)
  legs[('matched_size','high',category)]=ret['510500.SH'].where(valid)
  legs[('matched_size','low',category)]=ret['510300.SH'].where(valid)
  legs[('peer','high',category)]=other.mean(axis=1).where(valid)
  legs[('peer','low',category)]=ret['510300.SH'].where(valid)
  for key,frame in state.items():
   a=frame.drop(columns=category)
   rank=a.rank(axis=1,method='first')
   count=a.notna().sum(axis=1);half=count//2
   high=rank.gt(count-half,axis=0);low=rank.le(half,axis=0)
   legs[(key,'high',category)]=other.where(high).sum(axis=1,min_count=1).div(half).where(valid)
   legs[(key,'low',category)]=other.where(low).sum(axis=1,min_count=1).div(half).where(valid)
 leg_frame=pd.DataFrame(legs)
 leg_frame.columns.names=['factor','leg','excluded_category']
 leg_frame.to_parquet(OUT/'factor_legs.parquet')
 baseline=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
 rows=[];holds=[];scores_all=[];exposures=[];audits=[]
 for record in baseline.itertuples():
  g=z[z.signal.eq(record.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  i=px.index.get_loc(record.signal)
  now=px.iloc[i]/px.iloc[i-20]-1;past=px.iloc[i-20]/px.iloc[i-40]-1
  result={name:[] for name in NAMES}
  for code,row in g.iterrows():
   if not valid.iloc[i-39:i+1].all():continue
   for name in NAMES:
    if name=='original':continue
    hi=leg_frame[(name,'high',row.category)];lo=leg_frame[(name,'low',row.category)]
    factors=pd.DataFrame({'f1':ret['510300.SH'],'f2':hi-lo}).where(valid)
    long=factors.iloc[i-251:i+1].assign(y=ret[code]).dropna()
    short=long.loc[long.index>=px.index[i-59]]
    if len(long)<200 or len(short)<50:continue
    fit=lambda x:np.linalg.lstsq(np.column_stack([np.ones(len(x)),x[['f1','f2']]]),x.y,rcond=None)[0][1:]
    b1,b2=(fit(long)+fit(short))/2
    def score(start,stop):
     cum=lambda series:(1+series.iloc[start:stop]).prod()-1
     ri=now[code] if stop==i+1 else past[code]
     return ri-b1*cum(ret['510300.SH'])-b2*(cum(hi)-cum(lo))
    result[name].append(dict(code=code,A=score(i-19,i+1),previous=score(i-39,i-19)))
    exposures.append(dict(entry=record.entry,rule=name,code=code,b1=b1,b2=b2,n_long=len(long),n_short=len(short),factor_corr=long.f1.corr(long.f2)))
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
