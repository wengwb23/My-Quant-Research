"""Predefined 2x2 A-factor experiment: common sector shock and lagged activity spread."""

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
import json
import numpy as np
import pandas as pd
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY,CATEGORIES
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_A02_microstructure_results'
NAMES={'original':'原A','equal_size':'行业共同因子＋原价差','market_activity':'沪深300＋活跃价差','equal_activity':'行业共同因子＋活跃价差'}


def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'strategy_names.json').write_text(json.dumps(NAMES,ensure_ascii=False,indent=2),encoding='utf-8')
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close','amount'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 ret=px.pct_change(fill_method=None)
 amount=raw.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
 # Ratio at d-1 uses amount d-1 divided by mean amounts d-21,...,d-2.
 activity=amount.shift(1)/amount.shift(2).rolling(20,min_periods=20).mean()
 ind=pd.DataFrame(index=px.index,columns=CATEGORIES,dtype=float)
 act=ind.copy();expected=pd.Series(0,index=px.index,dtype=int)
 for signal,g in z.groupby('signal'):
  reps=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category')
  days=px.index[(px.index>signal)&(px.index.to_period('M')==signal.to_period('M')+1)]
  expected.loc[days]=len(reps)
  for row in reps.itertuples():
   ind.loc[days,row.category]=ret.loc[days,row.code]
   act.loc[days,row.category]=activity.loc[days,row.code]
 valid=ind.notna().sum(axis=1).eq(expected)&act.notna().sum(axis=1).eq(expected)&expected.ge(5)
 peers={};highs={};lows={}
 # All candidate factors share exactly the same quote-complete daily sample mask.
 for category in CATEGORIES:
  other=ind.drop(columns=category);a=act.drop(columns=category)
  ranks=a.rank(axis=1,method='first')
  k=(a.notna().sum(axis=1)//2)
  lo=ranks.le(k,axis=0);hi=ranks.gt(a.notna().sum(axis=1)-k,axis=0)
  peers[category]=other.mean(axis=1).where(valid)
  highs[category]=other.where(hi).sum(axis=1,min_count=1).div(k).where(valid)
  lows[category]=other.where(lo).sum(axis=1,min_count=1).div(k).where(valid)
 peers=pd.DataFrame(peers);highs=pd.DataFrame(highs);lows=pd.DataFrame(lows)
 pd.concat({'equal':peers,'high_activity':highs,'low_activity':lows},axis=1).to_parquet(OUT/'factor_legs.parquet')
 baseline=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
 rows=[];holds=[];scores_all=[];exposures=[];audits=[]
 for record in baseline.itertuples():
  g=z[z.signal.eq(record.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  i=px.index.get_loc(record.signal)
  now=px.iloc[i]/px.iloc[i-20]-1;past=px.iloc[i-20]/px.iloc[i-40]-1
  result={name:[] for name in NAMES}
  for code,row in g.iterrows():
   e=peers[row.category];h=highs[row.category];l=lows[row.category]
   mask=e.notna()&h.notna()&l.notna()
   if not mask.iloc[i-39:i+1].all():continue
   legs={'market':ret['510300.SH'],'equal':e,'size_hi':ret['510500.SH'],'size_lo':ret['510300.SH'],'activity_hi':h,'activity_lo':l}
   for name,first,second in [('equal_size','equal','size'),('market_activity','market','activity'),('equal_activity','equal','activity')]:
    factors=pd.DataFrame({'f1':legs[first],'f2':legs[second+'_hi']-legs[second+'_lo']}).where(mask)
    long=factors.iloc[i-251:i+1].assign(y=ret[code]).dropna()
    short=long.loc[long.index>=px.index[i-59]]
    if len(long)<200 or len(short)<50:continue
    fit=lambda x:np.linalg.lstsq(np.column_stack([np.ones(len(x)),x[['f1','f2']]]),x.y,rcond=None)[0][1:]
    b1,b2=(fit(long)+fit(short))/2
    def score(start,stop):
     cum=lambda series:(1+series.iloc[start:stop]).prod()-1
     ri=now[code] if stop==i+1 else past[code]
     return ri-b1*cum(legs[first])-b2*(cum(legs[second+'_hi'])-cum(legs[second+'_lo']))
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
