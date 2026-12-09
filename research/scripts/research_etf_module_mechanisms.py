"""Frozen-rule factorial ablation and conditional return decomposition."""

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
from datetime import datetime
from itertools import product,permutations
import json,hashlib,sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_frozen_validation import context,select,market_arrays,arrays_for,OUT as PRIOR
from etf_validation_engine import simulate,risk_metrics
from research_context import hac

OUT=PROJECT_ROOT/'research/results/research_etf_module_mechanisms_results'
TILT=np.array([.30,.25,.20,.15,.10]);EQUAL=np.repeat(.2,5)
CORE=[dict(name=f'{s}_{f}_{w}',score=s,filter=f,weight=w,branch='switch')
      for s,f,w in product(['raw','A'],['single','dual'],['equal','tilt'])]
SPECS=CORE+[dict(name=f'{s}_always_strength',score=s,filter='dual',weight='tilt',branch='strength') for s in ['A','raw']]+[
 dict(name='always_low',score='A',filter='dual',weight='equal',branch='low')]

def register():
 OUT.mkdir(exist_ok=True)
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),history_end='2026-11-02',live_changes=False,
  experiments=SPECS,primary='2x2x2 factorial; all switched strategies retain original low-breadth branch',
  single='Rank by current score without previous-window median gate; no standalone current-median eligibility gate.',
  questions=['current raw vs A','previous-window joint gate vs pure current ranking','rank tilt vs equal within same five','strength minus low conditional on breadth'],
  conditions=['all','high B>=.7','low B<.7','2020-2022 high','2023-2026 high','first-high vs consecutive-high'],
  bootstrap=dict(draws=5000,block=6,seed=2026111121,method='circular 6-month resampling of entire 82-month calendar, conditions resampled jointly'),
  decomposition='Paired gross forward return = known target beta times realized future two-factor returns + unexplained remainder; diagnostic, not proof of causality or pure alpha.',
  caveats='Exploratory in-sample mechanism diagnosis; no familywise correction or claim of fresh out-of-sample confirmation; no candidate promoted.',
  hashes={f:hashlib.sha256((PRIOR/f).read_bytes()).hexdigest() for f in ['deterministic_plans.npz','months.parquet','input_fingerprints.json']})
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['hashes']==protocol['hashes']
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 print('REGISTERED',flush=True)

def ordered(g,score,previous,dual):
 low=np.lexsort((np.array(g.index),g.vol20.to_numpy()))
 order=np.lexsort((np.array(g.index),g.vol20.to_numpy(),-score))
 if dual:
  flag=(score>np.median(score))&(previous>np.median(previous))
  return np.r_[order[flag[order]],low[~flag[low]]][:5],int(flag.sum())
 return order[:5],len(g)

def run():
 base,groups,px,codes=context();lookup={c:i for i,c in enumerate(codes)}
 ids=np.full((len(SPECS),len(base),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
 rows=[];holdings=[]
 for j,r in enumerate(base.itertuples()):
  g=groups[j];pos=px.index.get_loc(r.signal)
  now=(px.iloc[pos]/px.iloc[pos-20]-1).reindex(g.index).to_numpy()
  past=(px.iloc[pos-20]/px.iloc[pos-40]-1).reindex(g.index).to_numpy()
  _,_,_,a,p,_=select(g,px,r.signal,fixed_breadth=r.breadth)
  low=np.lexsort((np.array(g.index),g.vol20.to_numpy()))[:5]
  forward=(px.loc[r.exit,g.index]/px.loc[r.entry,g.index]-1).to_numpy()
  futurem=px.at[r.exit,'510300.SH']/px.at[r.entry,'510300.SH']-1
  futures=px.at[r.exit,'510500.SH']/px.at[r.entry,'510500.SH']-1-futurem
  assert np.isfinite(forward).all()
  for spec_index,spec in enumerate(SPECS):
   score,prev=(a,p) if spec['score']=='A' else (now,past)
   choice,qualified=ordered(g,score,prev,spec['filter']=='dual')
   w=TILT if spec['weight']=='tilt' else EQUAL
   strong=float(np.dot(w,forward[choice]));lowgross=float(np.dot(EQUAL,forward[low]))
   bm=float(np.dot(w,g.beta_market.to_numpy()[choice]));bs=float(np.dot(w,g.beta_size.to_numpy()[choice]))
   use_strength=(spec['branch']=='strength' or (spec['branch']=='switch' and r.breadth>=.7))
   actual_choice=choice if use_strength else low;actual_w=w if use_strength else EQUAL
   ids[spec_index,j]=[lookup[c] for c in g.index[actual_choice]];weights[spec_index,j]=actual_w
   rows.append(dict(rule=spec['name'],signal=r.signal,entry=r.entry,exit=r.exit,breadth=r.breadth,
    high=r.breadth>=.7,score=spec['score'],filter=spec['filter'],weight=spec['weight'],branch=spec['branch'],
    gross=float(np.dot(actual_w,forward[actual_choice])),strength_gross=strong,low_gross=lowgross,
    bm=bm,bs=bs,market_piece=bm*futurem,spread_piece=bs*futures,
    unexplained=strong-bm*futurem-bs*futures,market20=float(px.iloc[pos]['510300.SH']/px.iloc[pos-20]['510300.SH']-1),
    size20=float(px.iloc[pos]['510500.SH']/px.iloc[pos-20]['510500.SH']-1-(px.iloc[pos]['510300.SH']/px.iloc[pos-20]['510300.SH']-1)),
    market_vol=float(np.log(px['510300.SH']/px['510300.SH'].shift()).iloc[pos-19:pos+1].std()),qualified=qualified,
    changed_vs_ungated=int(5-len(set(choice)&set(ordered(g,score,prev,False)[0])))))
   holdings.extend(dict(rule=spec['name'],entry=r.entry,signal=r.signal,code=c,weight=float(wi)) for c,wi in zip(g.index[actual_choice],actual_w))
 dates,close,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 params=arrays_for(SPECS,base,dates)
 results=simulate(ids,weights,*params,close,opening,closing,split,rounding,dv,pay)
 metrics=pd.concat([pd.DataFrame(SPECS),risk_metrics(*results,dates,params[1],rf,market)],axis=1)
 metrics.to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig')
 nav=pd.DataFrame(results[0].T,index=dates,columns=[s['name'] for s in SPECS]);nav.to_parquet(OUT/'daily_nav.parquet')
 ref=pd.read_parquet(PRIOR/'deterministic_nav.parquet').original
 assert np.allclose(nav.A_dual_tilt,ref,atol=1e-7)
 assert np.isclose(metrics.set_index('name').at['A_dual_tilt','net_return'],2.14583)
 assert np.isclose(metrics.set_index('name').at['raw_dual_tilt','net_return'],1.03732,atol=.00002)
 pd.DataFrame(rows).to_parquet(OUT/'monthly.parquet',index=False)
 pd.DataFrame(holdings).to_parquet(OUT/'holdings.parquet',index=False)
 np.savez_compressed(OUT/'plans.npz',ids=ids,weights=weights)
 (OUT/'specifications.json').write_text(json.dumps(SPECS,indent=2),encoding='utf-8')
 # Exact order-averaged attribution of cumulative-return differences, not causal attribution.
 v={tuple([s['score']=='A',s['filter']=='dual',s['weight']=='tilt']):metrics.iloc[i].net_return for i,s in enumerate(CORE)}
 shap=np.zeros(3)
 for order in permutations(range(3)):
  state=[False]*3
  for k in order:
   before=v[tuple(state)];state[k]=True;shap[k]+=(v[tuple(state)]-before)/6
 assert np.isclose(shap.sum(),v[(True,True,True)]-v[(False,False,False)])
 pd.DataFrame({'module':['A instead of raw','dual-window gate','rank tilt'],'net_return_pp':shap*100}).to_csv(OUT/'shapley.csv',index=False)
 print(metrics[['name','net_return','sharpe','max_drawdown','turnover','fees']].round(4).to_string(index=False),flush=True)

def analyze():
 z=pd.read_parquet(OUT/'monthly.parquet');original=z.query("rule=='A_dual_tilt'").set_index('entry').sort_index()
 m=original[['breadth','high','market20','size20','market_vol']].copy()
 for rule in [s['name'] for s in CORE]:m[rule]=z[z.rule.eq(rule)].set_index('entry').strength_gross
 m['low']=original.low_gross
 comparisons={
  'A_vs_raw':m.A_dual_tilt-m.raw_dual_tilt,
  'gate_A':m.A_dual_tilt-m.A_single_tilt,
  'tilt_A':m.A_dual_tilt-m.A_dual_equal,
  'strength_vs_low':m.A_dual_tilt-m.low,
  'raw_strength_vs_low':m.raw_dual_tilt-m.low}
 for key,value in comparisons.items():m[key]=value
 m['consecutive_high']=m.high&m.high.shift(fill_value=False)
 m['first_high']=m.high&~m.high.shift(fill_value=False)
 masks={'all':np.ones(len(m),bool),'high':m.high.to_numpy(),'low':~m.high.to_numpy(),
        'early_high':(m.high&(m.index.year<=2022)).to_numpy(),
        'late_high':(m.high&(m.index.year>=2023)).to_numpy(),
        'first_high':m.first_high.to_numpy(),'consecutive_high':m.consecutive_high.to_numpy()}
 rng=np.random.default_rng(2026111121);n=len(m);nboot=5000
 idx=((rng.integers(0,n,(nboot,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(nboot,-1)[:,:n]
 stats=[];reg=[]
 for key,value in comparisons.items():
  a=value.to_numpy()
  for label,mask in masks.items():
   sample=a[mask];selected=mask[idx];den=selected.sum(axis=1)
   boot=(a[idx]*selected).sum(axis=1)/np.maximum(den,1);boot=boot[den>0]
   lo,hi=np.quantile(boot,[.025,.975])
   stats.append(dict(comparison=key,condition=label,n=len(sample),mean=sample.mean(),median=np.median(sample),hac_t=hac(sample,3),
    ci_low=lo,ci_high=hi,positive_rate=np.mean(sample>0),omit_best3=np.mean(np.sort(sample)[:-3]) if len(sample)>3 else np.nan))
  for controlled in [False,True]:
   cols=['breadth']+(['market20','size20','market_vol'] if controlled else [])
   fit=sm.OLS(a,sm.add_constant(m[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
   lo,hi=fit.conf_int().loc['breadth']
   reg.append(dict(comparison=key,controlled=controlled,n=n,breadth_coefficient=fit.params.breadth,
     breadth_t=fit.tvalues.breadth,ci_low=lo,ci_high=hi,r2=fit.rsquared))
 pd.DataFrame(stats).to_csv(OUT/'conditional_differences.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(reg).to_csv(OUT/'breadth_regressions.csv',index=False,encoding='utf-8-sig')
 m.to_csv(OUT/'mechanism_monthly.csv',encoding='utf-8-sig')
 pieces=[]
 raw=z.query("rule=='raw_dual_tilt'").set_index('entry').sort_index()
 for name,mask in masks.items():
  for kind,frame in [('original',original),('raw',raw),('difference',original.select_dtypes('number')-raw.select_dtypes('number'))]:
   row=dict(condition=name,kind=kind,n=int(mask.sum()))
   row.update({c:float(frame.loc[mask,c].mean()) for c in ['strength_gross','bm','bs','market_piece','spread_piece','unexplained']})
   assert np.isclose(row['strength_gross'],row['market_piece']+row['spread_piece']+row['unexplained'])
   pieces.append(row)
 pd.DataFrame(pieces).to_csv(OUT/'two_factor_decomposition.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(stats).query("condition in ['high','low']").to_csv(OUT/'headline.csv',index=False)
 (OUT/'checks.json').write_text(json.dumps(dict(original_daily_nav_match=True,raw_momentum_return_match=True,two_factor_additivity=True,shapley_additivity=True),indent=2),encoding='utf-8')
 print(pd.DataFrame(stats).query("condition in ['high','low']")[['comparison','condition','n','mean','ci_low','ci_high']].round(5).to_string(index=False),flush=True)
 print('DECOMPOSITION',pd.DataFrame(pieces).query("condition=='high'").to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='register':register()
 elif sys.argv[1]=='run':run()
 elif sys.argv[1]=='analyze':analyze()
