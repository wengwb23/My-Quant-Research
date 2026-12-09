"""Rotation-gate mechanism audit, paired reset accounts and execution stress."""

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
import json,hashlib,sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_frozen_validation import context,select,market_arrays,arrays_for,OUT as FROZEN
from research_etf_module_mechanisms import ordered,TILT,OUT as MODULES
from etf_validation_engine import simulate,risk_metrics

OUT=PROJECT_ROOT/'research/results/research_etf_rotation_gate_results'
RULES=['A_dual_tilt','A_single_tilt']

def register():
 OUT.mkdir(exist_ok=True)
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,history_end='2026-11-02',
  primary='Compare original vs no previous-window gate, no other signal/weight/universe changes',
  accounts='Independent 10000 accounts for each 12 consecutive holding periods (70 monthly starts); January-to-next-January slices, 2026 YTD separately; standard and combined execution stress',
  stress='Commission .001 minimum 10; signal execution delayed one extra trading day, open fill; .0015 slippage on buys and sells; same shifted terminal open',
  rotation='1-overlap(current top5 A, previous nonoverlapping 20-day top5 A)/5; current signal betas and same current industry representatives; high-rotation >=.6 (at least 3 names change), no threshold search',
  decomposition='Original-minus-single gross return: sum((original weight-single weight)*future industry return), groups defined on signal-date A and prior A, including shared reweighting',
  bootstrap=dict(draws=5000,monthly_block=6,rolling_account_block=12,seed=2026111131),
  limitations='Exploratory historical diagnoses; overlapping rolling windows are not independent; not fresh out-of-sample, no model or threshold promoted.',
  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [MODULES/'plans.npz',MODULES/'specifications.json',FROZEN/'months.parquet',FROZEN/'input_fingerprints.json']})
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==protocol['inputs']
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 print('REGISTERED',flush=True)

def accounts():
 codes=json.loads((FROZEN/'codes.json').read_text());months=pd.read_parquet(FROZEN/'months.parquet')
 dates,close,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 specs=json.loads((MODULES/'specifications.json').read_text());positions=[next(i for i,s in enumerate(specs) if s['name']==r) for r in RULES]
 plans=np.load(MODULES/'plans.npz');ids=plans['ids'][positions];weights=plans['weights'][positions]
 rows=[];navs={}
 for cost in ['standard','combined']:
  for j in range(len(months)):
   available=j+12<len(months)
   if not available and months.entry.iloc[j].month!=1:continue
   tests=['rolling12'] if available else ['ytd']
   if j==0:tests.append('full')
   for kind in tests:
    params=arrays_for([{'name':'combined' if cost=='combined' else 'original'}]*2,months.iloc[j:],dates)
    entries,ends,modes,commission,minimum=params
    if kind=='rolling12':ends[:]=dates.get_loc(months.entry.iloc[j+12])+(cost=='combined')
    offset=int(entries[0,0]);entries=entries-offset;ends=ends-offset
    subdates=dates[offset:];subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
    result=simulate(np.ascontiguousarray(ids[:,j:]),np.ascontiguousarray(weights[:,j:]),entries,ends,modes,commission,minimum,
      close[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],dv[offset:],subpay)
    metrics=risk_metrics(*result,subdates,ends,rf[offset:],market[offset:])
    for k,rule in enumerate(RULES):
     row=metrics.iloc[k].to_dict();row.update(rule=rule,cost=cost,test=kind,start_month=str(months.entry.iloc[j].to_period('M')),january=months.entry.iloc[j].month==1)
     rows.append(row)
     navs[f'{cost}_{kind}_{row["start_month"]}_{rule}']=pd.Series(result[0][k,:ends[k]+1],index=subdates[:ends[k]+1])
  print('ACCOUNTS',cost,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 annual=metrics[metrics.january&metrics.test.isin(['rolling12','ytd'])].copy()
 annual.to_csv(OUT/'annual_metrics.csv',index=False,encoding='utf-8-sig')
 original=metrics.query("cost=='standard' and test=='full' and rule=='A_dual_tilt'").iloc[0]
 assert np.isclose(original.net_return,2.14583)
 oldnav=pd.read_parquet(MODULES/'daily_nav.parquet').A_dual_tilt.loc[:'2026-11-02']
 newnav=navs['standard_full_2020-01_A_dual_tilt']
 assert np.allclose(oldnav,newnav,atol=1e-7)
 oldrolling=pd.read_csv(PROJECT_ROOT/'research/results/research_etf_validation_followup_results/fixed_year_metrics.csv').set_index('start_month')
 newrolling=metrics.query("cost=='standard' and test=='rolling12' and rule=='A_dual_tilt'").set_index('start_month')
 assert np.allclose(oldrolling.net_return,newrolling.net_return,atol=1e-10)
 out=metrics.query("test=='full'")[['rule','cost','net_return','sharpe','max_drawdown','fees']]
 print(out.round(5).to_string(index=False),flush=True)

def mechanisms():
 base,groups,px,codes=context();rows=[];detail=[]
 for j,r in enumerate(base.itertuples()):
  g=groups[j];_,_,_,a,p,_=select(g,px,r.signal,fixed_breadth=r.breadth)
  dual,n=ordered(g,a,p,True);single,_=ordered(g,a,p,False);prior,_=ordered(g,p,a,False)
  wd=np.zeros(len(g));ws=wd.copy();wd[dual]=TILT;ws[single]=TILT
  future=(px.loc[r.exit,g.index]/px.loc[r.entry,g.index]-1).to_numpy()
  flag=(a>np.median(a))&(p>np.median(p));rotation=1-len(set(single)&set(prior))/5
  for k,c in enumerate(g.index):
   if wd[k]==ws[k]:continue
   if ws[k]>0 and wd[k]==0:
    typ='new_leader_excluded' if a[k]>np.median(a) and p[k]<=np.median(p) else 'other_removed'
   elif ws[k]==0 and wd[k]>0:typ='persistent_added' if flag[k] else 'lowvol_fill_added'
   else:typ='shared_reweighted'
   detail.append(dict(entry=r.entry,high=r.breadth>=.7,category=g.at[c,'category'],code=c,kind=typ,
    current_A=a[k],previous_A=p[k],dual_weight=wd[k],single_weight=ws[k],forward_return=future[k],
    contribution=(wd[k]-ws[k])*future[k]))
  i=px.index.get_loc(r.signal);market20=float(px.iloc[i]['510300.SH']/px.iloc[i-20]['510300.SH']-1)
  rows.append(dict(signal=r.signal,entry=r.entry,exit=r.exit,breadth=r.breadth,high=r.breadth>=.7,
   rotation=rotation,changed=len(set(dual)^set(single))//2,qualified=n,
   dual_gross=float(wd@future),single_gross=float(ws@future),gate_delta=float((wd-ws)@future),
   market20=market20,market_vol=float(np.log(px['510300.SH']/px['510300.SH'].shift()).iloc[i-19:i+1].std())))
 m=pd.DataFrame(rows).set_index('entry');d=pd.DataFrame(detail)
 summed=d.groupby('entry').contribution.sum().reindex(m.index,fill_value=0)
 assert np.allclose(summed,m.gate_delta,atol=1e-12)
 m['first_high']=m.high&~m.high.shift(fill_value=False)
 m['high_rotation']=m.rotation.ge(.6-1e-10)
 m.to_csv(OUT/'monthly_rotation.csv',encoding='utf-8-sig');d.to_csv(OUT/'industry_contributions.csv',index=False,encoding='utf-8-sig')
 n=len(m);rng=np.random.default_rng(2026111131)
 idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 masks=dict(high=m.high,high_rotation=m.high&m.high_rotation,low_rotation=m.high&~m.high_rotation,
  first_high=m.first_high,continuing_high=m.high&~m.first_high)
 summary=[]
 for name,mask in masks.items():
  values=m.gate_delta.to_numpy();mask=mask.to_numpy();take=mask[idx];den=take.sum(axis=1)
  boot=(values[idx]*take).sum(axis=1)/np.maximum(den,1);boot=boot[den>0]
  lo,hi=np.quantile(boot,[.025,.975])
  summary.append(dict(condition=name,n=int(mask.sum()),mean=m.loc[mask,'gate_delta'].mean(),ci_low=lo,ci_high=hi,
    mean_rotation=m.loc[mask,'rotation'].mean()))
 pd.DataFrame(summary).to_csv(OUT/'rotation_conditions.csv',index=False,encoding='utf-8-sig')
 h=m[m.high];reg=[]
 for controls in [False,True]:
  columns=['rotation']+(['breadth','market20','market_vol'] if controls else [])
  fit=sm.OLS(h.gate_delta,sm.add_constant(h[columns])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
  low,high=fit.conf_int().loc['rotation']
  reg.append(dict(controls=controls,n=len(h),coefficient=fit.params.rotation,t=fit.tvalues.rotation,ci_low=low,ci_high=high,r2=fit.rsquared))
 pd.DataFrame(reg).to_csv(OUT/'rotation_regressions.csv',index=False)
 contributions=d[d.high].pivot_table(index='entry',columns='kind',values='contribution',aggfunc='sum',fill_value=0).reindex(h.index,fill_value=0)
 contributions.to_csv(OUT/'monthly_contribution_parts.csv',encoding='utf-8-sig')
 print(pd.DataFrame(summary).round(5).to_string(index=False),flush=True)
 print('REGRESSIONS',pd.DataFrame(reg).round(5).to_string(index=False),flush=True)
 print('PARTS',contributions.mean().to_dict(),flush=True)

def leave_years():
 # Supplemental audit registered after seeing the annual contrast, not a new trading rule.
 note=OUT/'leave_year_protocol.json'
 if not note.exists():note.write_text(json.dumps(dict(registered_at=datetime.now().astimezone().isoformat(),
  reason='Annual contrast differs across 2020 and 2025; test every calendar holding-entry year, not only the favorable year.',
  years=list(range(2020,2027)),rule='Hold cash for all target periods whose entry is in omitted year; retain past market information for subsequent signals.',
  cost='standard only; actual engine with initial 10000; exploratory supplement, not original precommitment'),indent=2),encoding='utf-8')
 codes=json.loads((FROZEN/'codes.json').read_text());months=pd.read_parquet(FROZEN/'months.parquet')
 specs=json.loads((MODULES/'specifications.json').read_text());idx=[next(i for i,s in enumerate(specs) if s['name']==r) for r in RULES]
 plan=np.load(MODULES/'plans.npz');ids=[];weights=[];names=[]
 for year in range(2020,2027):
  for k,rule in enumerate(RULES):
   i=plan['ids'][idx[k]].copy();w=plan['weights'][idx[k]].copy();mask=months.entry.dt.year.eq(year).to_numpy()
   i[mask]=-1;w[mask]=0;ids.append(i);weights.append(w);names.append(dict(rule=rule,omitted_year=year))
 dates,close,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 params=arrays_for([{'name':'original'}]*len(names),months,dates)
 result=simulate(np.array(ids),np.array(weights),*params,close,opening,closing,split,rounding,dv,pay)
 metrics=pd.concat([pd.DataFrame(names),risk_metrics(*result,dates,params[1],rf,market)],axis=1)
 metrics.to_csv(OUT/'leave_year_metrics.csv',index=False,encoding='utf-8-sig')
 print(metrics.pivot(index='omitted_year',columns='rule',values='net_return').round(5).to_string(),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='register':register()
 elif sys.argv[1]=='accounts':accounts()
 elif sys.argv[1]=='mechanisms':mechanisms()
 elif sys.argv[1]=='leave_years':leave_years()
