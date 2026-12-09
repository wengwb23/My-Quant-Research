"""Controlled research only: turnover, weak-state losses, beta budget, alpha audit."""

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
import json, hashlib, sys
from datetime import datetime
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_frozen_validation import context, market_arrays, arrays_for
from research_etf_module_mechanisms import OUT as MODULES
from etf_validation_engine import risk_metrics

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_four_objectives_results'
RULES=['original','band_1pct','band_halfpct','half_low','beta_1','beta_08','beta_12','combined']

def setup():
 OUT.mkdir(exist_ok=True)
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,
  rules=RULES,universe='Original 70-code union, historical industry representatives; no universe expansion.',
  band='Only rebalance differences of a continuing ETF are suppressed when notional < minimum commission / cost budget. Budgets 1% and 0.5%. New entries, complete exits and terminal liquidation always execute. This avoids expensive small orders, not a claim that suppressed orders were predictably unprofitable.',
  weak='At original low-breadth states B<0.7 scale equity to 50%; leave idle cash unremunerated.',
  beta='Daily simple adjusted-return, single-market OLS with intercept, same 60/252 window-average convention. Ex ante portfolio beta is weighted individual beta. Scale equity by min(1, cap / max(beta,cap)), caps .8/1/1.2. Estimated beta cap does not bound future beta or tail loss.',
  combined='1% cost budget plus half low-state exposure plus beta cap 1. Disable bands whenever exposure scaling is active, so risk reduction cannot be suppressed.',
  validation='Independent 10000 annual resets and full 2020-2026, month-aligned recent 5/3/1 years; standard and joint adverse execution. No optimal parameter selected. Original plan and accounting parity required.',
  caveats='These are retrospective diagnostics, not fresh out of sample. Historical universe remains incomplete. Annual alpha is 252*daily intercept, not realized excess return.',
  stress='Fee .001 min 10, one additional trading-day delay, open execution, 15bp adverse slippage each side.',
  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [MODULES/'plans.npz',source_path('etf_validation_engine.py'),source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py')]})
 p=OUT/'protocol.json'
 if not p.exists():p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 # Separate, auditable research kernel; original engine and live files remain untouched.
 source=(source_path('etf_validation_engine.py')).read_text(encoding='utf-8')
 source=source.replace('def simulate(', 'def simulate_study(',1).replace('dividend,pay_index):','dividend,pay_index,bands):',1)
 needle='    before=orders\n'
 insertion='''    if is_entry and not terminal and bands[s,month]>0:
     for c in range(codes):
      if positions[c]>0 and targets[c]>0:
       price=opening[t,c] if fill_modes[s] else closing[t,c]
       if abs(targets[c]-positions[c])*price < bands[s,month]:targets[c]=positions[c]
'''
 assert source.count(needle)==1
 (OUT/'study_engine.py').write_text(source.replace(needle,insertion+needle),encoding='utf-8')
 sys.path.insert(0,str(OUT))
 from study_engine import simulate_study
 return simulate_study

def run():
 simulate=setup()
 base,groups,px,codes=context()
 specs=json.loads((MODULES/'specifications.json').read_text())
 original=next(i for i,s in enumerate(specs) if s['name']=='A_dual_tilt')
 plans=np.load(MODULES/'plans.npz');ids0=plans['ids'][original];w0=plans['weights'][original]
 ids=np.repeat(ids0[None,:,:],len(RULES),axis=0);weights=np.repeat(w0[None,:,:],len(RULES),axis=0)
 returns=px.pct_change(fill_method=None);monthly=[];scales=np.ones((len(RULES),len(base)))
 for j,row in enumerate(base.itertuples()):
  beta={}
  for k in ids0[j]:
   if k<0:continue
   c=codes[k];b=[]
   for window in [60,252]:
    d=returns.loc[:row.signal,['510300.SH',c]].tail(window).dropna()
    x=d.iloc[:,0].to_numpy();y=d.iloc[:,1].to_numpy()
    assert len(x)>=min(50,window-12)
    b.append(np.mean((x-x.mean())*(y-y.mean()))/np.var(x))
   beta[k]=np.mean(b)
  pb=sum(w*beta[k] for k,w in zip(ids0[j],w0[j]) if k>=0)
  for s,rule in enumerate(RULES):
   weak=.5 if rule in ['half_low','combined'] and row.breadth<.7 else 1.
   cap={'beta_1':1.,'beta_08':.8,'beta_12':1.2,'combined':1.}.get(rule)
   q=weak if cap is None else min(weak,cap/max(pb,cap))
   scales[s,j]=q;weights[s,j]*=q
   monthly.append(dict(signal=row.signal,entry=row.entry,rule=rule,breadth=row.breadth,unscaled_beta=pb,equity_weight=q,estimated_beta=pb*q))
 pd.DataFrame(monthly).to_csv(OUT/'ex_ante_exposure.csv',index=False,encoding='utf-8-sig')
 dates,mark,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 rows=[];navs={};checks={}
 tests=[('full',0,None)]
 for j,row in enumerate(base.itertuples()):
  if row.entry.month==1:tests.append((str(row.entry.year),j,j+12 if j+12<len(base) else None))
 for years in [5,3,1]:
  cutoff=pd.Timestamp('2026-11-02')-pd.DateOffset(years=years)
  j=int(np.flatnonzero(base.entry.ge(cutoff).to_numpy())[0]);tests.append((f'recent_{years}y_month_aligned',j,None))
 for j in range(len(base)-12):tests.append((f'rolling_{base.entry.iloc[j]:%Y-%m}',j,j+12))
 for cost in ['standard','combined']:
  entries,ends,modes,commission,minimum=arrays_for([{'name':'combined' if cost=='combined' else 'original'}]*len(RULES),base,dates)
  bands=np.zeros((len(RULES),len(base)))
  for rule,budget in [('band_1pct',.01),('band_halfpct',.005),('combined',.01)]:
   s=RULES.index(rule);bands[s]=np.where(scales[s]>=1-1e-12,minimum[s]/budget,0.)
  for label,j,stop in tests:
   en=entries[:,j:].copy();end=ends.copy()
   if stop is not None:end[:]=entries[:,stop]
   offset=int(en[0,0]);en-=offset;end-=offset
   subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
   result=simulate(np.ascontiguousarray(ids[:,j:]),np.ascontiguousarray(weights[:,j:]),en,end,modes,commission,minimum,
    mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],dv[offset:],subpay,np.ascontiguousarray(bands[:,j:]))
   metrics=risk_metrics(*result,dates[offset:],end,rf[offset:],market[offset:])
   for s,rule in enumerate(RULES):
    row=metrics.iloc[s].to_dict();v=result[0][s,:end[s]+1];r=v[1:]/v[:-1]-1
    row.update(rule=rule,cost=cost,test=label,worst_day=float(r.min()),expected_shortfall_95=float(np.mean(r[r<=np.quantile(r,.05)])))
    rows.append(row)
    navs[f'{cost}__{label}__{rule}']=pd.Series(v,index=dates[offset:offset+end[s]+1])
   if label=='full' and cost=='standard':
    old=pd.read_parquet(MODULES/'daily_nav.parquet').A_dual_tilt.loc[:'2026-11-02']
    assert np.allclose(result[0][0,:end[0]+1],old,atol=1e-7)
    checks['baseline_nav_parity_max_error']=float(np.max(np.abs(result[0][0,:end[0]+1]-old)))
   if not label.startswith('rolling_'):print('FINISHED',cost,label,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
 checks['live_and_original_files_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['inputs'].items())
 assert checks['live_and_original_files_unchanged']
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 rolling_audit(metrics);alpha_audit();plot(metrics)
 print(metrics.query("cost=='standard' and test=='full'")[['rule','net_return','sharpe','beta','fees','turnover']].round(5).to_string(index=False))

def alpha_audit():
 f=pd.read_parquet(ROOT/'research/results/research_etf_return_sources_results/account_and_factor_panel.parquet').loc['2026']
 rows=[];parts=[]
 for model,cols in [('market',['market']),('old_two',['market','spread']),('style_proxy',['market','spread','Size','Momentum','Liquidity','EarningsYield','Volatility'])]:
  # Common complete dates for comparison, never fill missing style returns.
  d=f.dropna(subset=['strategy','rf','market','spread','Size','Momentum','Liquidity','EarningsYield','Volatility'])
  fit=sm.OLS(d.strategy-d.rf,sm.add_constant(d[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':5})
  components={'rf':d.rf,'intercept':pd.Series(fit.params['const'],index=d.index),'residual':fit.resid}
  components.update({c:fit.params[c]*d[c] for c in cols})
  assert np.allclose(sum(components.values()),d.strategy)
  for term,series in components.items():parts.append(dict(model=model,term=term,cny=float((series*d.prior).sum()),return_on_period_initial=float((series*d.prior).sum()/d.prior.iloc[0]),start=str(d.index[0].date()),end=str(d.index[-1].date())))
  for term in fit.params.index:
   low,high=fit.conf_int().loc[term]
   rows.append(dict(model=model,term=term,estimate=fit.params[term]*(252 if term=='const' else 1),ci_low=low*(252 if term=='const' else 1),ci_high=high*(252 if term=='const' else 1),t=fit.tvalues[term],n=len(d),start=str(d.index[0].date()),end=str(d.index[-1].date()),r2=fit.rsquared))
 pd.DataFrame(rows).to_csv(OUT/'alpha_2026_models.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(parts).to_csv(OUT/'alpha_2026_model_pnl.csv',index=False,encoding='utf-8-sig')
 pnl=pd.read_parquet(ROOT/'research/results/research_etf_return_sources_results/actual_etf_pnl.parquet')
 pnl=pnl[pnl.date.between('2026-01-01','2026-11-02')]
 pnl.groupby(['category','branch']).pnl.sum().sort_values(ascending=False).to_csv(OUT/'alpha_2026_industry_pnl.csv',encoding='utf-8-sig')
 f['market_raw']=f.market+f.rf
 # Exact additive daily P&L decomposition for continuous account; alpha is not a P&L category.
 first=f.iloc[0].prior;gain=(f.strategy*f.prior).sum();fee=f.fee.sum()
 audit=dict(account='Continuous account entered in 2020; NOT annual independent 10000 account.',start_value=float(first),end_value=float(f.iloc[-1].value),gain=float(gain),pnl_sum=float(pnl.pnl.sum()),fees=float(fee),net_return=float(f.iloc[-1].value/first-1),market_compounded_return=float((1+f.market_raw).prod()-1))
 assert np.isclose(gain,pnl.pnl.sum(),atol=1e-7)
 (OUT/'alpha_2026_account.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')

def rolling_audit(metrics):
 rows=[];rng=np.random.default_rng(2026111204)
 for cost in ['standard','combined']:
  d=metrics[metrics.cost.eq(cost)&metrics.test.str.startswith('rolling_')].pivot(index='test',columns='rule',values='net_return').sort_index()
  n=len(d);indices=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  for rule in RULES[1:]:
   delta=(d[rule]-d.original).to_numpy();boot=delta[indices].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975])
   rows.append(dict(cost=cost,rule=rule,n=n,wins=int((delta>0).sum()),mean_return_delta=delta.mean(),median_return_delta=np.median(delta),ci_low=lo,ci_high=hi,method='5000 circular block bootstrap, block 12 monthly account starts; overlapping windows, exploratory'))
 pd.DataFrame(rows).to_csv(OUT/'rolling_comparisons.csv',index=False,encoding='utf-8-sig')

def plot(metrics):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 labels=dict(original='原策略',band_1pct='小额调仓过滤1%',band_halfpct='小额调仓过滤0.5%',half_low='弱市半仓',beta_1='Beta限额1.0',beta_08='Beta限额0.8',beta_12='Beta限额1.2',combined='组合改动')
 fig,axes=plt.subplots(2,2,figsize=(14,9))
 nav=pd.read_parquet(OUT/'daily_nav.parquet')
 for rule in ['original','band_1pct','half_low','beta_1','combined']:
  s=nav[f'standard__full__{rule}'].dropna();axes[0,0].plot(s.index,s/10000,label=labels[rule])
 axes[0,0].set_title('连续账户净值：2020–2026');axes[0,0].legend(fontsize=8)
 a=metrics.query("cost=='standard' and test in ['2020','2021','2022','2023','2024','2025','2026']")
 a.pivot(index='test',columns='rule',values='net_return')[['original','band_1pct','half_low','beta_1','combined']].rename(columns=labels).mul(100).plot.bar(ax=axes[0,1]);axes[0,1].set_title('逐年独立1万元收益（2026为年内）');axes[0,1].set_ylabel('收益率 %');axes[0,1].set_xlabel('入场年份');axes[0,1].legend(fontsize=7)
 full=metrics.query("cost=='standard' and test=='full'").set_index('rule')
 full.fees.rename(index=labels).plot.bar(ax=axes[1,0]);axes[1,0].set_title('累计手续费（柱顶为订单数）');axes[1,0].set_ylabel('元');axes[1,0].set_xlabel('')
 for k,row in enumerate(full.itertuples()):axes[1,0].text(k,row.fees+25,str(row.orders),ha='center',fontsize=8)
 a[a.test.eq('2025')].set_index('rule')[['beta']].rename(index=labels).plot.bar(ax=axes[1,1]);axes[1,1].axhline(1,color='red',ls='--');axes[1,1].set_title('2025事后Beta：事前限额并非保证');axes[1,1].set_xlabel('')
 fig.tight_layout();fig.savefig(OUT/'four_objectives.png',dpi=160);plt.close(fig)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');run()
