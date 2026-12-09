"""Forecast revisions, separately from price momentum. Research only, no live edits."""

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
import json,sys,time
import numpy as np
import pandas as pd
from download_etf_full_history import Client

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_expectations_results'
RAW=OUT/'raw'
FIELDS='ts_code,name,report_date,report_title,report_type,org_name,author_name,quarter,np,eps,pe,create_time'

def register():
 OUT.mkdir(exist_ok=True);RAW.mkdir(exist_ok=True)
 p=OUT/'protocol.json'
 if not p.exists():
  p.write_text(json.dumps(dict(registered_at=datetime.now().astimezone().isoformat(),
   universe='Same six ETF benchmarks and lagged historical constituents as three_drivers_v2; no ex-post winner additions',
   sample='2020-01 to2026-10 holding months, historical exploratory study, not genuine OOS',
   forecast='Net profit np, fiscal year signal.year+1 Q4; same stock, broker and fiscal target at both snapshots. Broker identities exactly as supplied, no hindsight alias merging.',
   availability='Report dates strictly before signal; alternative 5 calendar day delay. No historical first-publication archive; create_time retained for audit, not presumed a historical publication timestamp.',
   snapshots='Signal vs 20 trading sessions earlier; last report within180 days per broker at both snapshots; require2 paired brokers; duplicate stock/broker/target/report-date forecasts median np',
   revision='Broker symmetric change 2*(new-old)/(abs(new)+abs(old)); zero/zero=0; median across matched brokers; no report update ->0, missing coverage is missing not zero',
   industry='Historical benchmark weights lag31 calendar days, max180 day age. Weighted mean stock revisions; coverage>=60%, 40% sensitivity; no weight for uncovered stocks in mean',
   tests='Same-month up vs non-up revision spread; up-revision below same-month median past20 return vs others; continuous regressions with past20 return and ETF/month fixed effects, clustered by month. Full and low/high breadth, yearly and leave-one-sector. 5000 circular6month bootstrap.',
   prices='Prior20/next1/next3 from existing fixed-six-ETF panel; next returns are adjusted price returns, not an executable net strategy. No account alpha/Sharpe claimed for sparse monthly diagnostic groups.',
   valuation='Deferred until revision coverage validated. Broker-reported pe is not a consistent point-in-time ETF valuation; will not silently substitute it.',
   no_changes='Live strategy, dashboard and frozen tracking unchanged'),ensure_ascii=False,indent=2),encoding='utf-8')

def download(pilot=False):
 register();client=Client();errors=[]
 weights=pd.read_parquet(ROOT/'research/results/research_etf_three_drivers_v2_results/index_weights.parquet')
 allcodes=sorted(weights.con_code.unique());codes=allcodes
 if pilot:
  # Historical average weight including zero when absent, selected without using returns.
  avg=weights.groupby(['index_code','con_code']).weight.sum()/weights.groupby('index_code').trade_date.nunique()
  codes=list(dict.fromkeys(avg.groupby(level=0).idxmax().map(lambda k:k[1])))
  (OUT/'pilot_selection.json').write_text(json.dumps(dict(codes=codes,selection='Largest total historical index weight divided by total snapshot count per benchmark. Full-history coverage choice, not a point-in-time investible stock-selection rule. Subsequent stock-month observations still require historical membership.',limitation='Ex-post coverage sample; cannot establish generality for the ETF or market.'),ensure_ascii=False,indent=2),encoding='utf-8')
 last_call=OUT/'last_request_time.json'
 def fetch(code,start,end):
  path=RAW/f'{code}_{start}_{end}.parquet'
  if path.exists():return pd.read_parquet(path)
  # Client handles authentication without exposing credentials. Explicit fields retain update audit.
  import requests
  session=requests.Session();session.trust_env=False
  for attempt in range(3):
   try:
    # This account actually returned a one-request-per-minute limit. Persist across resumes.
    if last_call.exists():
     delay=62-(time.time()-json.loads(last_call.read_text())['time'])
     if delay>0:time.sleep(delay)
    last_call.write_text(json.dumps(dict(time=time.time())))
    response=session.post('https://api.tushare.pro',json=dict(api_name='report_rc',token=client.token,
     params=dict(ts_code=code,start_date=start,end_date=end),fields=FIELDS),timeout=35)
    response.raise_for_status();payload=response.json()
    if payload.get('code')!=0:raise RuntimeError(str(payload.get('msg','API error')).replace(client.token,'[REDACTED]'))
    z=pd.DataFrame(payload['data']['items'],columns=payload['data']['fields']);break
   except Exception as exc:
    msg=str(exc).replace(client.token,'[REDACTED]')[:200]
    if any(t in msg for t in ['权限','积分','每天','每日','每小时','次/小时','次/天']) or attempt==2:raise RuntimeError(msg) from None
    time.sleep(2*(attempt+1))
  time.sleep(.36)
  if len(z)>=3000:
   a=pd.Timestamp(start);b=pd.Timestamp(end)
   if a==b:raise RuntimeError('Single stock/day reaches cap; cannot certify completeness')
   mid=a+(b-a)//2
   z=pd.concat([fetch(code,start,mid.strftime('%Y%m%d')),fetch(code,(mid+pd.Timedelta(days=1)).strftime('%Y%m%d'),end)],ignore_index=True)
  if len(z):
   assert z.ts_code.eq(code).all()
   assert pd.to_datetime(z.report_date).between(pd.Timestamp(start),pd.Timestamp(end)).all()
  z.to_parquet(path,index=False);return z
 complete=[]
 for i,code in enumerate(codes):
  try:z=fetch(code,'20190101','20261030');complete.append(code)
  except Exception as exc:
   errors.append(dict(code=code,error=str(exc)));print('STOP',str(exc),flush=True);break
  if i%20==0:print('FORECAST_DOWNLOAD',i+1,len(codes),'last_rows',len(z),flush=True)
 summary=dict(pilot=pilot,full_universe_stocks=len(allcodes),requested_stocks=len(codes),completed_stocks=len(complete),complete_codes=complete,errors=errors)
 (OUT/'download_status.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print('DOWNLOAD_STATUS',len(complete),len(codes),flush=True)

def forecasts():
 frames=[pd.read_parquet(p) for p in RAW.glob('*_20190101_20261030.parquet')]
 frames=[z.dropna(axis=1,how='all') for z in frames if not z.empty]
 if not frames:return pd.DataFrame()
 z=pd.concat(frames,ignore_index=True).drop_duplicates()
 z['date']=pd.to_datetime(z.report_date,errors='coerce');z['np']=pd.to_numeric(z['np'],errors='coerce')
 z=z.dropna(subset=['date','np','org_name','quarter'])
 z=z[z.quarter.astype(str).str.match(r'^\d{4}Q4$')]
 # A broker may issue multiple reports the same day; no intraday ordering is known.
 z=z.groupby(['ts_code','org_name','quarter','date'],as_index=False)['np'].median()
 return z

def revision_at(f,signal,earlier,lag=1,min_brokers=2):
 target=f'{signal.year+1}Q4';z=f[f.quarter.eq(target)]
 def snap(day):
  cut=day-pd.Timedelta(days=lag)
  g=z[z.date.le(cut)&z.date.ge(cut-pd.Timedelta(days=180))]
  return g.sort_values('date').drop_duplicates('org_name',keep='last').set_index('org_name')
 new=snap(signal);old=snap(earlier)
 p=new[['np','date']].join(old[['np','date']],lsuffix='_new',rsuffix='_old',how='inner')
 if len(p)<min_brokers:return None
 den=p.np_new.abs()+p.np_old.abs()
 values=np.divide(2*(p.np_new-p.np_old),den,out=np.zeros(len(p)),where=den.to_numpy()>0)
 return dict(revision=float(np.median(values)),brokers=len(p),changed=int(p.date_new.gt(p.date_old).sum()),latest=p.date_new.max())

def analyze():
 register()
 from research_etf_frozen_validation import context
 from research_etf_three_drivers import INDEX
 source=ROOT/'research/results/research_etf_three_drivers_v2_results'
 panel=pd.read_parquet(source/'driver_panel.parquet')
 _,_,px,_=context();dates=px.index
 weights=pd.read_parquet(source/'index_weights.parquet');weights['date']=pd.to_datetime(weights.trade_date)
 snapshots={index:{d:g for d,g in z.groupby('date')} for index,z in weights.groupby('index_code')}
 f=forecasts();bycode={code:g for code,g in f.groupby('ts_code')}
 audit=[];rows=[]
 for lag in [1,5]:
  memo={}
  for r in panel.itertuples():
   available=[d for d in snapshots[r.index] if d<=r.signal-pd.Timedelta(days=31)]
   if not available:continue
   snapshot=max(available)
   if (r.signal-snapshot).days>180:continue
   w=snapshots[r.index][snapshot].drop_duplicates('con_code').copy();w['weight']=w.weight/w.weight.sum()
   earlier=dates[dates.get_loc(r.signal)-20];vals=[];ww=[];changed_weight=0;total_brokers=0
   for item in w.itertuples():
    key=(item.con_code,r.signal)
    if key not in memo:memo[key]=revision_at(bycode[item.con_code],r.signal,earlier,lag) if item.con_code in bycode else None
    v=memo[key]
    if v is None:continue
    vals.append(v['revision']);ww.append(item.weight);changed_weight+=item.weight*(v['changed']>0);total_brokers+=v['brokers']
    audit.append(dict(lag=lag,signal=r.signal,earlier=earlier,stock=item.con_code,etf=r.etf,snapshot=snapshot,**v))
   row=r._asdict();row.pop('Index',None)
   row.update(lag=lag,coverage=sum(ww),forecast_revision=np.average(vals,weights=ww) if ww else np.nan,
    forecast_positive_weight=np.dot(np.array(vals)>1e-12,ww)/sum(ww) if ww else np.nan,
    paired_stocks=len(vals),paired_brokers=total_brokers,changed_weight=changed_weight)
   rows.append(row)
 m=pd.DataFrame(rows);m.to_parquet(OUT/'forecast_panel.parquet',index=False)
 a=pd.DataFrame(audit);a.to_parquet(OUT/'asof_audit.parquet',index=False)
 if len(a):
  assert (a.latest<=a.signal-pd.to_timedelta(a.lag,unit='D')).all()
  assert ((a.signal-a.snapshot).dt.days>=31).all()
 calendar=pd.DatetimeIndex(sorted(panel.entry.unique()));n=len(calendar);rng=np.random.default_rng(2026111321)
 indices=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(v):
  values=v.reindex(calendar).to_numpy();good=np.isfinite(values)
  den=good[indices].sum(axis=1);boot=np.nan_to_num(values)[indices].sum(axis=1)/np.maximum(den,1)
  return np.quantile(boot[den>0],[.025,.975]) if good.sum()>=2 else [np.nan,np.nan]
 coverage=m.groupby(['lag','etf']).agg(observations=('coverage','size'),mean_coverage=('coverage','mean'),pass60=('coverage',lambda s:int(s.ge(.6).sum())),pass40=('coverage',lambda s:int(s.ge(.4).sum())))
 coverage.to_csv(OUT/'coverage.csv')
 comparisons=[];monthly=[];regressions=[]
 for lag in [1,5]:
  for threshold in [.6,.4]:
   z=m[m.lag.eq(lag)&m.coverage.ge(threshold)&m.forecast_revision.notna()].copy()
   z['up']=z.forecast_revision.gt(1e-12)
   # Relative prior price reaction measured within the same month, before outcomes are read.
   z['unpriced']=z['up']&z.return20.le(z.groupby('entry').return20.transform('median'))
   for scope,s in [('all',z),('low',z[z.low]),('high',z[~z.low])]:
    for flag in ['up','unpriced']:
     for horizon in [1,3]:
      col=f'next{horizon}';pairs={d:g.loc[g[flag],col].mean()-g.loc[~g[flag],col].mean() for d,g in s.groupby('entry') if g[flag].any() and (~g[flag]).any()}
      v=pd.Series(pairs,dtype=float).dropna();lo,hi=ci(v)
      comparisons.append(dict(lag=lag,coverage=threshold,scope=scope,flag=flag,horizon=horizon,observations=len(s),selected=int(s[flag].sum()),months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
      for d,value in v.items():monthly.append(dict(lag=lag,coverage=threshold,scope=scope,flag=flag,horizon=horizon,entry=d,spread=value))
    if len(s)>=30 and s.entry.nunique()>=12 and s.etf.nunique()>1:
     import statsmodels.formula.api as smf
     ss=s.dropna(subset=['next1','return20','forecast_revision']).copy();ss['month']=ss.entry.dt.strftime('%Y-%m')
     for control in [False,True]:
      fit=smf.ols('next1 ~ forecast_revision'+(' + return20 + C(etf) + C(month)' if control else ''),data=ss).fit(cov_type='cluster',cov_kwds={'groups':ss.month})
      lo,hi=fit.conf_int().loc['forecast_revision'];regressions.append(dict(lag=lag,coverage=threshold,scope=scope,controls=control,observations=len(ss),months=ss.month.nunique(),coefficient=fit.params['forecast_revision'],t=fit.tvalues['forecast_revision'],ci_low=lo,ci_high=hi))
 pd.DataFrame(comparisons).to_csv(OUT/'paired_results.csv',index=False)
 pd.DataFrame(monthly).to_csv(OUT/'paired_months.csv',index=False)
 pd.DataFrame(regressions).to_csv(OUT/'regressions.csv',index=False)
 # Year and leave-one-sector consistency for primary low-breadth, 60% coverage test.
 primary=m[m.lag.eq(1)&m.coverage.ge(.6)&m.low].copy();primary['up']=primary.forecast_revision.gt(1e-12)
 subgroups=[]
 for label,s in [(str(year),g) for year,g in primary.groupby(primary.entry.dt.year)]+[(f'omit_{etf}',primary[primary.etf.ne(etf)]) for etf in INDEX]:
  v=pd.Series({d:g[g.up].next1.mean()-g[~g.up].next1.mean() for d,g in s.groupby('entry') if g.up.any() and (~g.up).any()},dtype=float)
  lo,hi=ci(v);subgroups.append(dict(group=label,months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(subgroups).to_csv(OUT/'subgroups.csv',index=False)
 checks=dict(download=json.loads((OUT/'download_status.json').read_text(encoding='utf-8')),raw_valid_forecasts=len(f),raw_stocks=len(bycode),panel_rows=len(m),audit_rows=len(a),known_dates=bool(len(a) and (a.latest<a.signal).all()),live_modified=False)
 (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
 print(coverage.to_string(),flush=True)
 print(pd.DataFrame(comparisons).query('lag==1 and coverage==.6').round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 {'download':download,'pilot':lambda:download(True),'analyze':analyze}[sys.argv[1]]()
