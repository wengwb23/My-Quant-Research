"""Evidence flags: earnings improvement, price expansion, drawdown repair."""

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
import sys,json
import numpy as np
import pandas as pd
from research_etf_three_drivers import ROOT,OUT,CACHE,INDEX
from research_etf_frozen_validation import context,select

def median_evidence(code,signal,financials):
 z=financials.get(code)
 if z is None or z.empty:return (np.nan,np.nan,pd.NaT)
 z=z[(z.ann_date<signal)&(z.end_date<=z.ann_date)&(z.end_date<=signal)].sort_values(['end_date','ann_date']).drop_duplicates('end_date',keep='last')
 z=z.dropna(subset=['netprofit_yoy'])
 if z.empty:return (np.nan,np.nan,pd.NaT)
 current=z.iloc[-1];previous=(current.end_date.to_period('Q')-1).end_time.normalize()
 old=z[z.end_date.eq(previous)]
 return (current.netprofit_yoy,current.netprofit_yoy-old.iloc[-1].netprofit_yoy if len(old) else np.nan,current.ann_date)

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 weights=pd.read_parquet(OUT/'index_weights.parquet');weights['date']=pd.to_datetime(weights.trade_date)
 financials={};stockprices={};bad=[]
 for code in weights.con_code.unique():
  fp=CACHE/f'{code}_financial.parquet';dp=CACHE/f'{code}_daily.parquet';ap=CACHE/f'{code}_adj.parquet'
  if fp.exists():
   f=pd.read_parquet(fp)
   for c in ['ann_date','end_date']:f[c]=pd.to_datetime(f[c],errors='coerce')
   f['netprofit_yoy']=pd.to_numeric(f.netprofit_yoy,errors='coerce')
   financials[code]=f
  if dp.exists() and ap.exists():
   d=pd.read_parquet(dp);a=pd.read_parquet(ap)
   if d.empty or a.empty:continue
   d=d.merge(a,on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date)
   stockprices[code]=d.set_index('date').sort_index().eval('close*adj_factor')
  else:bad.append(code)
 base,groups,px,codes=context();rows=[];audit=[]
 for j,r in enumerate(base.itertuples()):
  if not 2022<=r.entry.year<=2024:continue
  g=groups[j];_,_,_,aa,_,_=select(g,px,r.signal,fixed_breadth=r.breadth);t=px.index.get_loc(r.signal)
  for etf,index in INDEX.items():
   if etf not in px.columns or not np.isfinite(px.at[r.signal,etf]):continue
   raw20=px.at[r.signal,etf]/px.iloc[t-20][etf]-1
   prior40=px.iloc[t-20][etf]/px.iloc[t-60][etf]-1
   a=aa[g.index.get_loc(etf)] if etf in g.index else np.nan
   available=weights[weights.index_code.eq(index)&weights.date.le(r.signal-pd.Timedelta(days=31))]
   if available.empty:continue
   snap=available.date.max()
   if (r.signal-snap).days>180:continue
   w=available[available.date.eq(snap)].drop_duplicates('con_code').copy();total=w.weight.sum()
   w['weight']=w.weight/total
   fvalues=[];deltas=[];fw=[];widths=[];pw=[]
   for item in w.itertuples():
    growth,change,ann=median_evidence(item.con_code,r.signal,financials)
    if np.isfinite(growth) and np.isfinite(change):
     fvalues.append(growth);deltas.append(change);fw.append(item.weight)
     audit.append(dict(signal=r.signal,etf=etf,stock=item.con_code,ann_date=ann,snapshot=snap,weight=item.weight))
    s=stockprices.get(item.con_code)
    if s is not None and r.signal in s.index and px.index[t-20] in s.index:
     value=s.at[r.signal]/s.at[px.index[t-20]]-1
     if np.isfinite(value):widths.append(value>0);pw.append(item.weight)
   fc=sum(fw);pc=sum(pw)
   growth=float(np.median(fvalues)) if fvalues else np.nan;change=float(np.median(deltas)) if deltas else np.nan
   width=float(np.dot(widths,pw)/pc) if pc>0 else np.nan
   rows.append(dict(entry=r.entry,signal=r.signal,exit=r.exit,etf=etf,index=index,snapshot=snap,
    breadth=r.breadth,low=r.breadth<.7,return20=raw20,prior40=prior40,A=a,
    financial_coverage=fc,price_coverage=pc,profit_yoy_median=growth,profit_change_median=change,internal_breadth=width,
    next1=px.at[r.exit,etf]/px.at[r.entry,etf]-1))
 m=pd.DataFrame(rows)
 for coverage in [.4,.6,.8]:
  tag=str(int(coverage*100));valid=m.financial_coverage.ge(coverage)
  confirm=valid&m.profit_yoy_median.gt(0)&m.profit_change_median.gt(0)
  m['earnings_'+tag]=confirm
  m['price_expansion_'+tag]=valid&~confirm&m.price_coverage.ge(coverage)&m.internal_breadth.ge(.5)&m.return20.gt(0)&m.A.gt(0)
 m['repair']=m.return20.gt(0)&m.prior40.lt(0)
 m['common_candidate']=m.return20.gt(0)&m.A.gt(0)
 m.to_parquet(OUT/'driver_panel.parquet',index=False)
 a=pd.DataFrame(audit);a.to_parquet(OUT/'asof_audit.parquet',index=False)
 assert (a.ann_date<a.signal).all() and ((a.signal-a.snapshot).dt.days>=31).all()
 calendar=pd.DatetimeIndex(sorted(m.entry.unique()));n=len(calendar);rng=np.random.default_rng(2026111231)
 idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 result=[]
 for coverage in [40,60,80]:
  for kind in ['earnings','price_expansion','repair']:
   flag=m['repair'] if kind=='repair' else m[f'{kind}_{coverage}']
   for scope,scope_mask in [('all',np.ones(len(m),bool)),('low',m.low.to_numpy())]:
    mask=flag&scope_mask;selected=m[mask]
    if selected.empty:continue
    means=selected.groupby('entry').next1.mean().reindex(calendar)
    v=means.to_numpy();valid=np.isfinite(v);den=valid[idx].sum(axis=1)
    boot=(np.nan_to_num(v)[idx]*valid[idx]).sum(axis=1)/np.maximum(den,1);boot=boot[den>0]
    lo,hi=np.quantile(boot,[.025,.975])
    result.append(dict(coverage=coverage,kind=kind,scope=scope,observations=len(selected),months=selected.entry.nunique(),
     mean=means.mean(),ci_low=lo,ci_high=hi,positive_rate=selected.next1.gt(0).mean(),
     year2022=selected[selected.entry.dt.year.eq(2022)].groupby('entry').next1.mean().mean(),
     year2023=selected[selected.entry.dt.year.eq(2023)].groupby('entry').next1.mean().mean(),
     year2024=selected[selected.entry.dt.year.eq(2024)].groupby('entry').next1.mean().mean()))
 pd.DataFrame(result).to_csv(OUT/'driver_summary.csv',index=False)
 paired=[]
 for feature in ['earnings_60','internal_breadth','repair']:
  eligible=m[m.common_candidate&m.financial_coverage.ge(.6)].copy()
  if feature=='internal_breadth':eligible=eligible[eligible.price_coverage.ge(.6)]
  eligible['flag']=(eligible.internal_breadth.ge(.5) if feature=='internal_breadth' else eligible[feature])
  for scope in ['all','low']:
   subset=eligible if scope=='all' else eligible[eligible.low]
   differences=[]
   for entry,g in subset.groupby('entry'):
    yes=g[g.flag].next1;no=g[~g.flag].next1
    if not len(yes) or not len(no):continue
    differences.append((entry,yes.mean()-no.mean()))
   v=pd.Series(dict(differences),dtype=float).reindex(calendar).to_numpy();valid=np.isfinite(v)
   if valid.sum()<2:continue
   den=valid[idx].sum(axis=1);boot=(np.nan_to_num(v)[idx]*valid[idx]).sum(axis=1)/np.maximum(den,1);boot=boot[den>0]
   lo,hi=np.quantile(boot,[.025,.975])
   paired.append(dict(feature=feature,scope=scope,months=int(valid.sum()),mean=float(np.nanmean(v)),ci_low=lo,ci_high=hi))
 pd.DataFrame(paired).to_csv(OUT/'paired_common_candidates.csv',index=False)
 counts=m.groupby('etf').agg(observations=('entry','size'),financial_coverage=('financial_coverage','mean'),price_coverage=('price_coverage','mean'))
 counts.to_csv(OUT/'coverage.csv')
 (OUT/'audit.json').write_text(json.dumps(dict(stocks=len(weights.con_code.unique()),downloaded_financials=len(financials),downloaded_stock_prices=len(stockprices),missing_price_files=bad,
  signal_rows=len(m),asof_announcements_verified=True,weight_lag_verified=True),indent=2),encoding='utf-8')
 print('COVERAGE',counts.to_string(),flush=True)
 print(pd.DataFrame(result).query("coverage==60").round(5).to_string(index=False),flush=True)

if __name__=='__main__':main()
