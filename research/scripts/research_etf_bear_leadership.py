"""Describe bear-market leaders; test observable continuation features without changing trading."""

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
import sys,json,hashlib
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context,select,DATA,OUT as PRIOR

OUT=PROJECT_ROOT/'research/results/research_etf_bear_leadership_results'
FEATURES=['return60','excess60','efficiency20','up_down_amount','near_high60','activity']

def register():
 OUT.mkdir(exist_ok=True)
 p=OUT/'protocol.json';note=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,
  description='Calendar 2022/2023 fixed sector representatives selected by pre-year trailing20 amount, among existing historical study code set; report missing sectors and survivor limitation.',
  candidates='Original low breadth months B<.7; current20 raw return>0 and current A>0, same failed narrow-leader candidate set.',
  features=FEATURES,tests='Per-month cross-sectional median split high minus low next actual holding-period gross return, at least4 finite candidates. 60-day positive trend and positive 60-day market-relative return groups separately. No fitted predictive model.',
  labels='Next1 and next2 holding periods raw adjusted ETF returns, positive-rate and mean; no claim these labels identify permanent trends.',
  bootstrap=dict(draws=5000,block=6,seed=2026111221),
  limitations='Exploratory repeated historical analysis; volume of ETF trades is not fund net flow or underlying stock breadth; no new executable portfolio or parameter promotion.',
  inputs={f:hashlib.sha256((PRIOR/f).read_bytes()).hexdigest() for f in ['months.parquet','input_fingerprints.json']})
 if not p.exists():p.write_text(json.dumps(note,ensure_ascii=False,indent=2),encoding='utf-8')
 print('REGISTERED',flush=True)

def run():
 base,groups,px,codes=context();codescat=pd.concat(groups).reset_index().drop_duplicates('code').set_index('code').category
 raw=pd.read_parquet(DATA/'daily.parquet',columns=['date','ts_code','amount'])
 amount=raw[raw.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='amount').sort_index()
 annual=[];paths=[]
 for year in [2022,2023]:
  prior=px.index[px.index.year<year][-1];end=px.index[px.index.year==year][-1]
  liquidity=amount.loc[:prior].tail(20).mean();valid=amount.loc[:prior].tail(20).count().eq(20)
  eligible=pd.DataFrame({'category':codescat,'amount':liquidity,'valid':valid}).dropna(subset=['category','amount'])
  eligible=eligible[eligible.valid & (px.loc[prior].reindex(eligible.index)>0)].sort_values(['amount'],ascending=False).drop_duplicates('category')
  for c,r in eligible.iterrows():
   prices=px.loc[prior:end,c].dropna();dates=px.index[(px.index>=prior)&(px.index<=end)]
   if len(prices)!=len(dates):continue
   month=prices.groupby(prices.index.to_period('M')).last();mr=month.pct_change().dropna();best=streak=0
   for x in mr:streak=streak+1 if x>0 else 0;best=max(best,streak)
   annual.append(dict(year=year,category=r.category,code=c,return_=prices.iloc[-1]/prices.iloc[0]-1,
    positive_months=int((mr>0).sum()),longest_positive_months=best,max_drawdown=float((prices/prices.cummax()-1).min())))
   paths.extend(dict(year=year,date=d,category=r.category,code=c,nav=v/prices.iloc[0]) for d,v in prices.items())
 pd.DataFrame(annual).to_csv(OUT/'sector_calendar_returns.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(paths).to_parquet(OUT/'sector_paths.parquet',index=False)
 rows=[]
 for j,r in enumerate(base.itertuples()):
  if r.breadth>=.7:continue
  g=groups[j];_,_,_,a,_,_=select(g,px,r.signal,fixed_breadth=r.breadth);t=px.index.get_loc(r.signal)
  ret20=px.iloc[t]/px.iloc[t-20]-1;ret60=px.iloc[t]/px.iloc[t-60]-1
  for k,c in enumerate(g.index):
   if not(ret20[c]>0 and a[k]>0):continue
   prices=px[c].iloc[t-20:t+1];logret=np.log(prices/prices.shift()).dropna();daily=prices.pct_change().dropna()
   am=amount[c].reindex(daily.index);up=am[daily>0];down=am[daily<0]
   volume=np.log(up.mean()/down.mean()) if len(up)>=3 and len(down)>=3 and down.mean()>0 and up.mean()>0 else np.nan
   rows.append(dict(entry=r.entry,signal=r.signal,exit=r.exit,code=c,category=g.at[c,'category'],breadth=r.breadth,
    return60=ret60[c],excess60=ret60[c]-ret60['510300.SH'],
    efficiency20=float(logret.sum()/logret.abs().sum()) if logret.abs().sum()>0 else np.nan,
    up_down_amount=volume,near_high60=float(px.iloc[t][c]/px[c].iloc[t-59:t+1].max()-1),activity=g.at[c,'anomaly'],
    next1=px.at[r.exit,c]/px.at[r.entry,c]-1,
    next2=px.at[base.iloc[j+1].exit,c]/px.at[r.entry,c]-1 if j+1<len(base) else np.nan))
 panel=pd.DataFrame(rows);panel.to_parquet(OUT/'candidate_features.parquet',index=False)
 effects=[]
 for entry,g in panel.groupby('entry'):
  for f in FEATURES:
   z=g.dropna(subset=[f,'next1'])
   if len(z)<4:continue
   top=z[z[f]>z[f].median()];bottom=z[z[f]<=z[f].median()]
   if top.empty or bottom.empty:continue
   effects.append(dict(entry=entry,feature=f,n=len(z),difference=top.next1.mean()-bottom.next1.mean(),top=top.next1.mean(),bottom=bottom.next1.mean()))
 e=pd.DataFrame(effects);e.to_csv(OUT/'monthly_feature_effects.csv',index=False)
 rng=np.random.default_rng(2026111221);calendar=pd.DatetimeIndex(base.entry);n=len(calendar)
 idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 result=[]
 for f,g in e.groupby('feature'):
  v=g.set_index('entry').difference.reindex(calendar).to_numpy();valid=np.isfinite(v);take=valid[idx];den=take.sum(axis=1)
  boot=(np.nan_to_num(v)[idx]*take).sum(axis=1)/np.maximum(den,1);boot=boot[den>0];lo,hi=np.quantile(boot,[.025,.975])
  result.append(dict(feature=f,months=len(g),mean_difference=g.difference.mean(),ci_low=lo,ci_high=hi,
   early=g[g.entry.dt.year<=2022].difference.mean(),late=g[g.entry.dt.year>=2023].difference.mean()))
 pd.DataFrame(result).to_csv(OUT/'feature_summary.csv',index=False)
 summary=[]
 for scope,g in [('all',panel),('2022',panel[panel.entry.dt.year.eq(2022)]),('2023',panel[panel.entry.dt.year.eq(2023)])]:
  for f in ['return60','excess60']:
   for positive in [True,False]:
    z=g[g[f].gt(0).eq(positive)]
    monthly=z.groupby('entry')[['next1','next2']].mean()
    summary.append(dict(scope=scope,feature=f,positive=positive,observations=len(z),months=z.entry.nunique(),
     next1_mean=monthly.next1.mean(),next2_mean=monthly.next2.mean(),individual_next1_positive=z.next1.gt(0).mean()))
 pd.DataFrame(summary).to_csv(OUT/'trend_groups.csv',index=False)
 print(pd.DataFrame(annual).sort_values(['year','return_'],ascending=[True,False]).groupby('year').head(8).to_string(index=False))
 print('FEATURES',pd.DataFrame(result).round(5).to_string(index=False));print('TREND',pd.DataFrame(summary).round(5).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='register':register()
 else:run()
