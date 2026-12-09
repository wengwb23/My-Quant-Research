"""Issuer growth guidance x observed price response, with strictly later entry."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from research_etf_frozen_validation import context,DATA
from research_limitup_flow_history import read_members
from research_leadership_participation import hashes
OUT=ROOT/'research/results/research_guidance_reaction_results'
SOURCE=ROOT/'research/results/research_etf_three_drivers_v2_results'

def main():
 OUT.mkdir(exist_ok=True);before=hashes()
 protocol=dict(date='2026-11-15',hypothesis='Among annual positive-profit growth guidance, positive announcement response predicts subsequent20-session excess return; negative guidance acts as comparison for generic price continuation, not a matched causal control.',
  sample='2020 onward. Existing381 historical constituents of six indices; require membership in lag31 snapshot, age<=180days at announcement. Earliest archived annual record only; ann_date==first_ann_date and update_flag0 restriction is an archive filter, not certified immutable original.',
  news='Good: type预增/略增 and net_profit_min>0. Bad: type预减/略减/首亏/续亏. Others excluded. Growth is not surprise relative to market expectations.',
  response='Stock adjusted close return from last session strictly before announcement to first session strictly after, minus CSI300ETF same-window return. Positive means >0. No magnitude optimized.',
  entry='Next market session open after response endpoint. End20: entry+19 close. End5: entry+4. Delay sensitivity: entry=response+5, still20 sessions. Missing any adjusted daily close in holding window =>missing. Endpoint daily open/close must be positive.',
  tests='Primary same-announcement-month positive minus nonpositive response among good guidance, equal months; bad group separately. Circular6month block5000 over calendar months. Regression news*response+pre20+month/L1 fixed effects, month clustered. Annual/descriptive sensitivity; no full-strategy metrics.',
  limits='Reused historical sample, selection and archive revisions remain. Not ETF evidence or net executable PnL. Original trading unchanged.',live_before=before)
 if not (OUT/'protocol.json').exists():(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 _,_,px,_=context();dates=px.index
 prices=pd.read_parquet(SOURCE/'stock_prices.parquet').pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
 weights=pd.read_parquet(SOURCE/'index_weights.parquet');weights['date']=pd.to_datetime(weights.trade_date)
 snapshots={i:{d:set(g.con_code) for d,g in s.groupby('date')} for i,s in weights.groupby('index_code')}
 def member(code,ann):
  for snapshots_ in snapshots.values():
   past=[d for d in snapshots_ if d<=ann-pd.Timedelta(days=31)]
   if past:
    d=max(past)
    if (ann-d).days<=180 and code in snapshots_[d]:return True
  return False
 mem=read_members();frames=[pd.read_parquet(p) for p in sorted((ROOT/'data/earnings_guidance').glob('*.parquet'))];raw=pd.concat([f.dropna(axis=1,how='all') for f in frames if not f.empty],ignore_index=True)
 for c in ['ann_date','first_ann_date','end_date']:raw[c]=pd.to_datetime(raw[c],errors='coerce')
 annual=raw[raw.end_date.dt.strftime('%m%d').eq('1231')].copy();rows=[];reject=[];quotes={}
 marketraw=pd.read_parquet(DATA/'daily.parquet');marketraw=marketraw[marketraw.ts_code.eq('510300.SH')].set_index('date')
 def quote(day,code):
  if day not in quotes:
   path=ROOT/f'data/limitup_flow/daily/{day:%Y%m%d}.parquet'
   quotes[day]=pd.read_parquet(path).set_index('ts_code') if path.exists() else pd.DataFrame()
  q=quotes[day]
  return q.loc[code] if code in q.index else None
 for (code,period),g in annual.groupby(['ts_code','end_date']):
  first=g[g.ann_date.eq(g.ann_date.min())].drop_duplicates()
  reason=None
  if len(first)!=1:reason='ambiguous_first_row'
  else:
   r=first.iloc[0];ann=r.ann_date
   if pd.isna(ann) or ann<pd.Timestamp('2020-01-01'):reason='before_study'
   elif ann!=r.first_ann_date or str(r.update_flag) not in ['0','0.0']:reason='archive_filter'
   elif not member(code,ann):reason='not_known_index_member'
   elif code not in prices:reason='no_price_column'
   elif r.type in ['预增','略增'] and pd.notna(r.net_profit_min) and float(r.net_profit_min)>0:good=True
   elif r.type in ['预减','略减','首亏','续亏']:good=False
   else:reason='other_guidance'
  if reason:reject.append(dict(code=code,period=str(period),reason=reason));continue
  pre=int(dates.searchsorted(ann,side='left'))-1;response=int(dates.searchsorted(ann,side='right'))
  if pre<20 or response+20>=len(dates):reject.append(dict(code=code,period=str(period),reason='outside_window'));continue
  historical=mem[mem.ts_code.eq(code)&mem.start.lt(ann)&(mem.end.isna()|mem.end.gt(ann))]
  if historical.l1_code.nunique()!=1:reject.append(dict(code=code,period=str(period),reason='industry_unknown'));continue
  p=prices[code];market=px['510300.SH']
  if p.iloc[pre-20:response+1].isna().any():reject.append(dict(code=code,period=str(period),reason='missing_prior_response'));continue
  reaction=p.iloc[response]/p.iloc[pre]-market.iloc[response]/market.iloc[pre]
  rec=dict(code=code,period=period,announcement=ann,response_date=dates[response],good=int(good),type=r.type,l1=historical.l1_code.iloc[0],reaction=reaction,positive=int(reaction>0),
   pre20=p.iloc[pre]/p.iloc[pre-20]-market.iloc[pre]/market.iloc[pre],announcement_month=str(ann.to_period('M')),year=ann.year)
  for label,offset,h in [('post20',1,20),('post5',1,5),('delay20',5,20)]:
   start=response+offset;end=start+h-1;rec[label]=np.nan
   if end>=len(dates) or p.iloc[start:end+1].isna().any():continue
   q=quote(dates[start],code)
   if q is None or not(q.open>0 and q.close>0) or dates[start] not in marketraw.index:continue
   mq=marketraw.loc[dates[start]]
   stockgross=p.iloc[end]/p.iloc[start]*q.close/q.open
   marketgross=market.iloc[end]/market.iloc[start]*mq.close/mq.open
   rec[label]=stockgross-marketgross
   rec[label+'_entry']=dates[start];rec[label+'_exit']=dates[end]
   if label=='post20':rec['one_price_entry']=bool(q.high==q.low)
  rows.append(rec)
 z=pd.DataFrame(rows);assert len(z)>0 and not z.duplicated(['code','period']).any()
 z.to_parquet(OUT/'events.parquet',index=False);pd.DataFrame(reject).to_csv(OUT/'rejected.csv',index=False)
 calendar=pd.period_range('2020-01',pd.Timestamp(dates[-1]).to_period('M'),freq='M').astype(str);rng=np.random.default_rng(202611152);n=len(calendar)
 ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def interval(v):
  a=v.reindex(calendar).to_numpy();den=np.isfinite(a)[ix].sum(1);boot=np.nan_to_num(a)[ix].sum(1)/np.maximum(den,1)
  return np.quantile(boot[den>0],[.025,.975]) if np.isfinite(a).sum()>=6 else [np.nan,np.nan]
 summaries=[];pairs=[];cells=[]
 for scope,s in [('all',z),('2020_2022',z[z.year<=2022]),('2023_2026',z[z.year>=2023]),('exclude_one_price',z[z.one_price_entry.eq(False)])]:
  for good,g in s.groupby('good'):
   for outcome in ['post20','post5','delay20']:
    mm=g.groupby(['announcement_month','positive'])[outcome].mean().unstack().reindex(columns=[0,1]);v=(mm[1]-mm[0]).dropna();lo,hi=interval(v)
    summaries.append(dict(scope=scope,good=good,outcome=outcome,events=int(g[outcome].notna().sum()),paired_months=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
    for month,value in v.items():pairs.append(dict(scope=scope,good=good,outcome=outcome,month=month,difference=value))
   if scope=='all':
    for positive,gg in g.groupby('positive'):
     cells.append(dict(good=good,positive=positive,events=len(gg),months=gg.announcement_month.nunique(),pre20=gg.groupby('announcement_month').pre20.mean().mean(),reaction=gg.groupby('announcement_month').reaction.mean().mean(),post20=gg.groupby('announcement_month').post20.mean().mean()))
 pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'paired_months.csv',index=False);pd.DataFrame(cells).to_csv(OUT/'cells.csv',index=False)
 regression=[];v=z.dropna(subset=['post20','pre20']).copy()
 for formula in ['post20 ~ good * positive + pre20 + C(announcement_month) + C(l1)', 'post20 ~ good * reaction + pre20 + C(announcement_month) + C(l1)']:
  fit=smf.ols(formula,v).fit(cov_type='cluster',cov_kwds={'groups':v.announcement_month})
  for term in [x for x in fit.params.index if not x.startswith('C(')]:
   lo,hi=fit.conf_int().loc[term];regression.append(dict(formula=formula,term=term,n=len(v),months=v.announcement_month.nunique(),coef=fit.params[term],ci_low=lo,ci_high=hi))
 pd.DataFrame(regression).to_csv(OUT/'regressions.csv',index=False)
 yearly=z.groupby(['year','good','positive']).agg(events=('code','size'),post20=('post20','mean')).reset_index();yearly.to_csv(OUT/'yearly.csv',index=False)
 assert (z.response_date>z.announcement).all()
 for label in ['post20','post5','delay20']:
  valid=z[z[label].notna()];assert (valid[label+'_entry']>valid.response_date).all();assert (valid[label+'_exit']>=valid[label+'_entry']).all()
 assert hashes()==before
 checks=dict(events=len(z),stocks=z.code.nunique(),months=z.announcement_month.nunique(),valid20=int(z.post20.notna().sum()),live_unchanged=True,entry_after_response=True,raw_rows=len(raw),annual_stock_years=annual.groupby(['ts_code','end_date']).ngroups)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(checks);print(pd.DataFrame(summaries).to_string(index=False));print(pd.DataFrame(regression).to_string(index=False));print(pd.DataFrame(cells).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
