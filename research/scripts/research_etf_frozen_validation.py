"""Frozen A-strategy validation: same-pool controls, permutation, grid, exclusions, costs."""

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
import argparse,json
import numpy as np
import pandas as pd
from research_etf_extended_history import ROOT,DATA,CATEGORIES
from etf_validation_engine import simulate,risk_metrics

OUT=ROOT/'research/results/research_etf_frozen_validation_results'
SPLITS={('512800.SH','20250707'):2,('159851.SZ','20250714'):2,
        ('515880.SH','20260203'):3,('515880.SH','20260706'):2,
        ('159909.SZ','20210311'):9.795073139,('159928.SZ','20210625'):4,
        ('159938.SZ','20220530'):2,('159939.SZ','20230216'):2,
        ('515220.SH','20240412'):2,('512200.SH','20240812'):.35806260,
        ('516800.SH','20250908'):2,('515260.SH','20250915'):2,
        ('512760.SH','20260327'):2,('159516.SZ','20260330'):2,
        ('515050.SH','20260513'):3,('512480.SH','20260703'):2,
        ('159995.SZ','20260707'):2,('159516.SZ','20260710'):2}
ROUNDING={('159909.SZ','20210311'):1,('512200.SH','20240812'):2}


def context():
 base=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/monthly.parquet').query("rule=='original'").sort_values('entry')
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 groups=[]
 for r in base.itertuples():
  g=z[z.signal.eq(r.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code').sort_index()
  groups.append(g)
 codes=sorted(set(pd.concat(groups).index)|{'510300.SH','510500.SH'})
 return base,groups,px,codes


def select(g,px,signal,window=20,positions=5,threshold=.7,fixed_breadth=None):
 i=px.index.get_loc(signal)
 recent=px.iloc[i]/px.iloc[i-window]-1
 prior=px.iloc[i-window]/px.iloc[i-2*window]-1
 a=recent[g.index]-g.beta_market*recent['510300.SH']-g.beta_size*(recent['510500.SH']-recent['510300.SH'])
 p=prior[g.index]-g.beta_market*prior['510300.SH']-g.beta_size*(prior['510500.SH']-prior['510300.SH'])
 current20=px.iloc[i]/px.iloc[i-20]-1
 breadth=float(current20[g.index].gt(0).mean()) if fixed_breadth is None else fixed_breadth
 low=g.sort_values(['vol20','code'])
 flag=a.gt(a.median())&p.gt(p.median())
 ordered=g.assign(score=a).sort_values(['score','vol20','code'],ascending=[False,True,True])
 ordered=pd.concat([ordered.loc[flag.reindex(ordered.index)],low.loc[~flag.reindex(low.index)]])
 chosen=(ordered if breadth>=threshold else low).head(positions)
 weights=((np.array([.30,.25,.20,.15,.10]) if positions==5 else 1/positions+.05*((positions-1)/2-np.arange(positions)))
          if breadth>=threshold else np.repeat(1/positions,positions))
 return chosen.index.tolist(),weights,breadth,a.to_numpy(),p.to_numpy(),low.index.tolist()


def prepare():
 base,groups,px,codes=context()
 (OUT/'codes.json').write_text(json.dumps(codes),encoding='utf-8')
 original_h=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/holdings.parquet').query("rule=='original'")
 specs=[dict(name='original',kind='baseline'),dict(name='pool_equal',kind='benchmark'),
        dict(name='state_pool_equal',kind='benchmark')]
 for w in [15,20,25]:
  for k in [4,5,6]:
   for b in [.6,.7,.8]:specs.append(dict(name=f'grid_L{w}_K{k}_B{b:.1f}',kind='grid',window=w,positions=k,threshold=b))
 for excluded in [['telecom'],['oil_gas'],['metals'],['telecom','oil_gas','metals']]:
  for mode in ['fixed','recomputed']:
   specs.append(dict(name='remove_'+'_'.join(excluded)+'_'+mode,kind='sector',excluded=excluded,breadth_mode=mode))
 for years in [[2024],[2025],[2026],[2024,2025,2026]]:
  specs.append(dict(name='cash_years_'+'_'.join(map(str,years)),kind='year',years=years))
 for name in ['fee_x2','next_open','delayed_open','slip_15bp','combined']:
  specs.append(dict(name=name,kind='cost'))
 ids=np.full((len(specs),len(base),len(CATEGORIES)),-1,dtype=np.int32)
 weights=np.zeros(ids.shape,dtype=float)
 lookup={code:i for i,code in enumerate(codes)}
 audit=[]
 for j,r in enumerate(base.itertuples()):
  g=groups[j]
  for s,spec in enumerate(specs):
   window=spec.get('window',20);k=spec.get('positions',5);threshold=spec.get('threshold',.7)
   gg=g[~g.category.isin(spec.get('excluded',[]))]
   breadth=r.breadth if spec.get('breadth_mode','fixed')=='fixed' else None
   chosen,w,b,_,_,_=select(gg,px,r.signal,window,k,threshold,breadth)
   if spec['name']=='original':
    old=original_h[original_h.entry.eq(r.entry)].set_index('code').weight
    assert set(chosen)==set(old.index)
    assert np.allclose(w,[old[c] for c in chosen])
   if spec['name']=='pool_equal' or (spec['name']=='state_pool_equal' and r.breadth>=.7):
    chosen=g.index.tolist();w=np.repeat(1/len(g),len(g))
   if spec['kind']=='year' and r.entry.year in spec['years']:chosen=[];w=[]
   for t,(code,value) in enumerate(zip(chosen,w)):ids[s,j,t]=lookup[code];weights[s,j,t]=value
  audit.append(dict(entry=r.entry,signal=r.signal,exit=r.exit,breadth=r.breadth,industries=len(g)))
 np.savez_compressed(OUT/'deterministic_plans.npz',ids=ids,weights=weights)
 (OUT/'specifications.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2),encoding='utf-8')
 pd.DataFrame(audit).to_parquet(OUT/'months.parquet',index=False)
 # Common holding list for the existing corporate-action downloader.
 pd.DataFrame({'code':codes}).to_parquet(OUT/'holdings.parquet',index=False)
 print('PREPARED',len(specs),'deterministic scenarios;',len(codes),'eligible ETF codes;',len(base),'months',flush=True)


def market_arrays(codes):
 raw=pd.read_parquet(DATA/'daily.parquet')
 raw=raw[raw.ts_code.isin(codes)]
 all_dates=pd.DatetimeIndex(sorted(raw.date.unique()))
 dates=all_dates[(all_dates>=pd.Timestamp('2020-01-02'))&(all_dates<=pd.Timestamp('2026-11-03'))]
 close=raw.pivot(index='date',columns='ts_code',values='close').reindex(index=dates,columns=codes)
 opening=raw.pivot(index='date',columns='ts_code',values='open').reindex_like(close)
 split=np.ones(close.shape);rounding=np.zeros(close.shape,dtype=np.int32)
 dividend=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
 dv=pd.read_parquet(OUT/'dividends.parquet').dropna(subset=['ex_date','record_date','pay_date','div_cash'])
 dv=dv[['ts_code','ex_date','record_date','pay_date','div_cash']].drop_duplicates()
 assert not dv.duplicated(['ts_code','ex_date']).any()
 known=set()
 for row in dv.itertuples():
  if row.ts_code not in codes:continue
  ex=pd.Timestamp(row.ex_date)
  if ex not in dates:continue
  i=dates.get_loc(ex);c=codes.index(row.ts_code);p=dates.searchsorted(pd.Timestamp(row.pay_date))
  dividend[i,c]=row.div_cash;pay[i,c]=p
  known.add((row.ts_code,row.ex_date))
 for (code,day),ratio in SPLITS.items():
  date=pd.Timestamp(day)
  if code in codes and date in dates:
   split[dates.get_loc(date),codes.index(code)]=ratio
   rounding[dates.get_loc(date),codes.index(code)]=ROUNDING.get((code,day),0)
 af=raw.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(close)
 # CSI500 is used for signal estimation, never as a traded industry in these tests.
 assert not np.any(np.load(OUT/'deterministic_plans.npz')['ids']==codes.index('510500.SH'))
 changes=(af-af.shift()).abs().gt(1e-10)
 unresolved=[]
 for t,c in np.argwhere(changes.to_numpy()):
  key=(codes[c],dates[t].strftime('%Y%m%d'))
  if key not in known and key not in SPLITS and codes[c]!='510500.SH':unresolved.append((key,float(af.iloc[t,c]/af.iloc[t-1,c])))
 if unresolved:raise ValueError(f'Corporate actions need verification: {unresolved}')
 adjusted=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 market=adjusted['510300.SH'].pct_change(fill_method=None).reindex(dates).to_numpy()
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
 known_rf=pd.merge_asof(pd.DataFrame({'date':dates}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 rf=((1+known_rf.shift()/100)**(1/252)-1).to_numpy()
 assert np.isfinite(rf[1:]).all() and np.isfinite(market).all()
 return dates,close.ffill().fillna(0).to_numpy(),opening.fillna(0).to_numpy(),close.fillna(0).to_numpy(),split,rounding,dividend,pay,rf,market


def arrays_for(specs,months,dates):
 s=len(specs)
 first=np.array([dates.get_loc(x) for x in months.entry],dtype=np.int32)
 entries=np.repeat(first[None,:],s,axis=0)
 ends=np.repeat(dates.get_loc(pd.Timestamp('2026-11-02')),s).astype(np.int32)
 modes=np.zeros(s,dtype=np.int32);cost=np.tile([.0005,0.],(s,1));minimum=np.repeat(5.,s)
 for j,spec in enumerate(specs):
  name=spec['name']
  if name in ['fee_x2','combined']:cost[j,0]=.001;minimum[j]=10
  if name in ['slip_15bp','combined']:cost[j,1]=.0015
  if name in ['next_open','delayed_open','combined']:modes[j]=1
  if name in ['delayed_open','combined']:entries[j]+=1;ends[j]+=1
 return entries,ends,modes,cost,minimum


def deterministic():
 codes=json.loads((OUT/'codes.json').read_text())
 specs=json.loads((OUT/'specifications.json').read_text(encoding='utf-8'))
 months=pd.read_parquet(OUT/'months.parquet')
 dates,close,opening,closing,split,rounding,dividend,pay,rf,market=market_arrays(codes)
 plan=np.load(OUT/'deterministic_plans.npz');params=arrays_for(specs,months,dates)
 result=simulate(plan['ids'],plan['weights'],*params,close,opening,closing,split,rounding,dividend,pay)
 metrics=risk_metrics(*result,dates,params[1],rf,market)
 metrics=pd.concat([pd.DataFrame(specs),metrics],axis=1)
 metrics.to_csv(OUT/'deterministic_metrics.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(result[0].T,index=dates,columns=[s['name'] for s in specs]).to_parquet(OUT/'deterministic_nav.parquet')
 reference=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/accounts_continuous_10000/daily_nav.parquet').query("rule=='original'").set_index('date').value
 assert np.allclose(result[0][0,:len(reference)],reference.to_numpy(),atol=1e-7), 'Fast engine must exactly reproduce the full reference ledger'
 expected=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/accounts_continuous_10000/summary.parquet').query("rule=='original'").iloc[0]
 assert np.isclose(result[1][0],expected.fees) and result[3][0]==expected.orders
 print('REFERENCE DAILY PARITY PASSED',flush=True)
 print(metrics[['name','net_return','cagr','sharpe','max_drawdown','fees']].round(4).to_string(index=False),flush=True)


def permutations(mode,draws=5000):
 base,groups,px,codes=context()
 dates,close,opening,closing,split,rounding,dividend,pay,rf,market=market_arrays(codes)
 lookup={c:i for i,c in enumerate(codes)}
 baseline=np.load(OUT/'deterministic_plans.npz')
 ids=np.repeat(baseline['ids'][0:1,:,:5],draws,axis=0)
 weights=np.repeat(baseline['weights'][0:1,:,:5],draws,axis=0)
 offset=['joint_pair_global','joint_pair_vol_tercile','qualified_order_only'].index(mode)
 rng=np.random.default_rng(2026111101+offset)
 for j,row in enumerate(base.itertuples()):
  if row.breadth<.7:continue
  g=groups[j]
  _,_,_,a,p,low=select(g,px,row.signal,fixed_breadth=row.breadth)
  vol=g.vol20.to_numpy();global_ids=np.array([lookup[c] for c in g.index])
  low_order=np.array([g.index.get_loc(c) for c in low])
  groups_by_vol=np.array_split(low_order,3)
  flags=(a>np.median(a))&(p>np.median(p))
  for s in range(draws):
   if mode=='qualified_order_only':
    leaders=rng.permutation(np.flatnonzero(flags))
    order=np.r_[leaders,low_order[~flags[low_order]]]
   else:
    perm=np.arange(len(g))
    if mode=='joint_pair_global':perm=rng.permutation(len(g))
    else:
     for members in groups_by_vol:perm[members]=rng.permutation(members)
    aa=a[perm];pp=p[perm]
    flag=(aa>np.median(aa))&(pp>np.median(pp))
    leaders=np.flatnonzero(flag)
    order=np.r_[leaders[np.lexsort((global_ids[leaders],vol[leaders],-aa[leaders]))],low_order[~flag[low_order]]]
   ids[s,j]=global_ids[order[:5]]
 params=arrays_for([dict(name='random')]*draws,base,dates)
 result=simulate(ids,weights,*params,close,opening,closing,split,rounding,dividend,pay)
 metrics=risk_metrics(*result,dates,params[1],rf,market)
 metrics.insert(0,'path',np.arange(draws));metrics.insert(0,'mode',mode)
 metrics.to_parquet(OUT/f'permutation_{mode}.parquet',index=False)
 np.savez_compressed(OUT/f'permutation_plans_{mode}.npz',ids=ids,weights=weights)
 original=pd.read_csv(OUT/'deterministic_metrics.csv').query("name=='original'").iloc[0]
 print(mode,'draws',draws,'median',metrics.net_return.median(),'q95',metrics.net_return.quantile(.95),
       'original percentile',metrics.net_return.lt(original.net_return).mean(),
       'upper-tail p',(1+metrics.net_return.ge(original.net_return).sum())/(draws+1),flush=True)


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','deterministic','permutation'])
 parser.add_argument('--mode',choices=['joint_pair_global','joint_pair_vol_tercile','qualified_order_only'])
 parser.add_argument('--draws',type=int,default=5000);args=parser.parse_args()
 if args.phase=='prepare':prepare()
 elif args.phase=='deterministic':deterministic()
 else:permutations(args.mode,args.draws)
