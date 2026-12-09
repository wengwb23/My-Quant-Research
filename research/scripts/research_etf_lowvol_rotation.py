"""Low-state basket turnover: fixed signals, cold resets, explicit risk budget."""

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
import itertools,json,hashlib,inspect,sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import etf_daily_review as daily
from research_etf_frozen_validation import context,market_arrays,arrays_for,SPLITS
from research_etf_module_mechanisms import OUT as MODULES
from research_etf_passive_filter import setup as passive_setup
from research_etf_june_diagnosis import load as load_live,corporate
from etf_validation_engine import risk_metrics

ROOT=PROJECT_ROOT;OUT=ROOT/'research/results/research_etf_lowvol_rotation_results'
RULES=['dashboard','passive500','keep_valid','buffer7','buffer10','basket_even_month','basket_odd_month','risk_cost20','risk_cost60','risk_only20']
RISK_CACHE={}

def register():
 OUT.mkdir(exist_ok=True)
 files=[source_path('etf_daily_review.py'),source_path('etf_review_dashboard.py'),source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py'),MODULES/'plans.npz',ROOT/'etf_personal_backtest_results/summary.json']
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,
  primary='Lower low-volatility basket replacement costs, not forecast positive weak-market returns. Preserve five equal-weight industry representatives and original high-branch targets.',
  initialization='Each independent account constructs its own selection path from EMPTY holdings: at first entry and every high-to-low transition select original low5 immediately; high targets always original. Never reuse warm selection paths at annual/rolling resets.',
  eligibility='Retain prior planned basket members ONLY if still current original eligible representative. Forced exits refilled immediately, even on off-parity months. Planned basket is a proxy for real inventory; actual shares/fees are simulated separately.',
  controls=dict(keep_valid='Keep eligible previous low basket; fill missing with current low-vol rank.',buffer7='Keep previous names if vol20 rank<=7, fill current low rank.',buffer10='Same rank<=10, sensitivity not calibrated.',basket_even_month='Re-pick low basket in even calendar months, retain/fill in odd; first/high->low always fresh.',basket_odd_month='Opposite parity; both tested, no lucky starting phase selection.'),
  risk_cost='Search combinations of5 in union(original low5, eligible previous planned low basket), at most252 sets. Sample covariance of simple daily adjusted returns over20/60 known sessions, >=80% complete rows. Choose fewest new basket names subject to equal-weight estimated variance<=original low5 estimated variance; then variance then code tie break. Fallback original if covariance unavailable.',
  derivation='Fully invested equal5, equal slot budget V/5, estimated replacement cost2*max(5,.0005*V/5) per name; positive common coefficient makes min anticipated fee equivalent to min replacements. Real lots, funding and partial trades can differ. Risk budget inherits original portfolio, not a fitted extra threshold or claimed optimal risk appetite.',
  risk_only20='Same union and covariance, choose lowest variance; replacement count only tie-break. Ablate cost priority.',
  execution='Monthly target review remains active even for two-month basket rules; passive500 suppresses continuing-position small adjustments where prescribed weight unchanged. Calendar-parity rule delays basket choice, not all execution checks. Standard commission .0005 min5, ETFtax0, lots100, cash0; combined fee2 min10, extra1session/open and15bp adverse both sides.',
  tests='Original 2020-Nov02 history full/annual/5y/3y/1y/70 rolling12; recent independent Jun01-Nov12 using current cache; 10000 and100000 full/current controls. All stateful basket paths cold-rebuilt per account. Index2010-2016 optional gross mechanism check, not executable ETF net performance.',
  limitations='Retrospective after June weakness diagnosis; multiple candidates not multiplicity corrected, not fresh OOS. Covariance budget only a forecast; realized variance can exceed original. Universe representative changes can force remaining turnover.',
  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==protocol['inputs'],'Inputs changed: use a separately dated research snapshot'
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 return protocol

def choose(g,px,signal,previous,original,rule,dataset):
 """The reference and candidates are measured with the same point-in-time covariance."""
 ordered=g.sort_values(['vol20','code']).index.tolist();previous=[c for c in previous if c in g.index]
 audit=dict(before_count=len(previous),new_names=len(set(original)-set(previous)),risk_window=None,risk_reference=None,risk_chosen=None,risk_rows=None,fallback=False)
 if rule in ['dashboard','passive500']:return original,audit
 if rule=='keep_valid':kept=previous
 elif rule.startswith('buffer'):
  limit=int(rule.removeprefix('buffer'));kept=[c for c in previous if ordered.index(c)<limit]
 else:kept=None
 if kept is not None:
  result=kept+[c for c in ordered if c not in kept][:5-len(kept)];audit['new_names']=len(set(result)-set(previous));return result,audit
 window=60 if rule.endswith('60') else 20
 union=tuple(sorted(set(original)|set(previous)));key=(dataset,str(signal),window,union)
 if key not in RISK_CACHE:
  r=px.loc[:signal,list(union)].pct_change(fill_method=None).tail(window).dropna()
  RISK_CACHE[key]=(r.cov().to_numpy(),len(r))
 covariance,n=RISK_CACHE[key];lookup={c:i for i,c in enumerate(union)}
 if n<max(10,int(.8*window)):
  audit['fallback']=True;return original,audit
 def variance(names):
  ix=[lookup[c] for c in names];return float(covariance[np.ix_(ix,ix)].sum()/25)
 ref=variance(original);best=None;chosen=None
 for basket in itertools.combinations(union,5):
  var=variance(basket);changes=len(set(basket)-set(previous))
  if rule.startswith('risk_cost') and var>ref+1e-12:continue
  score=(var,changes,basket) if rule=='risk_only20' else (changes,var,basket)
  if best is None or score<best:best=score;chosen=list(basket)
 assert chosen is not None
 audit.update(new_names=len(set(chosen)-set(previous)),risk_window=window,risk_reference=ref,risk_chosen=variance(chosen),risk_rows=n)
 if rule.startswith('risk_cost'):assert audit['risk_chosen']<=ref+1e-12
 return chosen,audit

def plans(base,groups,px,original_ids,original_w,codes,start,stop,dataset,trace=False):
 end=len(base) if stop is None else stop;n=end-start
 ids=np.full((len(RULES),n,5),-1,dtype=np.int32);weights=np.zeros(ids.shape);records=[];lookup={c:i for i,c in enumerate(codes)}
 for s,rule in enumerate(RULES):
  previous=[];was_high=None
  for j in range(start,end):
   local=j-start;row=base.iloc[j];g=groups[j];high=row.breadth>=.7
   original=[codes[c] for c in original_ids[j] if c>=0];w=original_w[j,:len(original)]
   audit={};before=previous.copy();forced=len(set(before)-set(g.index))
   if high or not previous or was_high:
    result=original;reason='high' if high else 'initial_or_transition'
   elif rule in ['basket_even_month','basket_odd_month']:
    match=row.entry.month%2==(0 if rule=='basket_even_month' else 1)
    result,audit=choose(g,px,row.signal,previous,original,'passive500' if match else 'keep_valid',dataset);reason='parity_refresh' if match else 'parity_keep'
   else:result,audit=choose(g,px,row.signal,previous,original,rule,dataset);reason='low_selection'
   if not high:w=np.repeat(.2,5)
   assert len(result)==5 and len(set(result))==5 and set(result).issubset(g.index)
   ids[s,local]=[lookup[c] for c in result];weights[s,local]=w
   if high:
    assert result==original and np.array_equal(w,original_w[j,:5])
   if trace:
    records.append(dict(dataset=dataset,account_start=str(base.entry.iloc[start].date()),rule=rule,entry=row.entry,signal=row.signal,high=high,reason=reason,
     previous=','.join(before),original=','.join(original),chosen=','.join(result),forced_exits=forced,
     replacements=len(set(result)-set(before)),original_replacements=len(set(original)-set(before)),**{k:v for k,v in audit.items() if k not in ['new_names']}))
   previous=result;was_high=high
 return ids,weights,records

def recent_context():
 panel,latest,meta,expanded,through=load_live();holdings=pd.read_parquet(ROOT/'etf_personal_backtest_results/holdings.parquet')
 source=inspect.getsource(daily.select).replace('def select(','def representatives(',1).split('    low=b.sort_values',1)[0]+'    return b,px,breadth\n'
 namespace=daily.__dict__.copy();exec(compile(source,'research_representatives','exec'),namespace)
 groups=[];rows=[]
 for entry,g in holdings.groupby('entry',sort=True):
  signal=g.signal.iloc[0];tab,_,b=namespace['representatives'](panel,expanded if signal>through else meta,signal)
  groups.append(tab.set_index('code'));rows.append(dict(entry=entry,signal=signal,breadth=b))
 base=pd.DataFrame(rows);codes=sorted(set(pd.concat(groups).index)|{'510300.SH'})
 original_ids=np.array([[codes.index(c) for c in holdings.loc[holdings.entry.eq(r.entry),'code']] for r in base.itertuples()],dtype=np.int32)
 original_w=np.array([holdings.loc[holdings.entry.eq(r.entry),'weight'].to_numpy() for r in base.itertuples()])
 dates=pd.DatetimeIndex(sorted(panel.loc[panel.date.between('2026-06-01',latest),'date'].unique()));close,split,rounding,div,pay,actions=corporate(panel,dates,codes)
 af=panel[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='adj_factor').reindex(index=dates,columns=codes)
 unresolved=[]
 for t,c in np.argwhere(af.ffill().diff().abs().gt(1e-9).to_numpy()):
  day=dates[t];code=codes[c]
  if (code,day.strftime('%Y%m%d')) not in SPLITS and actions[actions.ts_code.eq(code)&actions.ex_date.eq(day)].empty:unresolved.append((code,str(day.date())))
 if unresolved:raise ValueError(f'Unverified recent corporate actions: {unresolved}')
 opening=panel[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='open').reindex(index=dates,columns=codes)
 px=panel.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
 known=pd.merge_asof(pd.DataFrame({'date':dates}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 rf=((1+known.shift()/100)**(1/252)-1).to_numpy();market=px['510300.SH'].pct_change(fill_method=None).reindex(dates).to_numpy()
 arrays=(dates,close.ffill().fillna(0).to_numpy(),opening.fillna(0).to_numpy(),close.fillna(0).to_numpy(),split,rounding,div,pay,rf,market)
 return base,groups,px,codes,original_ids,original_w,arrays

def main():
 protocol=register();_,simulate=passive_setup();base,groups,px,codes=context()
 defs=json.loads((MODULES/'specifications.json').read_text());k=next(i for i,d in enumerate(defs) if d['name']=='A_dual_tilt');p=np.load(MODULES/'plans.npz');original_ids=p['ids'][k];original_w=p['weights'][k]
 historic=(base,groups,px,codes,original_ids,original_w,market_arrays(codes));recent=recent_context()
 rows=[];navs={};trace=[];checks={}
 def execute(data,start,stop,label,cost,capital=10000,record=False):
  b,g,x,cs,oi,ow,arrays=data;dates,mark,opening,closing,split,rounding,div,pay,rf,market=arrays
  ids,w,audit=plans(b,g,x,oi,ow,cs,start,stop,label.split('_')[0],trace=record);trace.extend(audit)
  end=len(b) if stop is None else stop;mm=b.iloc[start:end];n=len(RULES);scale=capital/10000.
  if label.startswith('recent_june'):
   en=np.repeat(np.array([[dates.get_loc(d) for d in mm.entry]],dtype=np.int32),n,axis=0);ends=np.repeat(len(dates)-1,n).astype(np.int32)
   modes=np.zeros(n,dtype=np.int32);fee=np.tile([.0005,0.],(n,1));minimum=np.repeat(5.,n)
   if cost=='combined':en+=1;modes[:]=1;fee[:]=[.001,.0015];minimum[:]=10 # common terminal latest close/open date, no unavailable next quote invented
  else:
   en,ends,modes,fee,minimum=arrays_for([{'name':'original' if cost=='standard' else 'combined'}]*n,mm,dates)
   if stop is not None:ends[:]=dates.get_loc(b.entry.iloc[stop])+(cost=='combined')
  offset=int(en[0,0]);en-=offset;ends-=offset;subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
  bands=np.full((n,len(mm)),500./scale);bands[0]=0
  result=simulate(ids,w,en,ends,modes,fee,minimum/scale,mark[offset:]/scale,opening[offset:]/scale,closing[offset:]/scale,
   split[offset:],rounding[offset:],div[offset:]/scale,subpay,bands,np.ones(n,dtype=np.int32),np.ones((n,len(mm),len(cs)),dtype=np.float32),np.zeros(n))
  stats=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  for s,rule in enumerate(RULES):
   row=stats.iloc[s].to_dict();row.update(rule=rule,cost=cost,capital=capital,test=label);row['final']*=scale;row['fees']*=scale
   r=result[0][s,1:ends[s]+1]/result[0][s,:ends[s]]-1;row.update(worst_day=float(r.min()),tail_mean95=float(r[r<=np.quantile(r,.05)].mean()))
   rows.append(row)
   if record:navs[f'{label}_{cost}_{capital}_{rule}']=pd.Series(result[0][s,:ends[s]+1]*scale,index=dates[offset:offset+ends[s]+1])
  if label=='history_full' and cost=='standard' and capital==10000:
   old=pd.read_parquet(MODULES/'daily_nav.parquet').A_dual_tilt.loc[:'2026-11-02'];assert np.allclose(result[0][0,:len(old)],old,atol=1e-7);checks['historical_dashboard_daily_parity']=True
   assert np.isclose(result[0][1,ends[1]],32178.1)
  if label=='recent_june' and cost=='standard' and capital==10000:
   old=pd.read_parquet(ROOT/'etf_personal_backtest_results/daily_nav.parquet').value;assert np.allclose(result[0][0,:len(old)],old,atol=1e-7);checks['june_dashboard_daily_parity']=True
 tests=[('history_full',0,None)]
 for j,r in enumerate(base.itertuples()):
  if r.entry.month==1:tests.append((str(r.entry.year),j,j+12 if j+12<len(base) else None))
 for years in [5,3,1]:
  j=int(np.flatnonzero(base.entry.ge(pd.Timestamp('2026-11-02')-pd.DateOffset(years=years)).to_numpy())[0]);tests.append((f'history_{years}y',j,None))
 for j in range(len(base)-12):tests.append((f'rolling_{base.entry.iloc[j]:%Y-%m}',j,j+12))
 for number,(label,start,stop) in enumerate(tests):
  for cost in ['standard','combined']:execute(historic,start,stop,label,cost,record=label=='history_full' and cost=='standard')
  if number%10==0:print('ACCOUNT GROUP',number,label,flush=True)
 print('HISTORICAL ACCOUNTS DONE',flush=True)
 for capital in [10000,100000]:
  for cost in ['standard','combined']:
   execute(recent,0,None,'recent_june',cost,capital,record=cost=='standard')
   if capital==100000:execute(historic,0,None,'history_full',cost,capital)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 a=pd.DataFrame(trace).drop_duplicates(['dataset','account_start','rule','entry']);a.to_csv(OUT/'selection_trace.csv',index=False,encoding='utf-8-sig')
 risk=a[a.rule.isin(['risk_cost20','risk_cost60'])&a.risk_reference.notna()]
 assert (risk.risk_chosen<=risk.risk_reference+1e-12).all()
 checks.update(risk_budget_held_in_signal_estimate=True,all_high_targets_unchanged=True,cold_initial_basket_for_every_account=True,recent_corporate_actions_verified=True,
  live_files_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['inputs'].items()),account_rows=len(metrics))
 assert checks['live_files_unchanged'];(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(metrics.query("capital==10000 and cost=='standard' and test in ['history_full','recent_june']")[['test','rule','net_return','sharpe','max_drawdown','fees','orders']].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 with threadpool_limits(limits=1):main()
