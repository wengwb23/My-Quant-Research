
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
import argparse
from etf_strategy_weights import RANK_WEIGHTS, RANK_WEIGHTS_5
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False
parser=argparse.ArgumentParser(description='Run the ETF strategy with cash, board lots and minimum commissions.')
parser.add_argument('--calendar-blocks',action='store_true')
parser.add_argument('--confirm-leaders',action='store_true')
parser.add_argument('--retain-leaders',action='store_true')
parser.add_argument('--weight-test',action='store_true')
parser.add_argument('--weight-annual',action='store_true')
parser.add_argument('--tilt-grid',action='store_true')
parser.add_argument('--tilt-shapes',action='store_true')
parser.add_argument('--slippage-bp',type=float,default=0.)
parser.add_argument('--capital',type=int)
parser.add_argument('--gold-defense',action='store_true')
parser.add_argument('--A-comparison',action='store_true')
parser.add_argument('--A-source',type=Path,default=Path('research/results/research_etf_A01_industry_factor_results'))
parser.add_argument('--A-start',help='Optional matched research-account start date; requires --A-comparison.')
args=parser.parse_args()
if args.A_start and not args.A_comparison:
 parser.error('--A-start requires --A-comparison')
if args.gold_defense:
 args.weight_test=True
 if args.capital is None:
  args.capital=10000
if args.capital is not None and args.capital<=0:
 parser.error('--capital must be positive')
if not np.isfinite(args.slippage_bp) or not 0<=args.slippage_bp<10000:
 parser.error('--slippage-bp must be in [0, 10000)')
if args.tilt_shapes:
 args.tilt_grid=True
if args.weight_annual or args.tilt_grid:
 args.weight_test=True
base=Path('research/results/research_etf_1_3_5_year_results')
Q=Path('research/results/research_etf_weight_annual_results') if args.weight_annual else (
 Path('research/results/research_etf_weight_results' if args.calendar_blocks else 'research/results/research_etf_weight_rolling_results') if args.weight_test else (
 Path('research/results/research_etf_leader_confirmation_results') if args.confirm_leaders else (
 Path('research/results/research_etf_leader_retention_results') if args.retain_leaders else (
 Path('research/results/research_etf_calendar_blocks_results') if args.calendar_blocks else base))))
if args.tilt_grid:
 Q=Path('research/results/research_etf_tilt_grid_annual_results' if args.weight_annual else
        'research/results/research_etf_tilt_grid_results' if args.calendar_blocks else 'research/results/research_etf_tilt_grid_rolling_results')
if args.tilt_shapes:
 Q=Path('research/results/research_etf_tilt_shapes_results')
if args.gold_defense:
 Q=Path('research/results/research_etf_gold_defense_annual_results' if args.weight_annual else 'research/results/research_etf_gold_defense_results')
if args.A_comparison:
 Q=args.A_source/('accounts_annual' if args.weight_annual else 'accounts_continuous')
 if args.A_start:
  Q=Q.with_name(Q.name+'_from_'+pd.Timestamp(args.A_start).strftime('%Y%m%d'))
if args.capital is not None:
 Q=Q.with_name(f'{Q.name}_{args.capital}')
if args.slippage_bp:
 Q=Q.with_name(f'{Q.name}_slip_{args.slippage_bp:g}bp')
Q.mkdir(exist_ok=True)
capital=float(args.capital) if args.capital is not None else (100000. if args.weight_test else 10000.)
slippage=args.slippage_bp/10000
D=Path('data/etf_broad_validation')
B=Path('research/results/research_etf_domestic_check_results')
policy=json.loads(Path('etf_fee_policy.json').read_text(encoding='utf-8-sig'))
rate=policy['commission_rate_each_side'];minimum=policy['minimum_commission_cny_per_order']
sell_tax=policy['strategy_simulated_sell_stamp_duty_rate']
a=pd.read_parquet(B/'monthly.parquet')
h=pd.read_parquet(B/'holdings.parquet')
comparison_holdings=None
if args.A_comparison:
 comparison_source=args.A_source
 a=pd.read_parquet(comparison_source/'monthly.parquet').assign(missing=0)
 comparison_holdings=pd.read_parquet(comparison_source/'holdings.parquet')
 h=comparison_holdings[['signal','rule','code']]
 counts=a.groupby(a.entry.dt.to_period('M')).rule.nunique()
 calendar=pd.period_range(counts.index.min(),counts.index.max(),freq='M')
 gaps=calendar[~calendar.isin(counts.index[counts.eq(a.rule.nunique())])]
 if len(gaps):
  a=a[a.entry.dt.to_period('M')>gaps[-1]]
 if args.A_start:
  a=a[a.entry.ge(pd.Timestamp(args.A_start))]
p=pd.read_parquet(D/'daily.parquet',columns=['date','ts_code','close','adj_factor'])
px=p.pivot(index='date',columns='ts_code',values='close').sort_index()
f=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(px)
dividend_path=(comparison_source if args.A_comparison else base)/'dividends.parquet'
div=pd.read_parquet(dividend_path).dropna(subset=['ex_date','record_date','pay_date','div_cash'])
div=div[['ts_code','ex_date','record_date','pay_date','div_cash']].drop_duplicates()
assert not div.duplicated(['ts_code','ex_date']).any()
div=div.set_index(['ts_code','ex_date'])
splits={('512800.SH','20250707'):2,('159851.SZ','20250714'):2,
        ('515880.SH','20260203'):3,('515880.SH','20260706'):2}
split_rounding={}
if args.A_comparison and (comparison_source/'corporate_splits.json').exists():
 for key,action in json.loads((comparison_source/'corporate_splits.json').read_text(encoding='utf-8')).items():
  code,day=key.split(':')
  splits[(code,day)]=float(action['ratio'])
  split_rounding[(code,day)]=action.get('rounding')
latest=pd.Timestamp('2026-11-02')
first_2026=a.loc[a.entry.dt.year.eq(2026),'entry'].min()
if args.weight_annual:
 periods=[(str(year),pd.Timestamp(year,1,1),
           a.loc[a.entry.dt.year.gt(year),'entry'].min() if year<2026 else latest,
           12 if year<2026 else 10) for year in range(2020,2027)]
 if args.A_comparison:
  periods=[p for p in periods if (a.entry.dt.year.eq(int(p[0]))&a.rule.eq('original')).sum()==p[3]]
elif args.calendar_blocks:
 periods=[('2020–2025',pd.Timestamp('2020-01-01'),first_2026,72),
          ('2021–2025',pd.Timestamp('2021-01-01'),first_2026,60),
          ('2026 YTD',first_2026,latest,10)]
else:
 periods=[(years,None,latest,years*12) for years in [1,3,5]]
 if args.weight_test:
  start=pd.Timestamp('2020-01-01')
  count=a.loc[a.rule.eq('adjusted_switch')&a.entry.ge(start)&a.entry.lt(latest),'entry'].nunique()
  periods.append((0,start,latest,count))
names={'adjusted_switch':'普涨追强／其余低波','lowvol':'低波五行业','market':'沪深300ETF'}
if args.A_comparison:
 names=(json.loads((comparison_source/'strategy_names.json').read_text(encoding='utf-8'))
        if (comparison_source/'strategy_names.json').exists() else {'original':'原A','industry_peer':'行业等权代理A'})
 if not args.weight_annual:
  periods=[(0,a.entry.min(),latest,a.entry.nunique())]
weight_rules={'rank_weight':'普涨按排名倾斜','inverse_vol':'低波按波动配权','combined_weight':'两种配权组合',
              'leaders_only_weight':'只在合格领涨内部倾斜'}
tilt_steps={'tilt_125':.0125}
if args.tilt_grid:
 weight_rules={'rank_weight':'间隔2.5个百分点','tilt_125':'间隔1.25个百分点','tilt_500':'间隔5个百分点'}
shape_weights={'top_only':(.30,.225,.20,.175,.10),'top_equal_funding':(.30,.175,.175,.175,.175)}
defense_rules={f'{asset}_{threshold}':(asset,threshold/100) for asset in ('cash','gold') for threshold in (10,20,30)}
if args.tilt_shapes:
 weight_rules.update(top_only='只加第一名，从第五名减',top_equal_funding='第一名30%，其余平分')
if args.weight_test and not args.A_comparison:
 names.update(weight_rules)
 if args.weight_annual and not args.tilt_grid:
  names={key:names[key] for key in ['adjusted_switch','rank_weight']}
 if args.tilt_grid:
  names.pop('lowvol')
  if args.calendar_blocks or args.weight_annual:
   names.pop('market')
 if args.gold_defense:
  names={'rank_weight':'广度择势5档',**{key:key for key in defense_rules}}
 weight_signals=pd.read_parquet('research/results/research_etf_extended_history_results/monthly.parquet').set_index('entry')
 volatility=pd.read_parquet('research/results/research_etf_broad_validation_results/feature_panel.parquet',
                            columns=['entry','code','vol20']).set_index(['entry','code']).vol20

def target_weights(rule,date,codes):
 if args.A_comparison and codes:
  return comparison_holdings.loc[comparison_holdings.entry.eq(date)&comparison_holdings.rule.eq(rule)].set_index('code').weight.to_dict()
 if args.gold_defense and codes:
  signal=weight_signals.loc[date]
  ranked=signal.adjusted_switch_codes.split(',')
  if signal.breadth>=.7:
   return dict(zip(ranked,RANK_WEIGHTS_5,strict=True))
  if rule in defense_rules and signal.breadth<defense_rules[rule][1]:
   return {code:.5 if code=='518880.SH' else .10 for code in codes}
  return dict.fromkeys(codes,.20)
 if rule not in weight_rules or not codes:
  return dict.fromkeys(codes,1/len(codes)) if codes else {}
 signal=weight_signals.loc[date]
 ranked=signal.adjusted_switch_codes.split(',')
 assert set(ranked)==set(codes)
 if signal.breadth>=.7 and rule=='tilt_500':
  return dict(zip(ranked,RANK_WEIGHTS_5,strict=True))
 if signal.breadth>=.7 and rule in shape_weights:
  return dict(zip(ranked,shape_weights[rule],strict=True))
 if signal.breadth>=.7 and rule in tilt_steps:
  step=tilt_steps[rule]
  return dict(zip(ranked,[.20+offset*step for offset in (2,1,0,-1,-2)],strict=True))
 if signal.breadth>=.7 and rule=='leaders_only_weight':
  eligible=set(signal.eligible_leaders.split(','))
  leaders=[code for code in ranked if code in eligible]
  weights=dict.fromkeys(codes,.20)
  for i,code in enumerate(leaders):
   weights[code]+=.025*((len(leaders)-1)/2-i)
  return weights
 if signal.breadth>=.7 and rule in ('rank_weight','combined_weight'):
  return dict(zip(ranked,RANK_WEIGHTS,strict=True))
 if signal.breadth<.7 and rule in ('inverse_vol','combined_weight'):
  vol=volatility.loc[date].reindex(codes).to_numpy()
  assert np.isfinite(vol).all() and (vol>0).all()
  lower,upper=0.,.25*vol.max()
  for _ in range(48):
   scale=(lower+upper)/2
   if np.clip(scale/vol,.15,.25).sum()<1:
    lower=scale
   else:
    upper=scale
  weights=np.clip((lower+upper)/2/vol,.15,.25)
  assert np.isclose(weights.sum(),1)
  return dict(zip(codes,weights))
 return dict.fromkeys(codes,.20)
retention=[]
if args.retain_leaders:
 eligible=pd.read_parquet('research/results/research_etf_extended_history_results/monthly.parquet').set_index('entry')
 names['retain_switch']='普涨续持合格领涨'
if args.confirm_leaders:
 confirmed=pd.read_parquet('research/results/research_etf_extended_history_results/leader_confirmation_monthly.parquet')
 confirmed=confirmed[confirmed.entry.dt.year.ge(2020)]
 signals=confirmed[['signal','entry','confirmed_switch']].rename(columns={'confirmed_switch':'gross'})
 a=pd.concat([a,signals.assign(rule='confirmed_switch',missing=0)],ignore_index=True)
 positions=confirmed[['signal','confirmed_switch_codes']].assign(rule='confirmed_switch')
 positions['code']=positions.confirmed_switch_codes.str.split(',')
 h=pd.concat([h,positions[['signal','rule','code']].explode('code')],ignore_index=True)
 names['confirmed_switch']='追强加5日确认'
summary=[];ledger=[];actions=[]
fig,axes=plt.subplots(len(periods),2,figsize=(12,3.3*len(periods)),squeeze=False)
for row,(years,begin,end,months) in enumerate(periods):
 for rule,label in names.items():
  signal_rule='adjusted_switch' if rule=='retain_switch' or rule in weight_rules or args.gold_defense else rule
  g=a[a.rule.eq(signal_rule)&a.entry.lt(end)].sort_values('entry')
  g=g[g.entry.ge(begin)] if begin is not None else g.tail(months)
  assert len(g)==months and g.missing.eq(0).all()
  entries=list(g.entry);start=entries[0]
  holdings={r.entry:sorted(h[h.signal.eq(r.signal)&h.rule.eq(signal_rule)].code) if rule!='market' else ['510300.SH'] for r in g.itertuples()}
  if args.gold_defense and rule in defense_rules and defense_rules[rule][0]=='gold':
   for day,codes in holdings.items():
    if weight_signals.at[day,'breadth']<defense_rules[rule][1]:
     codes.append('518880.SH')
  pos={};cash=capital;fees=0;orders=0;last=None;nav=[];receivables=[]
  def trade(date,code,n,price):
   fee=max(minimum,abs(n)*price*rate)
   tax=abs(n)*price*sell_tax if n<0 else 0.
   actions.append((years,rule,date,code,n,price,fee,'trade',tax))
   return n*price+fee+tax,fee
  for d in px.loc[start:end].index:
   if last is not None:
    for c,n in pos.items():
     old=f.at[last,c];new=f.at[d,c]
     if pd.notna(old) and pd.notna(new) and not np.isclose(old,new,rtol=0,atol=1e-10):
      key=(c,d.strftime('%Y%m%d'))
      if key in splits:
       shares=pos[c]*splits[key]
       pos[c]=(int(np.floor(shares)) if split_rounding.get(key)=='floor' else
               int(np.ceil(shares)) if split_rounding.get(key)=='ceil' else shares)
       actions.append((years,rule,d,c,0,float(splits[key]),0,'split_ratio',0.))
      else:
       event=div.loc[key]
       assert pd.Timestamp(event.record_date)==last, (c,d,'verify entitlement timing')
       pay=pd.Timestamp(event.pay_date);assert pay>=d
       receivables.append((pay,n*float(event.div_cash),c))
   for pay,amount,code in receivables:
    if pay<=d:
     cash+=amount
     actions.append((years,rule,d,code,0,amount,0,'dividend_cash',0.))
   receivables=[x for x in receivables if x[0]>d]
   mark=px.loc[:d,list(pos)].ffill().iloc[-1] if pos else pd.Series(dtype=float)
   if d in holdings or d==end:
    codes=holdings.get(d,[])
    if rule=='retain_switch' and codes:
     leaders=eligible.at[d,'eligible_leaders'].split(',')
     kept=[c for c in leaders if c in pos]
     if set(kept)-set(codes):
      # Preserve the original rank among all fresh candidates when filling the remaining slots.
      ranked=eligible.at[d,'adjusted_switch_codes'].split(',')
      chosen=list(dict.fromkeys(kept+ranked))[:5]
      retention.append((years,d,','.join(sorted(set(chosen)-set(codes))),','.join(sorted(set(codes)-set(chosen)))))
      codes=sorted(chosen)
    assert px.loc[d,list(set(codes)|set(pos))].notna().all()
    value=cash+sum(n*mark[c] for c,n in pos.items())
    weights=target_weights(rule,d,codes)
    tgt={c:int(value*weights[c]/px.at[d,c]/100+1e-10)*100 for c in codes}
    for c,n in list(pos.items()):
     diff=tgt.get(c,0)-n
     if diff<0:
      cost,fee=trade(d,c,diff,px.at[d,c]*(1-slippage));cash-=cost;fees+=fee;orders+=1;pos[c]+=diff
    for c in codes:
     price=px.at[d,c]*(1+slippage);n=((tgt[c]-pos.get(c,0))//100)*100
     while n>0 and n*price+max(minimum,n*price*rate)>cash+1e-8:n-=100
     if n>0:
      cost,fee=trade(d,c,n,price);cash-=cost;fees+=fee;orders+=1;pos[c]=pos.get(c,0)+n
    pos={c:n for c,n in pos.items() if n}
    mark=px.loc[d,list(pos)]
    assert cash>=-1e-7
   val=cash+sum(n*mark[c] for c,n in pos.items())+sum(x[1] for x in receivables)
   nav.append(val);ledger.append((years,rule,d,val,cash));last=d
  dates=px.loc[start:end].index;y=np.array(nav);dd=y/np.maximum.accumulate(np.r_[capital,y])[1:]-1
  assert not pos and not receivables
  summary.append([years,start,end,rule,y[-1],y[-1]/capital-1,(y[-1]/capital)**(365.25/(end-start).days)-1,dd.min(),fees,orders])
  axes[row,0].plot(dates,y,label=label)
  axes[row,1].plot(dates,dd*100,label=label)
 label=(f'{start:%Y-%m}起连续回测' if args.A_comparison else '2020年起连续回测') if years==0 else str(years) if args.calendar_blocks or args.weight_annual else f'近{years}年'
 for ax,title in zip(axes[row],[f'{label}｜账户金额（元）',f'{label}｜回撤（%）']):
  ax.set_title(title);ax.grid(alpha=.2)
  loc=mdates.AutoDateLocator(minticks=4,maxticks=6);ax.xaxis.set_major_locator(loc);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
 axes[row,0].legend(fontsize=8)
fig.suptitle(f'每段独立投入{capital/10000:g}万元｜单边万五、最低5元｜单边滑点{args.slippage_bp:g}基点');fig.tight_layout();fig.savefig(Q/'nav_drawdown.png',dpi=160);plt.close(fig)
s=pd.DataFrame(summary,columns=['years','start','end','rule','final','return','cagr','drawdown','fees','orders'])
s.to_parquet(Q/'summary.parquet',index=False)
pd.DataFrame(ledger,columns=['years','rule','date','value','cash']).to_parquet(Q/'daily_nav.parquet',index=False)
t=pd.DataFrame(actions,columns=['years','rule','date','code','signed_shares','price_or_action_cash','fee','event','stamp_duty'])
t.to_parquet(Q/'trades.parquet',index=False)
if args.retain_leaders:
 pd.DataFrame(retention,columns=['period','entry','retained_instead','displaced']).to_parquet(Q/'retention.parquet',index=False)
print(s.round(4).to_string(index=False))
print('action counts',t[t.signed_shares.eq(0)].groupby(['years','rule']).size().to_dict())
