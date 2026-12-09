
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
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False
Q=Path('research/results/research_etf_last_year_domestic_results');Q.mkdir(exist_ok=True)
B=Path('research/results/research_etf_broad_validation_results');D=Path('data/etf_broad_validation')
C=Path('research/results/research_etf_domestic_check_results');a=pd.read_parquet(C/'monthly.parquet')
a=a[a.entry.isin(sorted(a.entry.unique())[-12:])]
h=pd.read_parquet(C/'holdings.parquet')
z=pd.read_parquet(B/'feature_panel.parquet').drop_duplicates('signal').set_index('signal')
names=pd.read_parquet(D/'selected_metadata.parquet').set_index('ts_code')['name']
p=pd.read_parquet(D/'daily.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
state=pd.read_parquet(C/'breadth.parquet').set_index('signal')
rows=[];legs=[];curves={};heat=[]
fee=.0005
def label(c):return f'{c} {names.get(c,c)}'
for rule in ['adjusted_switch','lowvol','market']:
 nav=1.; path={};prev={}
 for r in a[a.rule.eq(rule)].sort_values('entry').itertuples():
  end=z.at[r.signal,'exit']
  codes=sorted(h[(h.signal.eq(r.signal))&h.rule.eq(rule)].code) if rule!='market' else ['510300.SH']
  prices=px.loc[r.entry:end,codes]
  assert prices.iloc[[0,-1]].notna().all().all()
  weights={c:1/len(codes) for c in codes}
  if rule=='adjusted_switch':
   heat.append(pd.Series(weights,name=r.entry))
   for c in prev:legs.append([r.entry,'sell',c,label(c),prev[c],0])
   for c in codes:legs.append([r.entry,'buy',c,label(c),0,weights[c]])
   rows.append([r.signal,r.entry,end,state.at[r.signal,'breadth'],r.gross,(1+r.gross)*(1-fee)**2-1,
    '；'.join(map(label,codes)),'；'.join(map(label,sorted(set(codes)-set(prev)))),
    '；'.join(map(label,sorted(set(prev)-set(codes)))),'；'.join(map(label,sorted(set(prev)&set(codes))))])
  rel=prices.ffill()/prices.iloc[0]
  np.testing.assert_allclose(rel.iloc[-1].mean()-1,r.gross,atol=1e-12)
  for date,v in rel.mean(axis=1).items():path[date]=nav*(1-fee)*v*(1-fee if date==end else 1)
  nav*= (1+r.gross)*(1-fee)**2
  prev=weights
 if rule=='adjusted_switch':
  for c in prev:legs.append([end,'sell_final',c,label(c),prev[c],0])
 curves[rule]=pd.Series(path)
m=pd.DataFrame(rows,columns=['signal','entry','exit','breadth','gross','net','holdings','added','removed','retained'])
m.to_json(Q/'monthly.json',orient='records',date_format='iso',force_ascii=False,indent=2)
pd.DataFrame(legs,columns=['date','side','code','name','prior_target_weight','new_target_weight']).to_parquet(Q/'trade_legs.parquet',index=False)
v=pd.DataFrame(curves);v.to_parquet(Q/'daily_nav.parquet')
fig,ax=plt.subplots(figsize=(10,4.8))
v.rename(columns={'adjusted_switch':'普涨追强／其余低波','lowvol':'低波五行业','market':'沪深300ETF'}).plot(ax=ax)
ax.set_ylabel('含费净值');ax.set_title('最近12个完整持有月｜买卖各5基点');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(Q/'nav.png',dpi=160);plt.close(fig)
w=pd.DataFrame(heat).fillna(0).T
fig,ax=plt.subplots(figsize=(12,max(4,len(w)*.34)))
ax.imshow(w.values,aspect='auto',cmap='Blues',vmin=0,vmax=.2)
ax.set_xticks(range(len(w.columns)),[d.strftime('%Y-%m') for d in w.columns],rotation=45)
ax.set_yticks(range(len(w)),[label(c) for c in w.index],fontsize=8)
ax.set_title('月初买入后的目标持仓｜蓝色 = 20%')
fig.tight_layout();fig.savefig(Q/'positions.png',dpi=160);plt.close(fig)
print(m[['entry','exit','breadth','net','added','removed','retained']].to_string(index=False))
for c in v:
 x=np.r_[1,v[c].to_numpy()];print(c,x[-1]-1,(x/np.maximum.accumulate(x)-1).min())
