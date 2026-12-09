"""Frozen component: state dependence, ranking shape and portfolio selection bridge."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_component_states_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(component='Frozen126/21/5, S_unique=S projected off centered M at signal; no new component fitting.',states='B>0.5 vs<=0.5; market20>0 vs<=0,4cross states; lowvol20 vs strictly prior expanding historicalmedian. All exante.',selection='N=1,3,5 sensitivity, not choose best. Top/middle/bottom cross-sectional tercile mean outcomes; top5 swap decomposition versus A20.',inference='5000 circular6calendar month blocks. Matched IC and returns; old reused sample no OOS or multiplicity correction; no live changes.'),indent=2))
 panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal']);raw=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();vol=px['510300.SH'].pct_change(fill_method=None).rolling(20).std()*np.sqrt(252)
 rows=[];buckets=[];swaps=[];states=[]
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.set_index('code').sort_index();m=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0];t=px.index.get_loc(m.signal);mr=px.iloc[t]['510300.SH']/px.iloc[t-20]['510300.SH']-1;lv=vol.loc[m.signal]<=vol[vol.index<m.signal].median();state=dict(scope=scope,period=period,year=int(period[:4]),breadth=m.breadth,market20=mr,lowvol=bool(lv));states.append(state)
  future=g.future;pool=future.mean();old=g.A20.sort_values(ascending=False,kind='stable').head(5).index;new=g.S_unique.sort_values(ascending=False,kind='stable').head(5).index
  added=new.difference(old);removed=old.difference(new);contribution=(future[added].sum()-future[removed].sum())/5
  assert np.isclose(contribution,future[new].mean()-future[old].mean())
  swaps.append(dict(**state,overlap=len(new.intersection(old)),replacements=len(added),contribution=contribution,added_return=future[added].mean() if len(added) else np.nan,removed_return=future[removed].mean() if len(removed) else np.nan,added=','.join(added),removed=','.join(removed)))
  for name in ['A20','S','S_unique','M','J_unique']:
   rank=g[name].rank(method='first',pct=True);ic=g[name].corr(future,method='spearman');bic=g.A20.corr(future,method='spearman')
   for k in [1,3,5]:
    chosen=g[name].sort_values(ascending=False,kind='stable').head(k).index;baseline=g.A20.sort_values(ascending=False,kind='stable').head(k).index
    rows.append(dict(**state,score=name,k=k,n=len(g),ic=ic,ic_delta=ic-bic,excess=future[chosen].mean()-pool,delta=future[chosen].mean()-future[baseline].mean()))
   for label,mask in [('bottom',rank<=1/3),('middle',(rank>1/3)&(rank<=2/3)),('top',rank>2/3)]:buckets.append(dict(**state,score=name,bucket=label,n=int(mask.sum()),excess=future[mask].mean()-pool))
 z=pd.DataFrame(rows);b=pd.DataFrame(buckets);sw=pd.DataFrame(swaps);z.to_csv(OUT/'paired_selection.csv',index=False);b.to_csv(OUT/'rank_buckets.csv',index=False);sw.to_csv(OUT/'top5_swaps.csv',index=False);pd.DataFrame(states).to_csv(OUT/'signal_states.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611178);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.groupby('period')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);x=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(x[den>0],[.025,.975]) if len(g)>=12 else [np.nan,np.nan]
 sums=[]
 for (scope,score,k),g in z.groupby(['scope','score','k']):
  conditions=[('all',pd.Series(True,index=g.index)),('breadth_majority',g.breadth>.5),('breadth_minority',g.breadth<=.5),('market_up',g.market20>0),('market_nonup',g.market20<=0),('lowvol',g.lowvol),('highvol',~g.lowvol)]
  for broad in [True,False]:
   for up in [True,False]:conditions.append((f'B{int(broad)}_M{int(up)}',((g.breadth>.5)==broad)&((g.market20>0)==up)))
  for state,mask in conditions:
   v=g[mask]
   for metric in ['ic','ic_delta','excess','delta']:
    lo,hi=ci(v,metric);sums.append(dict(scope=scope,score=score,k=k,state=state,metric=metric,n=len(v),mean=v[metric].mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(sums);summary.to_csv(OUT/'summary.csv',index=False)
 # Explicit high-versus-low state contrast, not two separate significance claims.
 contrasts=[]
 for scope,g in z[z.score.eq('S_unique')&z.k.eq(5)].groupby('scope'):
  for feature,mask in [('breadth',g.breadth>.5),('market',g.market20>0),('vol',~g.lowvol)]:
   for metric in ['ic','delta']:
    def draw(v):
     a=v.groupby('period')[metric].agg(['sum','count']).reindex(calendar,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);return a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1)
    values=draw(g[mask])-draw(g[~mask]);lo,hi=np.quantile(values,[.025,.975]);contrasts.append(dict(scope=scope,state=feature,metric=metric,difference=g[mask][metric].mean()-g[~mask][metric].mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(contrasts).to_csv(OUT/'state_contrasts.csv',index=False)
 bucketrows=[]
 for (scope,score,bucket),g in b.groupby(['scope','score','bucket']):
  lo,hi=ci(g,'excess');bucketrows.append(dict(scope=scope,score=score,bucket=bucket,mean=g.excess.mean(),ci_low=lo,ci_high=hi))
 bs=pd.DataFrame(bucketrows);bs.to_csv(OUT/'bucket_summary.csv',index=False);z.groupby(['scope','score','k','year']).agg(n=('ic','size'),ic=('ic','mean'),excess=('excess','mean'),delta=('delta','mean')).to_csv(OUT/'yearly.csv');sw.groupby('scope').agg(overlap=('overlap','mean'),replacements=('replacements','mean'),contribution=('contribution','mean'),months_changed=('replacements',lambda v:(v>0).sum())).to_csv(OUT/'swap_summary.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
 for j,scope in enumerate(['annual_pool','common10']):
  v=bs[bs.scope.eq(scope)&bs.score.eq('S_unique')].set_index('bucket').reindex(['bottom','middle','top']);axes[0].errorbar(np.arange(3)+j*.1,v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=3,label=scope)
  v=summary[summary.scope.eq(scope)&summary.score.eq('S_unique')&summary.state.eq('all')&summary.metric.eq('delta')].set_index('k').reindex([1,3,5]);axes[1].errorbar(np.arange(3)+j*.1,v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=3,label=scope)
 for ax in axes:ax.axhline(0,color='grey');ax.legend();ax.set_ylabel('每月百分点')
 axes[0].set_xticks(np.arange(3),['低分组','中分组','高分组']);axes[0].set_title('近期独立分量：全排序形态');axes[1].set_xticks(np.arange(3),['前1','前3','前5']);axes[1].set_title('同持仓数，相对A20增量');fig.suptitle('未扣成本的排序诊断，非完整策略');fig.savefig(OUT/'states_selection.png',dpi=150);plt.close(fig)
 lines=['# 近期独立分量：市场状态与前五组合收益','','冻结126/21/5定义，S_unique为近期S扣除当期中期M线性投影；原双代理、年度ETF池、75个月度配对和次月开盘口径不变。', '', '状态均为信号日已知：原窗口广度>50%为多数上涨；沪深300ETF过去20日收益>0为市场上涨；20日波动率不高于信号日前扩展历史中位数为低波。既有广度沿用自然月窗口，不等于20日市场收益窗口。不是优化阈值。', '', '分别报告前1/3/5，相对A20使用相同持仓数；不从中挑最优策略。全体按分量排名分低/中/高三组，百分位边界1/3与2/3。持仓数固定5而年度池从10到27变化，会影响截取比例。', '', '## S_unique前五：事前状态','','| 池 | 状态 | 月数 | IC | 相对A20收益差 | 差值95%区间 |','|---|---|---:|---:|---:|---|']
 for (scope,state),g in summary[summary.score.eq('S_unique')&summary.k.eq(5)].groupby(['scope','state']):
  a=g[g.metric.eq('ic')].iloc[0];v=g[g.metric.eq('delta')].iloc[0];lines.append(f'| {scope} | {state} | {v.n} | {a["mean"]:+.3f} | {v["mean"]:+.2%} | [{v.ci_low:+.2%},{v.ci_high:+.2%}] |')
 lines+=['','## 为何IC不等于前五收益','','IC使用全截面顺序，前五组合只取分数最高的一部分且依赖收益大小。低分组识别改善、排名中段改善或少数极端收益，都可能使IC与前五收益不同。本轮用三分组及前1/3/5敏感性定位，不能仅凭IC证明收益改善。', '', '前五精确分解：新组合−A20组合=(新加入ETF收益和−被移除ETF收益和)/5；共同持仓完全抵消。逐月替换和对账保存在top5_swaps.csv，不将该会计等式解释为因果。', '', '区间按6日历月循环分块5000次；状态差异在state_contrasts.csv直接检验，不以某组显著另一组不显著代替交互检验。多状态、多指标未经全研究路径多重校正，旧样本非新增样本外。分组少于12月区间不报告。', '', '诊断无完整现金账户、成本、整手及仓位，不报告账户夏普/alpha/beta/年化/回撤/换手；正式策略不变。', '', '[图表](states_selection.png) · [完整统计](summary.csv) · [状态差异检验](state_contrasts.csv) · [三分组](bucket_summary.csv) · [前五替换](top5_swaps.csv) · [逐年结果](yearly.csv)']
 (OUT/'近期分量的状态与组合检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=len(sw),selection_rows=len(z),swap_accounting_verified=True,signal_known_states=True,live_changed=False),indent=2));print(summary[summary.score.eq('S_unique')&summary.k.eq(5)&summary.state.isin(['all','breadth_majority','breadth_minority','market_up','market_nonup','lowvol','highvol'])&summary.metric.isin(['ic','delta'])].to_string(index=False));print(bs[bs.score.eq('S_unique')].to_string(index=False));print(pd.read_csv(OUT/'swap_summary.csv').to_string(index=False));print(pd.DataFrame(contrasts).to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
