"""Economically named candidate coordinates, before return optimization."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_economic_coordinates_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(anchors='Same30%financialcoverage eligibleETFsubpool from priorstudy, >=6. M=ones/sqrt(N). P=centered actual20dayreturns normalized. F=centered issuer improvement breadthE normalized. Names describe observed traits, NOT true macro mechanisms.',geometry='Primary GramSchmidt M->P->F; reverseM->F->P sensitivity. Raw P/F correlation reported. Economic anchors not initially independent. Zero directions excluded, not fill.',comparison='Past252daily complete>=200mean; frozen anchors and covariancePCA estimated by signal. Nextmonth close-to-close returns projected into basis for reconstruction, NOT prediction or executable profits. Compare all on samepool/date.',limitations='Selectedissuer sample and vintage issues remain; no marketwide claim. Retrospective repeatedhistory, no live edit. Equalindustry representation not marketcap wealth accounting.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_E_expanded_results/research_panel.parquet');p=p[p.threshold.eq(.3)];raw=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();ret=px.pct_change(fill_method=None);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['entry','exit']);rows=[];positions=[];loadings=[];corr=[];allocations=[];audits=[];daily_coordinates=[]
 def unit(v):return v/np.linalg.norm(v)
 def orth(x):
  out=[]
  for j in range(x.shape[1]):
   v=x[:,j].copy()
   for q in out:v-=q*(q@v)
   if np.linalg.norm(v)<1e-10:return None
   out.append(unit(v))
  return np.column_stack(out)
 for (scope,period),g in p.groupby(['scope','period']):
  g=g.set_index('code').sort_index();codes=g.index;signal=g.signal.iloc[0];t=px.index.get_loc(signal);q=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0];train=ret.iloc[max(0,t-251):t+1][codes].dropna();test=ret.loc[q.entry:q.exit,codes].dropna()
  if len(train)<200 or len(test)<5:audits.append(dict(scope=scope,period=period,status='insufficient_daily'));continue
  m=unit(np.ones(len(g)));r=(px.iloc[t][codes]/px.iloc[t-20][codes]-1).to_numpy();pr=r-r.mean();fund=g.evidence.to_numpy()-g.evidence.mean()
  if min(np.linalg.norm(pr),np.linalg.norm(fund))<1e-10:audits.append(dict(scope=scope,period=period,status='zero_anchor'));continue
  pr=unit(pr);fund=unit(fund);rawanchors=np.column_stack([m,pr,fund]);v=orth(rawanchors);reverse=orth(np.column_stack([m,fund,pr]))
  if v is None or reverse is None:audits.append(dict(scope=scope,period=period,status='collinear_anchors'));continue
  assert np.allclose(v.T@v,np.eye(3));assert np.allclose(v@v.T,reverse@reverse.T)
  x=(train-train.mean()).to_numpy();y=(test-train.mean()).to_numpy();_,sing,vh=np.linalg.svd(x,full_matrices=False);pc=vh.T
  def recon(data,basis):return np.square(data@basis).sum()/np.square(data).sum()
  corr.append(dict(scope=scope,period=period,price_E_cosine=float(pr@fund),independent_E_length=float(np.linalg.norm(fund-pr*(pr@fund))),n=len(g)))
  subsets={'common':m[:,None],'common_price':v[:,:2],'common_E':reverse[:,:2],'common_price_E':v,'PCA1':pc[:,:1],'PCA3':pc[:,:3]}
  value={}
  for name,basis in subsets.items():
   value[name]=recon(y,basis);rows.append(dict(scope=scope,period=period,year=int(period[:4]),basis=name,n=len(g),train_fraction=recon(x,basis),future_fraction=value[name],train_days=len(train),test_days=len(test)))
  conditional_random=(1-value['common_price'])/(len(g)-2)
  for date,rr in test.iterrows():daily_coordinates.append(dict(scope=scope,period=period,date=date,common_mean=rr.mean(),price_spread=float(rr.to_numpy()@pr/pr[pr>0].sum()),E_raw_spread=float(rr.to_numpy()@fund/fund[fund>0].sum()),E_unique_spread=float(rr.to_numpy()@v[:,2]/v[v[:,2]>0,2].sum())))
  pe=.5*(value['common_price']-value['common']+value['common_price_E']-value['common_E']);fe=.5*(value['common_E']-value['common']+value['common_price_E']-value['common_price']);assert np.isclose(pe+fe,value['common_price_E']-value['common']);allocations.append(dict(scope=scope,period=period,price_increment=pe,E_increment=fe,total_increment=pe+fe,E_after_price=value['common_price_E']-value['common_price'],random_after_price_expectation=conditional_random))
  for name in ['A20','S_unique']:
   a=g[name].to_numpy();a=a-a.mean();coords=v.T@a;energy=np.square(coords)/np.square(a).sum();positions.append(dict(scope=scope,period=period,score=name,common_energy=energy[0],price_energy=energy[1],E_unique_energy=energy[2],remaining_energy=1-energy.sum()))
  for j,name in enumerate(['common','price_after_common','E_after_common_price']):
   for i,code in enumerate(codes):loadings.append(dict(scope=scope,period=period,signal=signal,axis=name,code=code,category=g.loc[code,'category'],raw_price_loading=pr[i],raw_E_loading=fund[i],orthogonal_loading=v[i,j]))
  audits.append(dict(scope=scope,period=period,status='ok',signal=signal,training_last=train.index.max(),test_first=test.index.min(),test_last=test.index.max(),n=len(g)))
 pd.DataFrame(daily_coordinates).to_csv(OUT/'realized_daily_coordinates.csv',index=False)
 z=pd.DataFrame(rows);a=pd.DataFrame(allocations);pos=pd.DataFrame(positions);co=pd.DataFrame(corr);ld=pd.DataFrame(loadings)
 for name,d in [('reconstruction',z),('increment_allocation',a),('A_positions',pos),('anchor_relations',co),('axis_loadings',ld),('audit',pd.DataFrame(audits))]:d.to_csv(OUT/(name+'.csv'),index=False)
 s=z.groupby(['scope','basis']).agg(months=('period','size'),mean_ETFs=('n','mean'),train_fraction=('train_fraction','mean'),future_fraction=('future_fraction','mean'));s.to_csv(OUT/'summary.csv');ps=pos.groupby(['scope','score'])[['common_energy','price_energy','E_unique_energy','remaining_energy']].mean();ps.to_csv(OUT/'A_position_summary.csv');a.groupby('scope')[['price_increment','E_increment','total_increment','E_after_price','random_after_price_expectation']].mean().to_csv(OUT/'increment_summary.csv');co.groupby('scope')[['price_E_cosine','independent_E_length']].mean().to_csv(OUT/'anchor_summary.csv');z.groupby(['scope','basis','year']).future_fraction.mean().to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False;fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
 names=['common','common_price','common_E','common_price_E','PCA3']
 for j,scope in enumerate(['annual_pool','common10']):
  v=s.loc[scope].reindex(names);axes[0].plot(np.arange(5),v.future_fraction,marker='o',label=scope)
 axes[0].set_xticks(np.arange(5),['共同','共同+领涨','共同+E','共同+领涨+E','PCA前三'],rotation=15);axes[0].set_ylabel('随后行情重构比例');axes[0].legend()
 v=ps.loc['annual_pool'].loc[['A20','S_unique']];bottom=np.zeros(2)
 for name in v.columns:axes[1].bar(['A20','近期独立分量'],v[name],bottom=bottom,label=name);bottom+=v[name].to_numpy()
 axes[1].legend(fontsize=8);axes[1].set_ylabel('分数截面几何能量占比');fig.suptitle('候选经济坐标｜只描述变化，不预测收益');fig.savefig(OUT/'economic_coordinates.png',dpi=150);plt.close(fig)
 lines=['# 有含义的市场坐标系：第一版','','先固定含义，再检验描述能力。本轮仅用30%财务覆盖、至少6只ETF的既有映射行业子池，不宣称覆盖全A股。', '', '## 三个候选方向','','M=1/√N，表示各行业同方向变动。P=(R20−行业均值)/||R20−均值||，表示当前近期强势行业相对弱势行业的分化。F=(E−行业均值)/||E−均值||，表示已披露同比改善覆盖较高行业相对较低行业的分化。E不是超预期、绝对盈利或质量因子。P/F系数是当期行业方向，不是未来收益。', '', '原始P/F可能重叠。主顺序M→P→F，先保留共同方向和近期领涨，再取F中不重复部分；另以M→F→P检查，三个方向组成的完整空间相同，单轴含义会变。不是唯一或永久经济基。方向符号由原始定义固定，持仓不是按这些载荷交易。', '', '## 同池描述能力','','截至信号日前252行完整日收益，至少200条。P/F仅用当前已知特征；PCA用同一训练样本，未来投影均使用同期真实收益和训练均值，指标为平方重构比例，不是可预测收益R²。', '', s.to_string(),'','## A的几何位置','',ps.to_string(),'','该能量占比用A减截面均值后投影，主顺序M→P→F。表示分数向量与定义方向重叠，不是A收益归因。P来自同一近期价格，与A天然相关，不能将重叠当作独立证据。', '', '新增E方向对重构比例的贡献取先加/后加的平均，保存increment_summary.csv；只是方向组合的数学分摊，不代表盈利驱动了该比例的收益。PCA取最大历史方差而经济轴取固定含义，两者用途不同。', '', '有限样本、财务修订、行业代理和报告期混合限制仍在；同池比较不能消除选择偏差。旧历史探索，没有新增独立样本外，也未做统计置信区间，不凭描述差异作显著性结论。无完整账户交易和成本，不报告账户收益风险指标，实盘不变。', '', '[图表](economic_coordinates.png) · [三轴载荷](axis_loadings.csv) · [逐年重构](yearly.csv) · [A位置](A_position_summary.csv) · [轴重叠](anchor_summary.csv)']
 lines+=['','## 同维随机参照与实际坐标','','固定M/P后，从其正交补空间随机选一单位方向，新增重构比例的条件期望=(1−M/P重构比例)/(N−2)。它是数学参考，不是显著性检验；E应与同维基准比较，不能仅凭新增解释比例为正认定有独立价值。明细见increment_allocation.csv。','',a.groupby('scope')[['E_after_price','random_after_price_expectation']].mean().to_string(),'','realized_daily_coordinates.csv保存冻结月末方向下随后日行情的实际坐标。共同轴用行业均值，其他轴正权重总和归一到1、负权重和为−1，是可解释的同日多空收益差，不代表实际交易或预测。中心化A与完全等权共同轴的重叠为0是定义结果，不证明无市场风险。']
 (OUT/'有含义的市场坐标系.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=len(pos)//2,orthogonal_bases_verified=True,reverse_order_subspace_same=True,increment_allocation_adds_up=True,no_live_change=True),indent=2));print(s.to_string());print(ps.to_string());print(a.groupby('scope')[['price_increment','E_increment']].mean().to_string());print(co.groupby('scope').price_E_cosine.mean().to_string())

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
