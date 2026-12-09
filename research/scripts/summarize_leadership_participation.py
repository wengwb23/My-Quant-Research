"""Audit, visualize and document the fixed leadership/participation study."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_leadership_participation import OUT,hashes
from research_etf_frozen_validation import context
from research_limitup_flow_history import read_members

def main():
 m=pd.read_csv(OUT/'monthly.csv',parse_dates=['signal','entry','exit']);z=pd.read_parquet(OUT/'panel.parquet')
 reg=pd.read_csv(OUT/'stability_regressions.csv');s=pd.read_csv(OUT/'participation_summary.csv');cells=pd.read_csv(OUT/'descriptive_cells.csv')
 base,groups,px,_=context()
 # Independent reconstruction of one observation per year, using numpy ranks.
 for year,g in m.groupby(m.entry.dt.year):
  r=g.iloc[len(g)//2];j=int(np.flatnonzero(base.entry.eq(r.entry))[0]);codes=groups[j].index.to_numpy();t=px.index.get_loc(r.signal)
  recent=(px.iloc[t][codes]/px.iloc[t-20][codes]-1).to_numpy();prior=(px.iloc[t-20][codes]/px.iloc[t-40][codes]-1).to_numpy()
  a=set(codes[np.argsort(-recent,kind='stable')[:5]]);b=set(codes[np.argsort(-prior,kind='stable')[:5]])
  assert np.isclose(len(a&b)/5,r.retention)
  gg=groups[j];A=recent-gg.beta_market.to_numpy()*r.market20-gg.beta_size.to_numpy()*r.size20
  chosen=codes[np.argsort(-A,kind='stable')[:5]];low=gg.sort_values(['vol20','code']).head(5).index
  future=px.loc[r.exit]/px.loc[r.entry]-1
  assert np.isclose(future[chosen].mean()-future[low].mean(),r.a_minus_low)
 # Reconstruct bank stock participation by multiplying price relatives (not log sums).
 row=z[(z.category=='bank')&z.participation.notna()&z.entry.dt.year.eq(2022)].iloc[0]
 days=sorted(p.stem for p in (ROOT/'data/limitup_flow/daily').glob('*.parquet') if p.stem<=row.signal.strftime('%Y%m%d'))[-20:]
 relatives=[]
 for day in days:
  q=pd.read_parquet(ROOT/f'data/limitup_flow/daily/{day}.parquet').set_index('ts_code')
  relatives.append((q.close/q.pre_close).rename(day))
 rr=pd.concat(relatives,axis=1).prod(axis=1,min_count=20)-1
 members=read_members();mem=members[members.start.lt(row.signal)&(members.end.isna()|members.end.gt(row.signal))]
 bad=mem.groupby('ts_code').l1_code.nunique(dropna=False).gt(1)
 mem=mem[~mem.ts_code.isin(bad[bad].index)].sort_values('start').drop_duplicates('ts_code',keep='last')
 valid=rr.reindex(mem[mem.l1_code.eq(row.l1)].ts_code).dropna()
 assert len(valid)==row.stocks and np.isclose(valid.gt(0).mean(),row.participation)
 # Coverage restriction is a data-quality sensitivity, not another trading threshold.
 sensitivity=[]
 for scope,zz in [('all_mapped',z),('coverage_ge90',z[z.coverage.ge(.9)])]:
  for entry,g in zz.dropna(subset=['participation']).groupby('entry'):
   if len(g)<8:continue
   hi=g[g.participation>g.participation.median()];lo=g[g.participation<=g.participation.median()]
   if min(len(hi),len(lo))<4:continue
   sensitivity.append(dict(scope=scope,entry=entry,diff=hi.A.corr(hi.future,method='spearman')-lo.A.corr(lo.future,method='spearman')))
 sen=pd.DataFrame(sensitivity);sen.to_csv(OUT/'coverage_sensitivity_monthly.csv',index=False)
 # Same six-month calendar-block interval; do not turn sparse correlations into independent stock tests.
 rng=np.random.default_rng(202611151);n=len(m)
 ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 sr=[]
 for scope,g in sen.groupby('scope'):
  v=g.set_index('entry')['diff'].reindex(m.entry).to_numpy();den=np.isfinite(v)[ix].sum(1);boot=np.nan_to_num(v)[ix].sum(1)/np.maximum(den,1);lo,hi=np.quantile(boot[den>0],[.025,.975])
  sr.append(dict(scope=scope,months=len(g),mean=g['diff'].mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(sr).to_csv(OUT/'coverage_sensitivity.csv',index=False)
 checks=json.loads((OUT/'checks.json').read_text());checks.update(independent_yearly_ETF_checks=True,independent_stock_price_product_check=True)
 assert hashes()==json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['live_before']
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
 axes[0].scatter(m.retention,m.a_minus_low*100,c=m.breadth,cmap='viridis',vmin=0,vmax=1,alpha=.8)
 axes[0].axhline(0,color='grey',lw=1);axes[0].set(xlabel='两段20日窗口的前五行业重合比例',ylabel='下一期A前五减低波前五（百分点）',title='名单稳定 ≠ 后续优势明确')
 for i,r in cells.iterrows():
  axes[1].errorbar(i,r['mean']*100,yerr=[[max(0,(r['mean']-r.ci_low)*100)],[max(0,(r.ci_high-r['mean'])*100)]],fmt='o',capsize=5)
 axes[1].set_xticks(range(4),['低广度\n重合≤2','低广度\n重合≥3','高广度\n重合≤2','高广度\n重合≥3']);axes[1].axhline(0,color='grey',lw=1);axes[1].set(title='分组仅作描述，不新增交易规则',ylabel='A前五减低波前五（百分点）')
 ss=s[(s.metric=='A_IC_diff')&s.scope.isin(['all','2020_2022','2023_2026'])].reset_index(drop=True)
 for i,r in ss.iterrows():axes[2].errorbar(i,r['mean'],yerr=[[r['mean']-r.ci_low],[r.ci_high-r['mean']]],fmt='o',capsize=5)
 axes[2].set_xticks(range(3),['全样本','2020—2022','2023—2026']);axes[2].axhline(0,color='grey',lw=1);axes[2].set(title='行业内共同上涨没有稳定增强A',ylabel='高参与组减低参与组的排名相关系数')
 fig.suptitle('领导者持续性与行业内部参与度｜2020—2026年历史诊断\n误差线为95%区块区间；毛收益与相关性，不是可执行净收益',fontsize=14)
 fig.savefig(OUT/'leadership_participation.png',dpi=150);plt.close(fig)
 lines=['# 领涨稳定与行业内部参与：第一轮机制验证','','研究日期：2026-11-15。原ETF策略、看板和执行配置不变。',
 '','## 先纠正研究回顾','',
 '前一条回顾把统一模块拆解说成尚待完成，不够准确。2026-11-11已在《收益模块与市场状态研究》中完成A、双窗口、倾斜的交叉拆解与Shapley分摊。本轮补的是这些收益与领导者更替、行业内部参与之间的关系，不重复把已经做过的拆解列为新成果。',
 '','## 固定问题与公式','',
 r'在每个原策略月末信号日t，使用当时同一可投资ETF行业池I_t，计算R_{i,t}^{20}=P_{i,t}/P_{i,t-20}-1，以及前一不重叠窗口R_{i,t-20}^{20}=P_{i,t-20}/P_{i,t-40}-1。两段均在I_t内按收益排序，各取前五行业集合L_t和L_t^-。',
 '',r'领导者稳定度S_t=|L_t∩L_t^-|/5。它只用信号日前数据。这里的前一窗口是在当期池回算，不是上一月实际历史池持仓名单；这样避免ETF代表切换机械制造行业更替。',
 '',r'主检验目标Y_t=mean_{i∈Top5(A_t)}(P_{i,exit}/P_{i,entry}-1)−mean_{i∈Low5(vol20)}(P_{i,exit}/P_{i,entry}-1)。entry和exit沿用原样本月初收盘时点。主检验对两侧均配，以隔离选行业，不是要改当前倾斜配权。另核对原高广度分支的双窗筛选及30/25/20/15/10配权。',
 '',r'连续回归Y_t=c+γS_t+δB_t+controls_t+ε_t；次级控制为沪深300前20日收益、500−300收益差和300前20日波动。报告HAC(3)区间，γ的单位是稳定度从0到1对应的月收益差。未搜索稳定度交易阈值。',
 '',r'行业内部参与度Q_{j,t}=Σ_{k∈H_{j,t}}1(R_{k,t}^{20}>0)/|H_{j,t}|。股票20日收益由每天close/pre_close连乘，要求20天报价完整；H使用当时历史行业归属，每行业至少20只有效股票。行业进出边界用start<t、end>t，冲突归属排除。',
 '',r'每月将可映射行业按Q的当月中位数分为高、低组，各至少4个行业，分别算Spearman(A,下一期ETF收益)。主描述量ΔIC_t=IC_high−IC_low，每月等权。IC是排序相关性，不是收益率。中位数只为固定描述，不是新交易门槛。',
 '','## 数据范围与局限','',
 f'ETF82个完整月度持仓期，2020-01-02至2026-11-02。股票资料从2020开始，首月缺前20日报价，因此参与度配对不是82期全覆盖；最终80期满足相关性分组要求。共{checks["matched_rows"]}/{checks["total_rows"]}个ETF行业月匹配18类行业代理。映射写在protocol.json；半导体、消费、清洁能源等边界不明确类别没有强行映射。',
 '',f'股票历史归属内有效报价覆盖平均{checks["coverage_mean"]:.1%}，最低{checks["coverage_min"]:.1%}。这是历史行业分类代理，不是ETF真实历史成分股；历史档案也可能修订。电子、医药、机械等宽类与ETF指数边界不同，不能把Q当作ETF精确成分广度。',
 '', '股票样本未另行剔除所有ST及不同涨跌幅板块；本轮描述行业参与面，不声称股票池可执行。每天pre_close口径也不等同于含分红的完整总回报。两个20日窗固定继承原研究，不意味着它们是理论最优期限。',
 '','## 结果一：领导者稳定，没有明确的增量解释力','','| 对照 | 控制 | 稳定度0→1的收益差系数 | 95%区间 |','|---|---|---:|---|']
 for r in reg.itertuples():lines.append(f'| {r.target} | {r.controls} | {r.coefficient*100:+.3f}个百分点 | [{r.ci_low*100:+.3f},{r.ci_high*100:+.3f}] |')
 lines+=['','全部区间跨零。控制广度和市场变量后，主目标系数约−1.575个百分点；稳定度每增加0.2（多重合一个行业），对应点估计约−0.315个百分点，但区间约[−1.632,+1.002]个百分点，不能认定正或负预测力。',
 '','### 分组描述','','| 状态 | 重合≥3 | 期数 | 下一期A前五减低波前五 | 95%区间 |','|---|---|---:|---:|---|']
 for r in cells.itertuples():lines.append(f'| {"高广度" if r.high_breadth else "低广度"} | {r.retained_at_least3} | {r.months} | {r.mean*100:+.3f}个百分点 | [{r.ci_low*100:+.3f},{r.ci_high*100:+.3f}] |')
 lines+=['','高广度且名单更换较多的17期，追强比低波平均好3.420个百分点；稳定组仅7期、平均1.280个百分点。这不能证明新领涨者优于旧领涨者：两组并非随机分配，且这里未证明组间差异。至少不支持直接增加“必须保留旧领涨行业”的门槛。',
 '','## 结果二：共同上涨更多，没有稳定增强A','','| 阶段 | 期数 | 高参与减低参与的A排名相关性 | 95%区间 |','|---|---:|---:|---|']
 for r in ss.itertuples():lines.append(f'| {r.scope} | {r.months} | {r.mean:+.4f} | [{r.ci_low:+.4f},{r.ci_high:+.4f}] |')
 lines+=['','全样本差约−0.006，前段正、后段负，区间全部跨零。参与度本身与下一期收益的月均排名相关性约−0.031，区间[−0.098,+0.035]。这些是条件相关性，尚未剥离A、原始动量、波动之间的全部交互，不能称为独立因果检验。',
 '','### 报价覆盖敏感性','','| 样本 | 期数 | ΔIC | 95%区间 |','|---|---:|---:|---|']
 for r in sr:lines.append(f'| {r["scope"]} | {r["months"]} | {r["mean"]:+.4f} | [{r["ci_low"]:+.4f},{r["ci_high"]:+.4f}] |')
 lines+=['','覆盖≥90%是看见覆盖缺口后补做的数据质量敏感性，不属于预登记主检验。全年和逐年结果完整保存于participation_summary.csv；逐年只有10—12期，部分单项区间不跨零不能跳过多重探索和方向不一致的问题。',
 '','## 本轮该如何理解','',
 '现有证据不支持把“旧领导者稳定”或“更多同业已上涨”直接变成额外买入确认。它们更像已经发生的价格结构，并不自动代表下一阶段仍有新增买盘。观察到的共振和可交易的持续性，是两层问题。',
 '', '这没有证明资金驱动机制不存在，也没有证明领导者稳定没有任何作用。18类映射、月频观察、82期样本及线性模型都有限制；更短周期的轮换会被月频掩盖。下一步若研究需求持续性，应引入价格以外、具有历史发布时间的盈利预期或产业事件，并先核对已经完成的盈利预期研究，避免改名重复试验。',
 '', '这轮没有产生可执行新组合，不提供伪造的净收益、夏普、α、回撤或换手指标。若形成冻结交易规则，再按统一账户、佣金和无风险利率口径回测。全部历史已被反复探索，不作为真正样本外；区块区间不包含整个研究路径的选择偏差。',
 '', '原始ETF每年抽一月独立复算稳定度及目标收益差，股票银行行业用价格比直接连乘独立复核参与度，均通过。实盘文件哈希保持一致。',
 '', '[研究图表](leadership_participation.png) · [固定口径](protocol.json) · [核验记录](checks.json)']
 (OUT/'验证结论.md').write_text('\n'.join(lines),encoding='utf-8')
 print(pd.DataFrame(sr).to_string(index=False));print('AUDIT PASSED')

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
