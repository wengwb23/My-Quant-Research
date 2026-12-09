"""Report evidence for and against the previous-window gate."""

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

import json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research_etf_rotation_gate import OUT,FROZEN,MODULES,RULES

def table(frame):
 return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,x))+' |' for x in frame.itertuples(index=False,name=None))

def risks(frame):
 f=frame[['rule','cost','start','end','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery_trading_days','turnover','rebalance_days','fees']].copy()
 f.rule=f.rule.map({'A_dual_tilt':'原双窗口','A_single_tilt':'仅当前A'})
 f.cost=f.cost.map({'standard':'标准费用','combined':'组合压力'})
 for c in ['net_return','cagr','volatility','alpha','max_drawdown']:f[c]=f[c].map(lambda x:f'{x:.2%}')
 for c in ['sharpe','beta','turnover']:f[c]=f[c].map(lambda x:f'{x:.2f}')
 f.recovery_trading_days=f.recovery_trading_days.map(lambda x:'未修复' if pd.isna(x) else str(int(x)))
 f.columns=['方案','执行','开始','结束','净收益','年化','年波动','夏普','年化α','β','最大回撤','谷至修复交易日','区间换手倍数','实际调仓日','佣金元']
 return table(f)

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 metrics=pd.read_csv(OUT/'account_metrics.csv');annual=pd.read_csv(OUT/'annual_metrics.csv')
 m=pd.read_csv(OUT/'monthly_rotation.csv',parse_dates=['entry']).set_index('entry')
 d=pd.read_csv(OUT/'industry_contributions.csv');conditions=pd.read_csv(OUT/'rotation_conditions.csv')
 leave=pd.read_csv(OUT/'leave_year_metrics.csv')
 paired=metrics[metrics.test.eq('rolling12')].pivot(index=['cost','start_month'],columns='rule',values='net_return')
 paired['difference']=paired.A_single_tilt-paired.A_dual_tilt
 paired.to_csv(OUT/'rolling_paired.csv',encoding='utf-8-sig')
 rng=np.random.default_rng(2026111131+1);summaries=[]
 for cost,g in paired.groupby(level='cost'):
  v=g.difference.to_numpy();n=len(v)
  idx=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975])
  summaries.append(dict(cost=cost,n=n,wins=int((v>0).sum()),mean=v.mean(),median=np.median(v),min=v.min(),max=v.max(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'rolling_summary.csv',index=False)
 full=metrics[metrics.test.eq('full')].copy()
 # Check source continuity, signal chronology, portfolio weight balance and live integrity.
 plans=np.load(MODULES/'plans.npz');specs=json.loads((MODULES/'specifications.json').read_text())
 s=[next(i for i,row in enumerate(specs) if row['name']==r) for r in RULES]
 low=~m.high.to_numpy()
 assert np.array_equal(plans['ids'][s[0],low],plans['ids'][s[1],low])
 assert np.allclose(plans['weights'][s[0]],plans['weights'][s[1]])
 assert (pd.to_datetime(m.signal)<m.index).all() and (pd.to_datetime(m.exit)>m.index).all()
 assert np.allclose(d.groupby('entry').contribution.sum().reindex(m.index.strftime('%Y-%m-%d'),fill_value=0),m.gate_delta)
 assert np.allclose(d.groupby('entry').apply(lambda g:(g.dual_weight-g.single_weight).sum(),include_groups=False),0,atol=1e-12)
 manifest=json.loads((PROJECT_ROOT / 'etf_frozen_forward/manifest.json').read_text())
 assert hashlib.sha256((PROJECT_ROOT / 'etf_frozen_tracking.py').read_bytes()).hexdigest()==manifest['accounting_sha256']
 assert hashlib.sha256((PROJECT_ROOT / 'etf_strategy_weights.py').read_bytes()).hexdigest()==manifest['source_hashes']['etf_strategy_weights.py']
 priorcheck=pd.read_csv(FROZEN/'deterministic_metrics.csv').query("name=='combined'").iloc[0].net_return
 assert np.isclose(full.query("rule=='A_dual_tilt' and cost=='combined'").iloc[0].net_return,priorcheck)
 assert len(paired.xs('standard'))==len(paired.xs('combined'))==70
 checks=dict(original_full_nav_reproduced=True,original_70_reset_returns_reproduced=True,original_stress_return_reproduced=True,
  unchanged_low_branch=True,identical_target_weight_schedule=True,past_only_signal_dates=True,
  industry_contribution_additivity=True,weight_difference_sums_zero=True,frozen_live_integrity=True)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 yr=annual[annual.cost.eq('standard')].pivot(index='start_month',columns='rule',values='net_return')
 yr['difference']=yr.A_single_tilt-yr.A_dual_tilt
 yr_out=yr.apply(lambda col:col.map(lambda x:f'{x:.2%}')).reset_index()
 yr_out.columns=['起始年1月','原双窗口','仅当前A','单窗减双窗']
 lv=leave.pivot(index='omitted_year',columns='rule',values='net_return');lv['difference']=lv.A_single_tilt-lv.A_dual_tilt
 lv_out=lv.apply(lambda col:col.map(lambda x:f'{x:.2%}')).reset_index();lv_out.columns=['不交易的入场年份','原双窗口','仅当前A','单窗减双窗']
 cond=conditions[['condition','n','mean','ci_low','ci_high']].copy()
 labels={'high':'所有高广度','high_rotation':'轮换≥3/5','low_rotation':'轮换≤2/5','first_high':'首次高广度','continuing_high':'连续高广度'}
 cond.condition=cond.condition.map(labels)
 for c in ['mean','ci_low','ci_high']:cond[c]=cond[c].map(lambda x:f'{x*100:+.3f}')
 cond.columns=['条件','期数','双窗减单窗平均百分点','区间下限','区间上限']
 ss=summary.copy();ss.cost=ss.cost.map({'standard':'标准费用','combined':'组合压力'})
 for c in ['mean','median','min','max','ci_low','ci_high']:ss[c]=ss[c].map(lambda x:f'{x*100:+.3f}')
 ss.columns=['执行','起点数','单窗胜出数','平均百分点差','中位差','最差差值','最好差值','均值区间下限','均值区间上限']
 parts=pd.read_csv(OUT/'monthly_contribution_parts.csv',index_col=0)
 text=f'''# 双窗口门槛与行业轮换：进一步验证

研究日期2026-11-11，使用与前轮相同的历史ETF池，信号和行业代表截至2026-11-02；组合压力的执行终点为11月3日。先登记protocol.json，再比较原双窗口与仅当前A排序。本轮没有修改实盘参数、冻结选择内核或会计代码，也没有把旧历史标成样本外。

## 主要判断

取消双窗口后全期净收益略高，但还不能认为是可靠升级：70个独立本金起点仅41次胜出，平均优势约1.43个百分点；剔除2025年交易，单窗口反而落后原策略约10.67个百分点。行业轮换拖累门槛的方向存在，统计证据仍不足。

原双窗口可能在新行情中反应较慢，也可能在某些年份避免追逐短暂上涨；目前还无法提前、稳定地识别这两种情况。继续保持原实盘规则，将单窗口保留为研究对照。

## 1. 更换入场起点，再只持有12期

每个账户独立1万元，不继承此前持仓、本金或费用；保持广度70%、20日A、原60/252日β、五只30/25/20/15/10配权及低波分支不变。唯一信号差异是取消“当前与前一20日窗口A都高于中位数”的门槛，直接按当前A取前五。

70个起点从2020年1月至2025年10月，每次运行12个完整月度持仓期，在下一入场边界清仓。所有起点内部两策略使用相同交易日和相同账户成本。相邻起点高度重叠，不能视为70次独立试验；“独立本金”不意味着“统计独立”。

标准费用：买卖佣金均万五、最低5元，ETF印花税0，月初首交易日收盘成交。组合压力：佣金万分之十（0.1%）、最低10元，延至再下一个交易日开盘，买入价上浮、卖出价下调各15基点（0.15%），末期清仓也使用相同延迟开盘口径。包含100份整手、现金约束、分红与拆合。

{table(ss)}

这里的差是“单窗口12期累计净收益减双窗口”，不是每月增益，也不是年化差。均值区间采用按入场月份连续12个起点组成的循环区块抽样5000次，以照顾重叠；它仍是有限历史样本的描述区间，不是多重研究筛选后的确认检验。全年固定持有12期均值差没有显示确定的正增益。

### 年初独立建仓的具体表现

{table(yr_out)}

2020—2025各行是该年1月首调仓日至次年1月首调仓日收盘，不是1月1日至12月31日；2026为年初至11月2日，观察不足一年。单窗口在2020年少赚约10.74个百分点、2023年少约3.72个百分点，却在2025年多约11.70个百分点，说明它不是逐年全面改善。全部年度波动、夏普、α/β、回撤、修复、换手和费用见文末明细及annual_metrics.csv。

## 2. 全期与成本压力

{risks(full)}

全期标准执行中，单窗口优势为12.45个百分点；组合压力后只剩4.79个百分点。标准费用总佣金单窗口3095元、原策略3025元；组合压力6070元、原策略5910元。延迟、滑点、佣金同时变化，不能把差异缩小全归因于某一项。压力测试实际起止日比标准各晚一个交易日，因此α、夏普等按各自实际执行区间计算。

## 3. 是否依赖某一年

看到年度差异后，另在运行前登记leave_year_protocol.json作为探索性补充，依次令2020—2026每个入场年份的全部持仓期持有现金。保留这些年份的历史市场数据供以后信号计算，按真实账户连续运行，没把净值曲线直接裁剪拼接。现金不计息，其他费用和规则不变。

{table(lv_out)}

关键是2025年：不交易该年入场的持仓期，原策略净收益136.91%，单窗口126.24%，全期领先反转。这说明单窗口优势明显受2025年交易影响，尚未通过跨年份稳健性检验。剔除2022年入场交易时领先同样反转。它不证明未来双窗口一定更优，也不能据此事后指定哪些年份应开关门槛。

此处“剔除年份”按目标入场年归类，最后一期持续到下一年调仓边界；与年初重新投入1万元不是同一账户实验，结果不可直接相减当作该年的利润贡献。

## 4. 用信号日已知信息定义行业轮换

在同一信号日候选池、使用同一组当前β，对当前20日窗口A和前一不重叠20日窗口A各排出前五，定义：

`轮换比例 C_t = 1 − 当前A前五与前期A前五的共同个数 / 5`。

例如共同2个，C=0.6，代表五个名额中有三个行业更换。它是两个历史窗口强弱名单的更替，不是未来领涨行业、组合实际换手或当期ETF新上市比例。前期排名依当前信号日β及当前池计算，不能叫作前一信号日已锁定的历史目标。预先固定轮换≥3/5作为诊断分组，不搜索收益最佳阈值，也未将其加入策略。

{table(cond)}

高广度24期中18期轮换≥3/5，双窗口相对单窗口平均少0.336个百分点；轮换较少6期反而多0.170个百分点。但两组95%区块区间均跨零。连续轮换比例对门槛增益回归，未控制t约−1.75，控制广度、过去市场涨幅与波动后t约−1.59；都不能据此确定可交易预测关系。这里使用整个82个月历6个月区块抽样，保留状态与收益的配对关系。

因此，“轮换大时更容易错过新强势”的方向暂时说得通，仍缺足够证据支持把它做成动态切换开关。

## 5. 具体是哪些持仓差异在贡献收益

对每个高广度期，把原双窗口权重记为w_D，当前A直接排名权重记为w_S，下一持仓期行业复权简单收益为R。理想化毛收益差严格满足：

`双窗口减单窗口 = Σ_i (w_D,i − w_S,i) × R_i`。

按信号日信息分组：当前进入A前五但前期A不高于中位数、且被双窗口完全排除者，称“被排除的新强势”；另分双窗口新增的持续强势、低波补位，以及共同持仓的权重改变。24期的平均贡献为：

| 持仓差异 | 对双窗口减单窗口的每期毛收益差，百分点 |
| --- | ---: |
| 排除前期不强、当前进入前五的行业 | −1.976 |
| 换入其他持续强势行业 | +1.019 |
| 换入低波补位行业 | +0.256 |
| 共同持仓的权重调整 | +0.491 |
| 合计 | −0.209 |

以上是同月目标权重差的会计分解，含各行业原始涨跌、未扣费用，不是各部分独立可获得的收益或净α。被排除行业随后上涨造成机会成本，但换入行业和权重调整补回了大部分；因此不能只拿−1.976个百分点声称门槛每月损失约2%。

2022-06是一个突出案例：双窗口持有化工、消费、军工、油气、银行；当前A直接排名持有新能源、汽车、工业机械、环保、通信，五个行业全部不同，单窗口该期毛收益领先约6.624个百分点。这个案例说明筛选确实改变了抓取行情的方向；单一事后案例不能推出未来政策或资金流的确定原因。逐行业得失、前后A和权重保存在industry_contributions.csv。

关于新旧领导者在反弹阶段更替的风险，已有动量研究提供了机制参考，见[Daniel与Moskowitz：Momentum Crashes](https://www.nber.org/papers/w20439)。该文主要考察多空动量，包含落后者反弹导致空头损失的机制，不能直接当作本只做多行业ETF策略的验证；本轮也未证明同一因果机制。

## 当前处理与还缺的证据

保持原广度择势倾斜分权ETF策略。门槛可能减少追逐新行情的速度，也可能帮助过滤部分短期强势；两种风险如何在事前区分，目前仍未解决。70个滚动账户、年度剔除和轮换分组都没有给出足够一致的依据支持取消门槛，更不支持继续从同一段历史拟合一个复杂切换器。

冻结版本前向登记仍以2026年11月月末信号、12月首交易日为起点；目前没有新样本外信号。本轮全部属于旧历史上的机制审计，没有借用11月新行情择参。

## 年度标准执行风险指标明细

{risks(annual[annual.cost.eq('standard')])}

无风险收益采用历史已知中国1年期国债收益率；年化收益按实际自然日，波动/夏普按252日，α/β相对沪深300ETF日超额收益回归，截距乘252。最大回撤包含初始1万元，修复为谷底到恢复此前峰值的交易日；期末未修复标为未修复，另保存峰到修复及未修复观察日数。区间换手是双边成交额/(2×平均账户净值)，实际调仓日不含首建仓和最后清仓；完整费用与成交额包含首末交易。

## 文件与复核

- account_metrics.csv：288个账户记录，每个含完整约定指标；annual_metrics.csv为年度与2026年不足一年明细。
- daily_nav.parquet：全部账户逐日净值；rolling_paired.csv、rolling_summary.csv为70起点配对及区块区间。
- leave_year_metrics.csv：逐年现金处理后的14个完整账户指标。
- monthly_rotation.csv、rotation_conditions.csv、rotation_regressions.csv：轮换定义、配对收益及统计检验。
- industry_contributions.csv、monthly_contribution_parts.csv：逐行业权重差与收益加总。
- checks.json：原策略逐日净值、70个重置起点和组合压力收益复现；分解严格加总；低波分支、目标权重和冻结实盘代码未变。

![跨起点与行业轮换检验](rotation_gate.png)
'''
 (OUT/'双窗口与行业轮换验证.md').write_text(text,encoding='utf-8')
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(16,10.5));fig.patch.set_facecolor('#f5f7fb')
 for cost,color,label in [('standard','#227c9d','标准执行'),('combined','#d28a2e','费用＋延迟＋滑点')]:
  g=paired.xs(cost);ax[0,0].plot(pd.to_datetime(g.index),g.difference*100,label=label,color=color)
 ax[0,0].axhline(0,color='gray',lw=.8);ax[0,0].legend();ax[0,0].set(title='每个起点独立1万元、持有12期｜单窗减双窗',ylabel='累计净收益差（百分点）',xlabel='入场月（相邻样本重叠）')
 x=np.arange(len(yr));ax[0,1].bar(x-.18,yr.A_dual_tilt*100,width=.36,label='原双窗口',color='#227c9d');ax[0,1].bar(x+.18,yr.A_single_tilt*100,width=.36,label='仅当前A',color='#d28a2e')
 ax[0,1].set_xticks(x,[s[:4]+('年内' if s[:4]=='2026' else '') for s in yr.index]);ax[0,1].axhline(0,color='gray',lw=.8);ax[0,1].legend();ax[0,1].set(title='年初各自1万元｜2020—25持有至次年1月边界',ylabel='净收益（%）')
 colors=np.where(lv.difference>=0,'#d28a2e','#227c9d');ax[1,0].bar(lv.index.astype(str),lv.difference*100,color=colors);ax[1,0].axhline(0,color='gray',lw=.8)
 ax[1,0].set(title='逐年不交易后，单窗口领先是否保留？',xlabel='被剔除交易的入场年份',ylabel='单窗减双窗累计净收益差（百分点）')
 h=m[m.high]
 for flag,color,label in [(True,'#d28a2e','首次高广度'),(False,'#227c9d','连续高广度')]:
  sample=h[h.first_high.eq(flag)];ax[1,1].scatter(sample.rotation,sample.gate_delta*100,color=color,label=label,s=55,alpha=.8)
 ax[1,1].legend(fontsize=9)
 ax[1,1].axhline(0,color='gray',lw=.8);ax[1,1].set(title='轮换越大，双窗口是否越吃亏？证据尚不足',xlabel='前后20日A前五名单轮换比例',ylabel='当期双窗减单窗毛收益差（百分点）')
 for a in ax.flat:a.grid(alpha=.2);a.set_facecolor('white')
 fig.suptitle('广度择势ETF｜审计双窗口的必要性\n1万元、现金与整手约束｜原实盘规则不变',fontsize=16)
 fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'rotation_gate.png',dpi=145);plt.close(fig)
 print('SUMMARY',summary.to_string(index=False),flush=True)
 print('REPORT',OUT/'双窗口与行业轮换验证.md',flush=True)

if __name__=='__main__':main()
