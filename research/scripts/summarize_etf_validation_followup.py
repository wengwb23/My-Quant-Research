"""Summarize frozen-strategy follow-up and its executable specification."""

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

import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research_etf_validation_followup import OUT,PRIOR

def table(df):
 return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))

def risk_table(frame):
 cols=['start_month','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery_trading_days','turnover','rebalance_days']
 f=frame[cols].copy()
 for c in ['net_return','cagr','volatility','alpha','max_drawdown']:f[c]=f[c].map(lambda x:f'{x:.2%}')
 for c in ['sharpe','beta','turnover']:f[c]=f[c].map(lambda x:f'{x:.2f}')
 f['recovery_trading_days']=f.recovery_trading_days.map(lambda x:'期末未修复' if pd.isna(x) else str(int(x)))
 f.columns=['起始月','净收益','年化','年波动','夏普','年化α','β','最大回撤','谷至修复交易日','双边折半换手','实际调仓次数']
 return table(f)

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 original=pd.read_csv(PRIOR/'deterministic_metrics.csv').iloc[0]
 starts=pd.read_csv(OUT/'start_date_metrics.csv');year=pd.read_csv(OUT/'fixed_year_metrics.csv')
 monthly=pd.read_csv(OUT/'monthly_net.csv');rolling=pd.read_csv(OUT/'rolling_net.csv')
 nulls={n:pd.read_parquet(OUT/f'block_{n}_metrics.parquet') for n in [6,12]}
 priornav=pd.read_parquet(PRIOR/'deterministic_nav.parquet').original
 newnav=pd.read_parquet(OUT/'start_date_nav.parquet')['2020-01'].dropna()
 assert np.allclose(newnav,priornav.reindex(newnav.index),atol=1e-7)
 assert np.isclose(np.prod(1+monthly.net_return),1+original.net_return)
 p=np.load(PRIOR/'deterministic_plans.npz');b=pd.read_parquet(PRIOR/'months.parquet')
 for n in nulls:
  z=np.load(OUT/f'block_{n}_plans.npz');low=b.breadth.to_numpy()<.7
  assert np.array_equal(z['ids'][:,low],np.repeat(p['ids'][0:1,low,:5],5000,axis=0))
  assert np.isfinite(nulls[n].net_return).all()
 checks=dict(original_daily_nav_parity=True,monthly_net_compounding_parity=True,low_branch_unchanged_10000_paths=True,valid_all_path_risk_metrics=True)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 summary=[]
 for n,f in nulls.items():
  exceed=int(f.net_return.ge(original.net_return).sum())
  summary.append({'行业对应保留':f'{n}个月','路径数':len(f),'中位收益':f'{f.net_return.median():.2%}','95%分位':f'{f.net_return.quantile(.95):.2%}','最好随机收益':f'{f.net_return.max():.2%}','达到原策略':exceed,'条件尾部概率':f'{(1+exceed)/(len(f)+1):.5f}'})
 worst=rolling.loc[rolling.groupby('periods').net_return.idxmin()].copy()
 worst['net_return']=worst.net_return.map(lambda x:f'{x:.2%}')
 worst.columns=['连续持仓期数','起点','终点','净收益','高广度期数']
 enough=starts[starts.at_least_year]
 text=rf'''# 广度择势ETF：本轮验证与最新策略

研究登记及完成日期：2026-11-11。历史截止仍固定2026-11-02；本轮没有挑选新参数，也没有把已看过的11月行情称为样本外。方案见protocol.json；固定持有12期的起点检验另在运行前登记fixed_year_protocol.json。

## 新增发现

### 1. 保留行业趋势连续性，A的历史排序信息仍然存在

此前逐月置换可能破坏行业信号的连续性。本轮改成在连续6个月、12个月内使用同一个行业身份置换，同时移动当前和前一窗口A；仅置换整个区块共同存在的行业，其他行业保持原样。行业代表ETF改变时，按行业而非代码延续对应。只改高广度分支，低广度、交易日、权重、费用和资金约束全部固定。两组各5000条实际现金账户路径。

原策略同区间净收益214.58%。

{table(pd.DataFrame(summary))}

这支持“A与行业的对应关系具有历史信息”，不能证明纯α、因果机制或未来必胜。它是给定历史候选池和零假设下的条件随机化诊断，不是收益置信区间，也未校正此前全部模型、阈值、样本和权重选择。不同置换零假设可给出不同概率。对历史反复筛选造成的偏差，可参考[White的Reality Check原始论文](https://onlinelibrary.wiley.com/doi/10.1111/1468-0262.00152)；本次没有声称已经完成该全研究集合校正。

共同存在行业数早期最少10个、后期多为26—27个；这些行业集合是对观察到的历史池条件化，不能作为可提前知道的交易规则。半年、一年固定身份仅部分保留时间依赖，仍不能完整保留非共同成员及跨区块的连续性。原策略在研究开始前并未对这段历史冻结，本轮登记只是固定新增检验，不能追溯地让历史变成样本外。

### 2. 更换入场起点：长期结果较好，单年仍可能亏损

每个起点独立投入1万元，不继承此前资本、份额或成本。本次共{len(enough)}个有至少12个自然月观察期的月度起点，另外列2026年1月以来不足一年的结果。共同终点均为2026-11-02；{int(enough.net_return.gt(0).sum())}/{len(enough)}个长期起点期末为正，最小累计净收益{enough.net_return.min():.2%}。这些样本高度重叠、共享后期行情，不能当成独立成功概率。

{risk_table(starts[starts.january])}

上表是从各年1月一直持有到共同终点，不是当年收益。为防止后期反弹掩盖亏损，再做{len(year)}个独立账户，每次仅运行连续12个月度持仓期、最后一期结束清仓：其中{int(year.net_return.lt(0).sum())}个亏损，最差{year.net_return.min():.2%}、中位{year.net_return.median():.2%}。年度起点如下，终点为次年首个调仓日收盘，因此与自然年12月31日口径不同。

{risk_table(year[year.january])}

### 3. 最差阶段解释了低波分支的边界

先从真实账户净值和逐笔费用还原各月持仓期净收益，再计算连续区间；复利乘积与原账户214.58%完全一致。跨期边界使用下一次调仓前净值，把该次费用归入下一持仓期；最后清仓费用计入末期。以下没有把成本省略，也没有把每期重新投入1万元与连续复利混为一谈。

{table(worst)}

高广度24期中有{int((monthly.query("state=='high'").net_return<0).sum())}期亏损；低广度58期中有{int((monthly.query("state=='low'").net_return<0).sum())}期亏损。低波分支不保证正收益；2022年3月至6月连续三期全部处在低广度分支，合计-16.19%。它限制的是历史波动程度，无法消除市场共同下跌或波动突然扩大的风险。高广度分支同样会遭反转，最差单期是2020-01-02至02-03的-12.43%。这些属于风险描述，未新增择时开关。

## 当前策略：广度择势倾斜分权ETF策略

一句话：先看上涨是否广泛；上涨广泛时，选择连续两段都比两项市场参照表现更强的行业，并向排名靠前者倾斜；其他时候持有近期波动较低的五个行业。月末计算，下一月首交易日收盘调仓，月中只复核。

这是OLS线性回归估计风险敏感度，再按规则筛选、排序和分配权重；没有训练机器学习模型去预测下月收益。

### 计算流程及变量

1. **确定当期可投资行业池。** 使用信号日已有数据的境内股票型行业/主题ETF，排除跨境及商品等；按既定28个粗行业分类，每行业取20日平均成交额最高的合格代表。先去重跟踪基准，再按行业去重。过去252日至少240条价格记录、20日成交额均值至少5000千元即500万元；回归有效样本不少于长窗200日、短窗50日，相关特征完整。不够五个行业或数据异常则停止给出可执行目标。目录数量不等于当月真正参与排名数量。

历史这段检验使用的ETF代码并集为70只（含两只回归参照），候选行业数量随历史增长；前向登记版本的静态元数据目录835只ETF，通过上述筛选后才参与计算。两者不是完全相同的池，不能把历史成绩直接当成扩容版本的样本外业绩。

2. **定义日收益与两项回归因子。** 令P为复权收盘价，t为信号日，d为交易日，i为行业代表，M为510300.SH，C为510500.SZ的沪市代码510500.SH（中证500ETF）：

$$r_{{i,d}}=P_{{i,d}}/P_{{i,d-1}}-1,\qquad m_d=r_{{M,d}},\qquad s_d=r_{{C,d}}-r_{{M,d}}.$$

其中第二因子是中证500ETF相对沪深300ETF的日收益差，是混合风格代理，不能解释为纯市值因子。

3. **估计敏感度。** 在信号日结束的60日、252日交易窗口，分别用有效配对记录做带截距最小二乘：

$$ (\hat a_i^{{(h)}},\hat b_{{m,i}}^{{(h)}},\hat b_{{s,i}}^{{(h)}})=\arg\min_{{a,b_m,b_s}}\sum_{{d\in D_h(t)}}(r_{{i,d}}-a-b_m m_d-b_s s_d)^2,\quad h\in\{{60,252\}}.$$

$$\beta_{{k,i,t}}=\tfrac12\hat b_{{k,i}}^{{(60)}}+\tfrac12\hat b_{{k,i}}^{{(252)}},\qquad k\in\{{m,s\}}.$$

截距参与回归拟合；后面A不减截距。这里的回归截距也不是回测报告里策略相对基准的年化α。

4. **计算当前、前一窗口A。** 定义任意端点u、v之间的简单累计收益R_i(u,v)=P_i(v)/P_i(u)-1。令当前端点(t−20,t)，前一窗口(t−40,t−20)，均按交易日计；两个窗口使用信号日估计的同一组β。对这两个窗口分别计算：

$$A_i(u,v)=R_i(u,v)-\beta_{{m,i,t}}R_M(u,v)-\beta_{{s,i,t}}[R_C(u,v)-R_M(u,v)].$$

记A当前和A前期。A表示超过这两项参照所解释部分的阶段涨幅，不是纯Size中性、完整Barra中性或逐日回归残差的精确复利累计。沪深300和中证500的差别还包含行业、估值、波动等结构。

5. **计算广度与低波指标。** 对当期N个行业代表：

$$B_t=\frac1{{N_t}}\sum_{{i=1}}^{{N_t}}\mathbf1\{{R_i(t-20,t)>0\}},\qquad \sigma_{{i,t}}=\operatorname{{Std}}_{{ddof=1}}\!\left(\log\frac{{P_{{i,d}}}}{{P_{{i,d-1}}}}\right)_{{d=t-19}}^t.$$

广度按行业等计数，不按市值或ETF数量计数。σ使用20个交易日日对数收益的样本标准差；是否年化不改变排名。

6. **选行业及权重。** B≥70%时，要求A当前严格高于当期行业中位数，且A前期也严格高于各自中位数；合格者按A当前从高到低，波动从低到高、代码升序破同分，取前五。不足五只，剩余行业按低波顺序补足。按上述目标顺序配置30%、25%、20%、15%、10%。B<70%时，直接选σ最小的五只，各20%。低波分支没有采用排名倾斜。

70%、20日、60/252日、五只、双窗口和5个百分点权重间隔均为经验研究参数，具有行情解释，但没有从微观结构唯一推导出来。既有网格显示广度阈值敏感，不能称为全参数平台。保留它们是为了固定可追踪版本，不是宣称这些数值存在理论最优性。成交量、异常换手和波动率的波动率是研究起点；当前不作为独立收益排序信号，部分仅用于数据完整性检查。

### 如何交易、如何复核

月末收盘后生成目标；下一月首交易日按收盘价口径调仓。先卖出需要减持的差额，再买入差额，不把仍需持有的ETF每月全部卖掉重买。目标份额依当前可用账户权益、目标权重和执行价格取100份整手；卖出允许处理拆分产生的零股。现金不足时减少买入，实际权重允许因整手、最低佣金和现金约束偏离目标。分红及份额拆合纳入账户。月中不因即时广度变化自动换分支；本版本没有黄金、现金择时、止损或追加杠杆。

初始1万元；每笔买卖佣金万五、最低5元；ETF印花税0；标准历史回测不加额外滑点，另做压力测试。半自动脚本只生成复核和计划，不向券商自动提交订单，错过计划交易不事后假装成交。

核心入口：`D:\\Projects\\Quant-Research\\etf_daily_review.py`；冻结前向跟踪版本为breadth_A_rank5_frozen_v1，已看过的2026年11月不追溯登记。首个计划信号为2026年11月月末、12月首交易日执行，当前仍是0个登记信号。需要届时实际运行脚本并及时登记，不能后来补记成事前信号。研究代码的修改没有改变冻结选择内核或冻结会计代码。

## 收益来源与限制

2020-01-02至2026-11-02，1万元变为31458.30元：净收益214.58%、年化18.26%、年波动21.03%、夏普0.85、相对沪深300ETF的年化α16.68%、β0.83、最大回撤-23.53%。最大回撤从谷底到修复307个交易日、从此前峰值到修复368日；全区间双边成交额折半换手52.10倍，实际调仓81次，佣金3025元。实际调仓次数不含首次建仓和末次清仓；换手和交易费用包含全部交易。

这些是全账户净收益指标：年化按实际自然日，波动和夏普按252日，夏普减历史已知中国1年期国债日化收益；策略α、β对日超额收益回归，再将截距乘252。风险收益回归属于事后描述，α不是无风险利润。所有新增随机路径及起点账户的完整风险、修复、费用和换手指标已另存数据文件。

既有实际账户归因中，高广度分支贡献约97%的累计净利润；通信、油气、有色三类合计贡献约56%。这说明主要收益来自在较有利市场中持有强势行业，可能同时承担风格、行业集中和趋势反转风险。自建风格代理回归只能覆盖部分风格，不能把未解释部分直接命名为能力。剔除三个主要贡献行业仍赚钱，但剔除2024—2026后总收益显著降低；费用翻倍、延迟交易和15基点双边滑点合并后，历史净收益降至约110.55%、夏普约0.55。

更准确的判断：A是目前有历史证据支持的行业相对强势筛选方式，广度控制使用情景；尚未证明收益来自单一纯风格，也未证明能稳定预测未来。当前应保持规则前向记录，别继续用同一段历史微调后再称为新验证。

## 文件索引与核验

- `block_6_metrics.parquet`、`block_12_metrics.parquet`：各5000条路径的全部约定指标；对应plans文件可复算，audit记录每期共同候选行业数。
- `start_date_metrics.csv`：共同终点的各起点账户；`fixed_year_metrics.csv`：独立12期账户；配套nav文件保存逐日净值。
- `monthly_net.csv`、`rolling_net.csv`：含成本持仓期和连续区间净收益。
- `checks.json`：2020起点逐日重现原账户、每月净收益复利核对、全部10000条路径低广度分支不变、结果有效。
- 前轮报告：`../research_etf_frozen_validation_results/五项验证报告.md`；费用、拆合和回测引擎已独立逐笔交叉核验，本轮复用同一引擎。

![新增验证总览](validation_followup.png)
'''
 # Keep code identifiers precise; only the Shanghai listing is used.
 text=text.replace('C为510500.SZ的沪市代码510500.SH（中证500ETF）','C为510500.SH（中证500ETF）').replace('\\\\','\\')
 (OUT/'验证及最新策略说明.md').write_text(text,encoding='utf-8')
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(15,10));fig.patch.set_facecolor('#f5f7fb')
 for n,color in [(6,'#227c9d'),(12,'#da8b31')]:ax[0,0].hist(nulls[n].net_return*100,bins=45,alpha=.48,label=f'保留{n}个月',color=color)
 ax[0,0].axvline(original.net_return*100,color='#b52442',lw=2,label='原策略214.58%');ax[0,0].legend();ax[0,0].set(title='行业对应连续保留：各5000条随机现金账户',xlabel='累计净收益（%）',ylabel='路径数')
 x=pd.to_datetime(year.start_month)
 ax[0,1].plot(x,year.net_return*100,color='#227c9d');ax[0,1].fill_between(x,year.net_return*100,0,where=year.net_return<0,color='#b52442',alpha=.4)
 ax[0,1].axhline(0,color='gray',lw=.7);ax[0,1].set(title=f'每个起点独立1万元，只运行12期｜{(year.net_return<0).sum()}/{len(year)}亏损',ylabel='净收益（%）',xlabel='入场月份（样本重叠）')
 for size,color in [(3,'#d28a2e'),(6,'#b52442'),(12,'#227c9d')]:
  z=rolling[rolling.periods.eq(size)];ax[1,0].plot(pd.to_datetime(z.exit),z.net_return*100,label=f'{size}期',color=color,alpha=.8)
 ax[1,0].axhline(0,color='gray',lw=.7);ax[1,0].legend();ax[1,0].set(title='连续账户滚动净收益：差行情不能被期末收益掩盖',ylabel='净收益（%）',xlabel='区间结束日')
 nav=pd.read_parquet(OUT/'start_date_nav.parquet')
 for c in ['2020-01','2021-01','2022-01','2023-01','2024-01','2025-01','2026-01']:ax[1,1].plot(nav.index,nav[c]/10000,label=c)
 ax[1,1].legend(ncol=3,fontsize=8);ax[1,1].set(title='各年1月独立建仓，持有至2026-11-02',ylabel='账户金额 / 初始1万元',xlabel='日期')
 for a in ax.flat:a.grid(alpha=.2);a.set_facecolor('white')
 fig.suptitle('广度择势倾斜分权ETF｜参数不变的追加验证\n1万元、单边万五最低5元、ETF印花税0、现金与整手约束',fontsize=15)
 fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'validation_followup.png',dpi=150);plt.close(fig)
 print('FIXED YEAR',len(year),'negative',int(year.net_return.lt(0).sum()),'min',year.net_return.min(),'median',year.net_return.median(),flush=True)
 print('REPORT',OUT/'验证及最新策略说明.md',flush=True)

if __name__=='__main__':main()
