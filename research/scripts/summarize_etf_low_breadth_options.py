"""Two low-breadth questions, with matched-exposure controls."""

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
from research_etf_low_breadth_options import OUT,PRIOR,NAMES

LABEL=dict(original='原策略低波满仓',cash='低广度持现金',half_low='低波半仓',positive='局部正涨幅正A',persistent_positive='再要求前期A正',matched_low='与局部追强同仓位的低波')
def table(df):
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))
def risk_table(df):
 cols=['rule','cost','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery_trading_days','turnover','rebalance_days','fees']
 f=df[cols].copy();f.rule=f.rule.map(LABEL);f.cost=f.cost.map({'standard':'标准','combined':'压力'})
 for c in ['net_return','cagr','volatility','alpha','max_drawdown']:f[c]=f[c].map(lambda x:f'{x:.2%}')
 for c in ['sharpe','beta','turnover']:f[c]=f[c].map(lambda x:f'{x:.2f}')
 f.recovery_trading_days=f.recovery_trading_days.map(lambda x:'未修复' if pd.isna(x) else str(int(x)))
 f.columns=['方案','执行','净收益','年化','年波动','夏普','年化α','β','最大回撤','谷至修复交易日','区间换手倍数','实际调仓日','佣金元']
 return table(f)
def main():
 sys.stdout.reconfigure(encoding='utf-8')
 metrics=pd.read_csv(OUT/'account_metrics.csv');m=pd.read_parquet(OUT/'monthly.parquet')
 wide=m.pivot(index='entry',columns='rule',values='gross');base=m[m.rule.eq('original')].set_index('entry').sort_index()
 target=m.pivot(index='entry',columns='rule',values='equity_weight')
 assert np.allclose(target.positive,target.matched_low)
 high=base.high.to_numpy();plans=np.load(OUT/'plans.npz');ref=np.load(PRIOR/'deterministic_plans.npz')
 assert np.array_equal(plans['ids'][:,high],np.repeat(ref['ids'][0:1,high,:5],len(NAMES),axis=0))
 assert np.array_equal(plans['weights'][:,high],np.repeat(ref['weights'][0:1,high,:5],len(NAMES),axis=0))
 cash_idx=NAMES.index('cash');assert (plans['weights'][cash_idx,~high]==0).all()
 manifest=json.loads((PROJECT_ROOT / 'etf_frozen_forward/manifest.json').read_text())
 assert hashlib.sha256((PROJECT_ROOT / 'etf_frozen_tracking.py').read_bytes()).hexdigest()==manifest['accounting_sha256']
 assert hashlib.sha256((PROJECT_ROOT / 'etf_strategy_weights.py').read_bytes()).hexdigest()==manifest['source_hashes']['etf_strategy_weights.py']
 (OUT/'checks.json').write_text(json.dumps(dict(original_nav_reproduced=True,high_branch_identical=True,matched_target_equity_weights=True,cash_branch_zero_equity=True,frozen_live_intact=True),indent=2),encoding='utf-8')
 rng=np.random.default_rng(2026111211);n=len(wide)
 idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 rows=[]
 for name,value in {'positive_minus_matched_low':wide.positive-wide.matched_low,'positive_minus_original':wide.positive-wide.original,'cash_minus_original':wide.cash-wide.original}.items():
  for condition,mask in [('low',~base.high),('low_market_down',(~base.high)&base.market20.lt(0)),('low_market_up',(~base.high)&base.market20.ge(0))]:
   a=value.to_numpy();mask=mask.to_numpy();den=mask[idx].sum(axis=1)
   means=(a[idx]*mask[idx]).sum(axis=1)/np.maximum(den,1);means=means[den>0];lo,hi=np.quantile(means,[.025,.975])
   rows.append(dict(comparison=name,condition=condition,n=int(mask.sum()),mean=float(a[mask].mean()),ci_low=lo,ci_high=hi))
 stats=pd.DataFrame(rows);stats.to_csv(OUT/'paired_low_months.csv',index=False)
 annual=metrics.query("year>0 and cost=='standard'").pivot(index='year',columns='rule',values='net_return').reindex(columns=NAMES)
 af=annual.map(lambda x:f'{x:.2%}').rename(columns=LABEL).reset_index();af.year=af.year.astype(str).replace('2026','2026年内');af=af.rename(columns={'year':'起始年'})
 full=metrics.query('year==0')
 lowmean=m[~m.high].groupby('rule')[['gross','equity_weight']].mean()
 st=stats[stats.condition.eq('low')].copy()
 for c in ['mean','ci_low','ci_high']:st[c]=st[c].map(lambda x:f'{x*100:+.3f}')
 st.comparison=st.comparison.map({'positive_minus_matched_low':'局部追强减同仓位低波','positive_minus_original':'局部追强减原低波','cash_minus_original':'现金减原低波'})
 st=st[['comparison','n','mean','ci_low','ci_high']];st.columns=['差异','低广度期数','每期毛收益差百分点','区间下限','区间上限']
 text=f'''# 低广度的两个问题：减仓与寻找局部机会

日期2026-11-12。先登记protocol.json，固定六个对照，不搜索参数，不改变实盘。沿用历史行业池，2020年初至2026-11-02（压力执行至11月3日），高广度24期、低广度58期。全部属于看过历史后的探索性研究，不是新样本外。

## 规则与对照

所有版本高广度分支完全相同：原双窗口A和30/25/20/15/10权重。只在B<70%时改变：

- 原策略：五个低波行业各20%。
- 现金：不持股票ETF，现金不计息。
- 半仓：原低波五只各10%，另50%现金。50%只是诊断中点，没有理论最优性。
- 局部追强：当前20日原始涨幅>0且A>0的行业，按当前A排序，最多五只，每只20%；不足五只留现金，不补足、不重新归一化。
- 持续局部追强：在上一条上再要求前一不重叠20日窗口A>0。
- 同仓位低波：每期总目标股票仓位与局部追强完全相同，再均配原低波五只。它控制总目标仓位，没有保证市场β、实际整手仓位及费用相同。

零阈值对应正收益和正调整涨幅，具有含义，但整套组合规则仍是研究假设，不能宣称由理论唯一推导。低广度局部追强平均目标股票仓位约82.41%，并非总是小仓位；持续版本约59.66%。

## 实际账户完整指标

{risk_table(full)}

每个账户初始1万元，买卖佣金万五、最低5元、ETF印花税0，100份买入整手、现金约束，含分红拆合。标准按月初首交易日收盘成交；压力将佣金翻倍至0.1%、最低10元，延后一交易日开盘，买入提高及卖出降低各15基点，末期也同口径延迟清仓。未投资现金收益取0，夏普无风险收益仍用历史已知中国1年期国债，不将现金零收益当成零无风险利率。

年化收益按实际自然日，波动和夏普按252日；α/β是相对沪深300ETF日超额收益的OLS，截距乘252。修复为最大回撤谷底至恢复此前峰值的交易日；期末未修复标注未修复，另保存峰至修复及未修复观察日数。换手为双边成交额/(2×平均净值)；调仓日不含首建仓及末次清仓，全部交易计入费用及换手。完整96条账户记录保存在account_metrics.csv，各年全部风险指标均在其中。

## 问题一：共同下跌时，减少股票仓位有没有帮助

有帮助，但有机会成本。2022独立1万元，原策略-10.81%、半仓-1.94%、低广度持现金+9.16%；现金版本仍在两期高广度时投资，并不是全年空仓，因此可能盈利。

2023原策略近乎打平、低广度持现金+1.74%。但2024原策略+28.49%，现金版本只有+5.78%。原低波组合也可能在尚未被广度开关确认的反弹里上涨，全部离场会失去这部分机会。

全期标准成本下，原策略214.58%，现金202.47%，并没有提高累计净收益；现金版回撤约14.88%、佣金1065元，较原策略23.53%和3025元更低。组合压力下现金165.42%，原策略110.55%，优势包含更少交易、较低暴露和行情路径等多项影响，不能只归因于预测更准确。用户目标是追求超额收益，不能仅凭回撤改善就替换原策略。

## 问题二：能否在低广度中直接追局部强势

这组简单规则不成功。局部追强全期标准净收益-1.05%，持续局部追强+9.10%，均远弱于原策略。2022分别约-25.08%、-18.80%；2023约-6.99%、-1.48%。要求之前也强，没有自动解决问题。

相同目标股票仓位的低波对照，全期仍赚163.57%。这排除了“失败完全是总仓位不同”的解释，但尚未排除β、风格、整手及交易成本差异。

{table(st)}

上表先用同一信号日目标权重计算下一持仓期复权毛收益，再配对相减，不含佣金和整手；实际账户净收益见前表。95%描述区间按完整82个月历的6个月循环区块抽样5000次，保留状态与差异配对，未作历史全部规则尝试的多重校正。

低广度局部追强的每期平均毛收益约-1.086%，同仓位低波约+0.095%，原低波满仓约+0.404%。市场存在事后赢家，不代表“上期涨、A正”足以在事前选中下期赢家。局部强势可能继续，也可能反转；本轮证明该具体规则表现弱，没有证明所有低广度机会都不可投资。

## 每年独立1万元

{table(af)}

2020—2025均为该年1月首调仓日至下一年1月首调仓日，2026不足一年。与连续复利账户不同，不应直接相加。不能只针对2022、2023调规则而忽视2020、2024的损失或2025的不同结果。

## 机制理解与下一步约束

目前支持两点：降低股票暴露确实能缓解共同下跌；低广度的机会识别需要比短期正涨幅加正A更多的证据。还未找到能够提前稳定区分共同下跌与局部持续趋势的信号。

仓位管理与行业排序应分开研究。关于调整风险暴露的学术背景，可参见[Moreira和Muir：Volatility-Managed Portfolios](https://www.nber.org/papers/w22208)；该研究按波动率缩放，并非本报告的广度现金规则，不能直接移植其结论为本规则背书。

保持原实盘与前向跟踪冻结版本不变。本报告的现金、半仓、局部追强均为对照，不增加每日看板交易指令。新假设若继续尝试，应登记后检验，并积累新行情，避免持续针对两年历史拟合。

数据：account_metrics.csv、full_nav.parquet、monthly.parquet、plans.npz、paired_low_months.csv。checks.json核对原净值、全部高广度目标、同仓位设计和冻结实盘代码。

![低广度减仓与局部机会](low_breadth_options.png)
'''
 (OUT/'低广度减仓与局部机会验证.md').write_text(text,encoding='utf-8')
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(16,10));fig.patch.set_facecolor('#f5f7fb')
 nav=pd.read_parquet(OUT/'full_nav.parquet')
 for name in ['original','cash','positive','persistent_positive','matched_low']:ax[0,0].plot(nav.index,nav['standard_'+name]/10000,label=LABEL[name])
 ax[0,0].legend(fontsize=8);ax[0,0].set(title='全期实际1万元账户｜标准执行',ylabel='账户金额 / 初始1万元')
 x=np.arange(len(annual));width=.23
 for i,name in enumerate(['original','cash','positive']):ax[0,1].bar(x+(i-1)*width,annual[name]*100,width=width,label=LABEL[name])
 ax[0,1].set_xticks(x,annual.index.astype(str));ax[0,1].legend(fontsize=8);ax[0,1].set(title='各年独立1万元｜2026为年内',ylabel='累计净收益（%）')
 ff=full.pivot(index='rule',columns='cost',values='net_return').reindex(NAMES)
 for i,cost in enumerate(['standard','combined']):ax[1,0].bar(np.arange(len(ff))+(i-.5)*.35,ff[cost]*100,width=.35,label='标准' if i==0 else '组合压力')
 ax[1,0].set_xticks(np.arange(len(ff)),[LABEL[n] for n in NAMES],rotation=15,fontsize=8);ax[1,0].legend();ax[1,0].set(title='相同规则遇到成本压力',ylabel='全期累计净收益（%）')
 low=lowmean.reindex(NAMES);ax[1,1].bar(np.arange(len(low)),low.gross*100,color=['#227c9d','#999999','#227c9d','#c04444','#c04444','#227c9d'])
 ax[1,1].set_xticks(np.arange(len(low)),[LABEL[n] for n in NAMES],rotation=15,fontsize=8);ax[1,1].set(title='低广度58期｜理想目标权重毛收益',ylabel='平均每持仓期收益（%）')
 for a in ax.flat:a.grid(alpha=.2);a.axhline(0,color='gray',lw=.6);a.set_facecolor('white')
 fig.suptitle('广度择势ETF｜共同下跌时的暴露与局部机会\n固定六个研究对照，原实盘规则不变',fontsize=16);fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'low_breadth_options.png',dpi=145);plt.close(fig)
 print(stats.query("condition=='low'").to_string(index=False));print('REPORT',OUT/'低广度减仓与局部机会验证.md')

if __name__=='__main__':main()
