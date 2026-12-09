"""Matched-account risk metrics and a reproducible first A-factor experiment report."""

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
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_A01_industry_factor_results'
LABELS={'original':'原A','industry_peer':'行业参照A'}
if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:
 plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False


def table(frame):
 return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in frame.itertuples(index=False,name=None))


def metrics(folder):
 summary=pd.read_parquet(folder/'summary.parquet').rename(columns={'return':'net_return'})
 nav=pd.read_parquet(folder/'daily_nav.parquet')
 trades=pd.read_parquet(folder/'trades.parquet').query("event=='trade'")
 market=pd.read_parquet(ROOT/'data/etf_broad_validation/research_ready.parquet',columns=['date','ts_code','adj_close'])
 market=market[market.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index()
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
 rows=[]
 for row in summary.itertuples():
  g=nav[nav.years.eq(row.years)&nav.rule.eq(row.rule)].sort_values('date')
  v=g.set_index('date').value
  known=pd.merge_asof(pd.DataFrame({'date':v.index}),rates,on='date',direction='backward',
                      allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
  rf=(1+known.shift()/100)**(1/252)-1
  ret=pd.DataFrame(dict(strategy=v.pct_change(fill_method=None),market=market.reindex(v.index).pct_change(fill_method=None),rf=rf)).dropna()
  assert len(ret)==len(v)-1, 'Missing risk-free or benchmark observations'
  excess=ret.strategy-ret.rf
  beta,alpha=np.polyfit(ret.market-ret.rf,excess,1)
  values=np.r_[10000.,v.to_numpy()]
  dd=values/np.maximum.accumulate(values)-1
  trough=int(dd.argmin());peak=int(np.flatnonzero(values[:trough+1]==values[:trough+1].max())[-1])
  hits=np.flatnonzero(values[trough+1:]>=values[peak])
  recovery=(f'谷至修复{hits[0]+1}交易日；峰至修复{trough-peak+hits[0]+1}交易日' if len(hits)
            else f'未修复，谷底后观察{len(values)-1-trough}交易日')
  orders=trades[trades.years.eq(row.years)&trades.rule.eq(row.rule)]
  turnover=(orders.signed_shares.abs()*orders.price_or_action_cash).sum()/(2*v.mean())
  rebalance=orders[orders.date.gt(v.index[0])&orders.date.lt(v.index[-1])].date.nunique()
  rows.append(dict(period=str(row.years),rule=row.rule,start=row.start,end=row.end,final=row.final,
                   net_return=row.net_return,cagr=row.cagr,volatility=ret.strategy.std()*np.sqrt(252),
                   sharpe=excess.mean()/excess.std()*np.sqrt(252),alpha=252*alpha,beta=beta,
                   max_drawdown=dd[trough],recovery=recovery,turnover=turnover,rebalance_days=rebalance,
                   fees=row.fees,orders=row.orders))
 result=pd.DataFrame(rows)
 result.to_csv(folder/'risk_metrics.csv',index=False,encoding='utf-8-sig')
 return result,nav


def display(frame,annual=False):
 f=frame.copy()
 f['方案']=f.rule.map(LABELS)
 for key,label in [('net_return','收益率'),('cagr','年化收益'),('volatility','年化波动'),('alpha','年化α'),('max_drawdown','最大回撤')]:
  f[label]=f[key].map(lambda x:f'{x:.2%}')
 for key,label in [('sharpe','夏普'),('beta','β'),('turnover','区间换手')]:
  f[label]=f[key].map(lambda x:f'{x:.2f}')
 f['调仓次数']=f.rebalance_days
 columns=(['period'] if annual else [])+['方案','收益率','年化收益','年化波动','夏普','年化α','β','最大回撤','区间换手','调仓次数']
 return table(f[columns].rename(columns={'period':'年份'}))


def main():
 continuous,nav=metrics(OUT/'accounts_continuous_10000')
 annual,_=metrics(OUT/'accounts_annual_10000')
 m=pd.read_parquet(OUT/'monthly.parquet')
 scores=pd.read_parquet(OUT/'scores.parquet')
 extra=[]
 for entry,g in scores.groupby('entry'):
  for rule,col in [('original','old_A'),('industry_peer','new_A')]:
   extra.append(dict(entry=entry,rule=rule,top_bottom=g.nlargest(5,col).forward.mean()-g.nsmallest(5,col).forward.mean()))
 m=m.merge(pd.DataFrame(extra),on=['entry','rule'],validate='one_to_one')
 # Fixed diagnostic bands, never used to change the trading rule.
 m['band']=pd.cut(m.breadth,[-.001,.3,.5,.7,1.001],right=False,labels=['0–30%','30–50%','50–70%','70–100%'])
 bands=m.groupby(['band','rule'],observed=True).agg(n=('ic','size'),ic=('ic','mean'),top_bottom=('top_bottom','mean'),gross=('gross','mean'),score_corr=('score_corr','mean')).reset_index()
 bands.to_csv(OUT/'breadth_diagnostics.csv',index=False,encoding='utf-8-sig')
 paired=m.pivot(index='entry',columns='rule',values='gross')
 paired['difference']=paired.industry_peer-paired.original
 paired['breadth']=m.drop_duplicates('entry').set_index('entry').breadth
 holdings=pd.read_parquet(OUT/'holdings.parquet')
 differences=[]
 for date,g in holdings.groupby('entry'):
  a=g[g.rule.eq('original')].set_index('code').weight
  b=g[g.rule.eq('industry_peer')].set_index('code').weight
  differences.append(dict(entry=date,weight_difference=a.subtract(b,fill_value=0).abs().sum()/2))
 paired=paired.join(pd.DataFrame(differences).set_index('entry'))
 assert paired.loc[paired.breadth.lt(.7),'weight_difference'].eq(0).all()
 assert paired.loc[paired.breadth.lt(.7),'difference'].eq(0).all()
 paired.to_csv(OUT/'paired_months.csv',encoding='utf-8-sig')
 wide=paired[paired.breadth.ge(.7)]
 diag=bands.copy();diag['rule']=diag.rule.map(LABELS)
 for col in ['top_bottom','gross']:
  diag[col]=diag[col].map(lambda x:f'{x:.2%}')
 for col in ['ic','score_corr']:
  diag[col]=diag[col].map(lambda x:f'{x:.4f}')
 diag=diag.rename(columns={'band':'广度','rule':'方案','n':'月份数','ic':'平均Rank IC','top_bottom':'最高5减最低5','gross':'策略月均毛收益','score_corr':'与原A的排名相关'})
 fig,axes=plt.subplots(1,2,figsize=(13,4.2))
 for rule,g in nav.groupby('rule'):
  axes[0].plot(g.date,g.value/10000,label=LABELS[rule])
 axes[0].set_title('相同1万元账户：2021-08至2026-11-02');axes[0].set_ylabel('累计净值');axes[0].legend()
 p=bands.pivot(index='band',columns='rule',values='ic')
 p.rename(columns=LABELS).plot.bar(ax=axes[1],rot=0)
 axes[1].set_title('固定广度分组：A与下月收益的排名相关');axes[1].set_xlabel('信号日广度');axes[1].axhline(0,color='gray',linewidth=.8)
 for ax in axes:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
 recovery=continuous[['rule','recovery']].copy();recovery.rule=recovery.rule.map(LABELS)
 annual_recovery=annual[['period','rule','recovery']].copy();annual_recovery.rule=annual_recovery.rule.map(LABELS)
 text=r'''# A的双因子替换实验：A01 行业参照

## 研究约束

本轮只替换A线性回归的第二个因子，不调整广度定义、70%分支阈值、行业池、流动性筛选、60/252交易日回归及两者平均、两个不重叠20日窗口的持续筛选、月度调仓、5只ETF、普涨时30/25/20/15/10权重、其他时候低波等权。70%沿用旧规则用于严格对照，本轮不判断它是否最优。

实盘脚本与看板的A均未替换。研究使用已有历史快照，结算日2026-11-02，没有假定数据已更新到报告当天。

## 两种A的精确定义

日收益为复权收盘价之比：

$$r_{i,d}=P^{adj}_{i,d}/P^{adj}_{i,d-1}-1.$$

原模型的两个日因子：

$$f^{(0)}_{1,d}=r_{300,d},\qquad f^{(0)}_{2,d}=r_{500,d}-r_{300,d}.$$

新模型保留第一个因子，仅替换第二个。每月使用上一月信号日已知的流动性和资格条件，为每个行业选择一只代表ETF；下月才用于构造因子。对被评价ETF所属行业$g(i)$，从组合里剔除整个该行业，其他行业等权：

$$e_{-g(i),d}=\frac{1}{|\mathcal G_{d}\setminus\{g(i)\}|}\sum_{g\in\mathcal G_d,\,g\ne g(i)}r_{j(g,d),d},$$

$$f^{(1,i)}_{1,d}=r_{300,d},\qquad f^{(1,i)}_{2,d}=e_{-g(i),d}-r_{300,d}.$$

$\mathcal G_d$是上个信号日确定的合格行业集，$j(g,d)$是该次选定、在日$d$生效的代表ETF。日等权组合是解释收益的统计参照，不是另一个实际交易账户；其自身未扣换仓成本。剔除本行业避免ETF把自己的收益混入参照。故新第二因子依ETF所属行业而不同，并非所有ETF共同使用同一条因子序列。

两种版本均带截距分别做60、252日OLS：

$$r_{i,d}=\alpha_i^{(L)}+b_{i,1}^{(L)}f_{1,d}+b_{i,2}^{(L)}f_{2,d}+\varepsilon_{i,d},\quad L\in\{60,252\},$$

$$\bar b_{i,k}=\tfrac12(b_{i,k}^{(60)}+b_{i,k}^{(252)}).$$

窗口内有效样本分别至少50、200日；两版沿用相同约束。对结束于信号日$t$的20日区间$W$，$R_i(W)=\prod_{d\in W}(1+r_{i,d})-1$，新行业参照$E_{-g(i)}(W)=\prod_{d\in W}(1+e_{-g(i),d})-1$。两个评分：

$$A_i^{(0)}(W)=R_i(W)-\bar b_{i,1}^{(0)}R_{300}(W)-\bar b_{i,2}^{(0)}[R_{500}(W)-R_{300}(W)],$$

$$A_i^{(1)}(W)=R_i(W)-\bar b_{i,1}^{(1)}R_{300}(W)-\bar b_{i,2}^{(1)}[E_{-g(i)}(W)-R_{300}(W)].$$

用同一信号日估计的系数计算当前和前一20日窗口，延续原策略。A不是回归截距，也未减去20倍截距；它保留了历史截距贡献、近期残差及复利差异。也没有把20日每日差因子连乘当作累计收益差。

通俗解释：原A比较“这只ETF是否跑赢它通常对300、500行情的反应”；新A改为“是否跑赢它通常对300、其他行业整体行情的反应”。后者更贴近行业扩散，但不等于获得纯粹的行业或广度因子。广度记录上涨行业占比，行业等权收益还包含涨跌幅度，二者并不相同。不能据此声称已剥离Size、估值、动量和流动性。

## 可比样本与交易

2020-01至2026-10有82个原策略月份，因行业参照历史报价不完整，2020-10、2020-11、2021-06、2021-07不满足新A全行业评分要求。整月同时排除两版，不删减候选行业。剩余78个月仅用于逐月诊断，不能直接拼接成连续账户。

连续账户取最后缺口后的2021-08-02至2026-11-02，共63个完整月度持有区间；逐年独立账户从完整的2022年开始，2026年仅截至11月2日。每年以1万元重新投入；按年初首交易日至次年首交易日结算。原A持仓次序逐月断言与已有研究记录一致。

沿用原账户引擎：次月首交易日收盘成交，100份整手，余额现金不计息，每笔单边万五、最低5元，ETF印花税0，基础结果额外滑点0。分红登记、到账和拆分单独处理。新增通信ETF两次拆分已核对公告：[2026-02，1拆3](https://pdf.dfcfw.com/pdf/H2_AN202602031819506989_1.pdf)、[2026-07，1拆2](https://vip.stock.finance.sina.com.cn/fund/go.php/vAkFundInfo_JJGKXX/q/5328301.phtml)。

## 连续账户结果

'''
 text+=display(continuous)+'\n'+table(recovery.rename(columns={'rule':'方案','recovery':'最大回撤修复'}))
 text+='\n## 逐年各投入1万元\n\n'+display(annual,True)+'\n'+table(annual_recovery.rename(columns={'period':'年份','rule':'方案','recovery':'最大回撤修复'}))
 text+='\n## 广度条件诊断\n\n'+table(diag)
 text+=f'''\n78个可配对月份中，普涨分支{len(wide)}个月，其他分支{len(paired)-len(wide)}个月。其他分支两版目标持仓、权重和理论毛收益完全一致，因为低波分支不使用A。独立账户的后续非普涨月份仍可能因前期本金、整手、现金和费用不同而出现净收益细差。\n\n普涨月份中新A减原A的月均毛收益差为{wide.difference.mean():.2%}，改善{int(wide.difference.gt(1e-12).sum())}次、变差{int(wide.difference.lt(-1e-12).sum())}次、相同{int(wide.difference.abs().le(1e-12).sum())}次；{int(wide.weight_difference.gt(1e-12).sum())}个月目标权重发生变化。两种评分的普涨期平均排名相关{m.loc[m.rule.eq('industry_peer')&m.breadth.ge(.7),'score_corr'].mean():.4f}。\n'''
 text+=r'''
Rank IC先在每个信号日对所有合格行业的A与下月收益计算Spearman相关，再按月平均。最高5减最低5为未扣费的诊断性收益差，不是真实可执行的多空策略，也未使用两个窗口筛选。广度分组固定为0/30/50/70/100%，仅展示，不重选阈值。每组月份较少，平均值不能证明稳定预测能力。尤其普涨组合收益为正，不等于A有预测力，可能来自同期市场整体上涨。

## 本轮判断与下一项

第一候选没有足够证据替代原A：连续净收益稍差，逐年好坏交错，普涨时的全行业Rank IC也未改善。“参照更接近广度”并不必然意味着“剩余信号更能预测未来”。可能过滤了有用的行业共振，也可能只是抽样波动；本实验尚不能认定因果机制。

下一项预先定义为：保持第一因子沪深300，仅把第二因子改为动量风格组合收益，并严格使用信号日之前的数据构建。研究问题是：去掉已有强弱风格后，A的预测力保留多少。此项尚未运行，不与本轮同时调参。后续所有候选都回到原A进行同条件比较，不逐轮叠加“获胜改动”。

逐年差异、低广度IC和高广度IC需同时保留。候选数量增加会带来多重比较偏差；本轮及之后反复使用的历史均是研究样本，不称为样本外。今后新月份另作冻结规则验证。

## 指标口径与文件

收益率为最终账户/初始1万元−1；年化按实际自然日；年化波动为日收益样本标准差×√252；夏普使用历史已知中国1年期国债收益率转日利率，非零无风险利率。α、β用账户日超额收益对沪深300ETF日超额收益带截距OLS，α按252倍日截距年化。国债数据不晚于区间起点已知日期；初次建仓费用计入总收益，日波动等日收益统计从首日NAV后开始。

最大回撤包含初始本金；修复期按交易日。区间换手=买卖成交额合计/(2×期间平均账户资产)，不是年化值；调仓次数为真实发生交易的中间调仓日，排除初次买入、期末清仓，计划频率为月度。账户未计现金利息。当前历史ETF覆盖和静态行业分类仍有覆盖偏差，本轮只在相同历史池中比较A。

- `monthly.parquet`、`scores.parquet`：逐月收益诊断与全行业A评分。
- `paired_months.csv`、`breadth_diagnostics.csv`：配对差异与广度分组。
- `coverage_audit.csv`：每月原行业数量与新A完整数量。
- `accounts_continuous_10000/`、`accounts_annual_10000/`：NAV、交易流水、收益汇总、全部风险指标。
- `comparison.png`：连续账户曲线与广度条件IC。
'''
 (OUT/'研究说明.md').write_text(text,encoding='utf-8')
 print('CONTINUOUS\n'+display(continuous))
 print('BREADTH\n'+table(diag))
 print('WIDE',len(wide),'changed',wide.weight_difference.gt(1e-12).sum(),'wins',wide.difference.gt(1e-12).sum(),'losses',wide.difference.lt(-1e-12).sum())


if __name__=='__main__':main()
