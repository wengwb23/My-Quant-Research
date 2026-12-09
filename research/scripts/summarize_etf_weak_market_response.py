"""State/asset diagnostics and actual-account trade-offs for weak markets."""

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

import json
import numpy as np
import pandas as pd
from research_etf_weak_market_response import OUT,ROOT

LABELS=dict(passive500='保留方案：低波满仓',all_low_half='非普涨低波半仓',all_low_cash='非普涨现金',down20_half='非普涨且20日跌：半仓',down20_cash='非普涨且20日跌：现金',down20_60_half='非普涨且20/60日均跌：半仓',down20_60_cash='非普涨且20/60日均跌：现金',minority_down20_half='不足半数上涨且20日跌：半仓',minority_down20_cash='不足半数上涨且20日跌：现金')
STATES=dict(high_breadth='普涨',low_up20_up60='非普涨：20/60日均涨',low_down20_up60='非普涨：20日跌、60日涨',low_up20_down60='非普涨：20日涨、60日跌',low_down20_down60='非普涨：20/60日均跌')
def table(df,cols,pct=(),cash=()):
 d=df[cols].copy()
 if 'rule' in d:d.rule=d.rule.map(LABELS)
 if 'state' in d:d.state=d.state.map(STATES)
 for c in pct:d[c]=d[c].map(lambda x:f'{100*x:.2f}%')
 for c in cash:d[c]=d[c].map(lambda x:f'{x:.1f}')
 for c in ['sharpe','beta','turnover']:
  if c in d:d[c]=d[c].map(lambda x:f'{x:.3f}')
 return d.to_markdown(index=False)

def main():
 m=pd.read_csv(OUT/'metrics.csv');monthly=pd.read_parquet(OUT/'monthly_states.parquet');rng=np.random.default_rng(2026111220)
 n=len(monthly);idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 states=[]
 for state,g in monthly.groupby('state'):
  mask=monthly.state.eq(state).to_numpy();den=mask[idx].sum(axis=1);valid=den>0
  for asset in ['original_gross','market_next','gold_next','govbond_next']:
   x=monthly[asset].to_numpy();finite=np.isfinite(x);take=mask[idx]&finite[idx];cnt=take.sum(axis=1)
   avg=(np.nan_to_num(x)[idx]*take).sum(axis=1)/np.maximum(cnt,1);lo,hi=np.quantile(avg[cnt>0],[.025,.975])
   values=g[asset].dropna()
   states.append(dict(state=state,asset=asset,n=len(values),mean=values.mean(),median=values.median(),win_rate=values.gt(0).mean(),worst=values.min(),ci_low=lo,ci_high=hi))
 states=pd.DataFrame(states);states.to_csv(OUT/'state_asset_diagnostics.csv',index=False,encoding='utf-8-sig')
 rolling=[]
 for cost,g in m[m.test.str.startswith('rolling_')].groupby('cost'):
  d=g.pivot(index='test',columns='rule',values='net_return').sort_index();n=len(d)
  boot=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  for rule in d.columns.drop('passive500'):
   delta=(d[rule]-d.passive500).to_numpy();lo,hi=np.quantile(delta[boot].mean(axis=1),[.025,.975])
   rolling.append(dict(cost=cost,rule=rule,n=n,wins=int((delta>0).sum()),mean_delta=delta.mean(),min_delta=delta.min(),ci_low=lo,ci_high=hi))
 rolling=pd.DataFrame(rolling);rolling.to_csv(OUT/'rolling_inference.csv',index=False,encoding='utf-8-sig')
 # Descriptive sources of trade-offs: ex post missed positive and avoided negative monthly target returns.
 sources=[]
 for rule in LABELS:
  q=monthly[rule+'_equity_weight'];delta=(q-1)*monthly.original_gross
  sources.append(dict(rule=rule,cut_months=int(q.lt(1).sum()),mean_arithmetic_target_delta=delta.mean(),avoided_negative_return=float(delta[delta>0].sum()),missed_positive_return=float(-delta[delta<0].sum())))
 pd.DataFrame(sources).to_csv(OUT/'gross_opportunity_cost.csv',index=False,encoding='utf-8-sig')
 from etf_history_store import prices,catalog
 quotes=prices(['518880.SH','511010.SH'],start='2026-11-02',end='2026-11-02',columns=['date','ts_code','close'])
 quotes['one_lot_cny']=quotes.close*100;quotes['affordable_at_50pct_of_10000']=quotes.one_lot_cny.le(5000)
 quotes.to_csv(OUT/'defensive_asset_lot_check.csv',index=False,encoding='utf-8-sig')
 checks=json.loads((OUT/'checks.json').read_text());assert checks['passive500_daily_nav_parity'] and checks['live_files_unchanged']
 standard=m[(m.cost=='standard')&(m.test=='full')]
 annual=m[(m.cost=='standard')&m.test.isin(['2021','2022','2023','2024','2025','2026'])&m.rule.isin(['passive500','all_low_half','all_low_cash','down20_cash','down20_60_cash'])]
 selected=monthly[monthly.entry.isin(pd.to_datetime(['2022-04-01','2022-10-10','2022-11-01','2024-09-02']))]
 text=['# 弱市怎么处理：风险预算、行情分类与防守资产',
 '研究日期2026-11-12。本轮保留第三种执行方案：目标权重未变时，才过滤不足500元的小额调整。它作为所有候选共同的执行基础，原冻结策略及每日看板不变。',
 '## 当前判断',
 '**弱市首先需要决定承担多少权益风险，而不是强迫每个月都找出能涨的行业。** 当前证据支持降低仓位能够降低部分弱市损耗，同时会损失反弹收益。尚未找到在不同年份都能提高净收益的弱市识别规则。',
 '现金是明确降低权益暴露的办法；黄金、债券和少数强势行业属于新的收益与风险来源，需要独立验证。不能将它们默认当成“弱市必涨资产”。本轮没有启用任何新实盘规则。',
 '## 一、先区分“非普涨”与“下跌”',
 '原B<0.7只表示上涨参与面不足，不等于下一月市场必跌。此处固定原广度分类，再用沪深300ETF过去20、60个交易日简单累计收益的正负分成四种状态；这些全部在月末信号日可知。20/60日代表约一月/一季度的常用观察长度，并非理论推导出的最佳窗口。',
 table(states[states.asset.eq('original_gross')],['state','n','mean','worst','ci_low','ci_high'],['mean','worst','ci_low','ci_high']),
 '上表为原规定行业组合的下一持有月毛收益，非小额过滤后的实际账户收益。按完整82个月顺序、6个月成块抽样5000次计算均值区间；每组很小，区间和均值属于历史描述，不构成新预测规律。',
 '低广度且20/60日都下跌的25个月，下一月低波目标组合平均反而上涨约1.57%。20日跌、60日仍涨的12个月，下一月均值约−2.06%。这提醒我们：下跌开始扩散和深跌后的修复可能是不同阶段。不能因为状态名称听起来更弱，就假定下一月更差。',
 '这两个均值是看到历史结果后的发现，不据此添加“只避开20日跌60日涨”的新规则。该线索需单独冻结，再跨池、跨历史验证。',
 '## 二、先测试简单的仓位选择',
 '原非普涨分支仍选择同样的五只低波ETF，只改变股票ETF总权重：满仓、半仓或现金。测试非普涨全部减仓、非普涨且20日市场收益为负、非普涨且20/60日均负、不足半数行业上涨且市场20日为负。现金收益为0。普涨分支的ETF和目标权重全部不变。',
 '0.5仓位和现金是风险预算情景，不是最优值；B<0.5的含义是上涨行业不足一半，也不能据此推导它具有最优收益。减少目标仓位导致原规定比例改变时，小额调仓过滤不会阻挡减仓。',
 table(standard,['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','turnover'],['net_return','cagr','volatility','alpha','max_drawdown'],['fees']),
 '2020至2026-11-02，1万元起步、每笔最低5元佣金。非普涨现金减少了风险和费用，但全期累计收益约202.76%，低于保留方案221.78%；全期最大回撤由−23.04%降至−14.88%。它是风险与机会成本的交换，不是收益全面占优。',
 table(annual,['test','rule','net_return','beta','max_drawdown','fees'],['net_return','max_drawdown'],['fees']),
 '2022年，非普涨现金约+9.16%，保留方案约−10.75%；2023年分别约+1.74%、+0.81%。但2024年，非普涨现金只有约+6.61%，保留方案约+28.75%。只根据2022、2023选择规则会忽略反弹年的损失。',
 '半仓不一定同比减少费用：2023年保留方案与非普涨半仓都付了375元佣金，半仓仍交易五只ETF，最低费并未随投资金额减半。收益敞口缩小、费用却仍在，半仓年收益约−0.27%，反而低于保留方案。这是1万元账户必须单独考虑的执行约束。',
 '要求20/60日都下跌才避险并未改善整体结果：标准费用全期收益仅约134.08%，低于保留方案，说明“更多确认”也可能只是更晚退出、更晚重新参与。',
 '## 三、错过反弹的具体例子',
 table(selected,['entry','breadth','market20','market60','state','original_gross'],['breadth','market20','market60','original_gross']),
 '2022年4月同样是20/60日都跌，下一月低波目标组合约−10.12%；10月、11月相同标签之后却分别约+6.21%、+8.35%。2024年9月的强反弹也可能发生在信号仍偏弱时。仅靠滞后的涨跌符号，无法保证提前分清继续下跌与跌后反弹。这里的持有月为次月首个执行日至下一执行日，并非自然月收益。',
 '## 四、对起点和交易成本是否敏感',
 table(rolling,['cost','rule','wins','n','mean_delta','ci_low','ci_high'],['mean_delta','ci_low','ci_high']),
 '每组70个滚动一年账户，初始1万元；差值为候选减保留方案的累计收益率差，区块长度12个月起点、5000次抽样。窗口重叠，未作多重比较校正。',
 '标准费用下，减仓方案的平均滚动一年收益差整体为负。联合压力下，非普涨现金平均差转正，说明在小资金高交易成本下，减少交易和风险可能很有价值；这种成本依赖不能误称行情预测能力。',
 table(m[(m.cost=='combined')&(m.test=='full')],['rule','net_return','sharpe','beta','max_drawdown','fees'],['net_return','max_drawdown'],['fees']),
 '联合压力为佣金和最低费加倍、额外延后一交易日开盘、买卖各15bp不利滑点；固定500元过滤门槛。全期非普涨现金收益约166.56%，保留方案126.73%。所有候选都受到相同成本压力。',
 '## 五、黄金与国债是否能接替低波股票',
 table(states[states.asset.isin(['gold_next','govbond_next'])],['state','asset','n','mean','worst','ci_low','ci_high'],['mean','worst','ci_low','ci_high']),
 'gold_next对应518880黄金ETF，govbond_next对应511010五年期国债ETF。仅比较同持有窗口的复权价格收益，未模拟佣金、整手、申赎、实际分红现金再投资，不能把它们当成已验证的可交易组合业绩。货币ETF不采用价格变化代理，以免遗漏其收益分配。',
 '黄金在部分下跌状态表现较好，但在“20日跌、60日涨”的样本中，最差下一持有月仍约−12.20%；不能把它当现金。国债ETF在这些状态的价格收益通常更平稳，也存在负收益。样本不是对未来避险表现的保证。黄金ETF跟踪黄金价格并承担相应波动风险，参见[518880基金官方招募说明书](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2023-12-18/518880_20231218_17BP.pdf)。',
 table(quotes,['ts_code','date','close','one_lot_cny','affordable_at_50pct_of_10000'],cash=['close','one_lot_cny']),
 '另一个实际约束是整手金额：按当前统一100份买入规则，1万元账户想拿5000元配置债券ETF时，可能一手都买不了。上表采用2026-11-02实际报价检查，不能直接把毛收益图中的半仓国债方案移植到实盘。ETF最低交易单位100份见[上交所问答](https://www.sse.com.cn/assortment/fund/etf/question/c/c_20240118_5734754.shtml)。黄金及债券的完整可执行账户回测仍需另做。',
 '## 六、弱市找少数强势行业这条路',
 '此前固定规则试验已发现：非普涨时只买当前涨幅>0且A>0的行业，或再要求上一窗口A>0，未能稳定改善全期收益；财务改善与行业内部上涨扩散的扩展样本也未证明可靠的下一月溢价。因此本轮没有用更多筛选条件去补救这些失败。',
 '这条路仍值得作为独立研究：关注行业行情由扩散转收缩、短线修复能否转为持续趋势，以及实际成交资金是否支持延续；评价时必须与同仓位低波、现金及同池基准比较，避免将少承担风险误称选行业能力。',
 '## 下一步选择',
 '把弱市模块分成两项：风险预算决定少持有多少股票ETF；收益模块决定剩余资金是否有经过独立验证的资产机会。当前最可靠的认识是降低仓位能减少权益损耗，但没有免费的反弹参与权。',
 '若目标偏向避免2022式损失，可把非普涨半仓/现金保留为风险情景；若仍以最大累计超额收益为优先，就不能因为两年表现改善而直接替换满仓低波分支。保持现有策略，下一轮研究“上涨转回撤”和“下跌转修复”的事前区别；本轮观察到的12个月线索先不晋升为规则。',
 '## 范围与核验',
 '原历史代表池合计70只代码，2020起；不是2010以来的全市场验证。共1458个历史账户区间，路径重叠，不是独立试验。原版日度复现及普涨权重不变检查已通过；冻结策略与看板未改动。',json.dumps(checks,ensure_ascii=False),
 'metrics.csv包含收益、年化、波动率、Sharpe、Alpha/Beta、最大回撤与两种修复天数、换手率、调仓次数及尾部损失。monthly_states.parquet记录逐月信号与未来观察标签；plans.npz、protocol.json、rolling_inference.csv、state_asset_diagnostics.csv保留研究依据。',
 '![弱市研究](weak_market_response.png)']
 (OUT/'弱市处理的风险与机会成本.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
 plot(m,monthly,states)
 print(rolling.round(5).to_string(index=False));print('REPORT READY',flush=True)

def plot(m,monthly,states):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(15,10))
 rules=['passive500','all_low_half','all_low_cash','down20_cash','down20_60_cash']
 annual=m[(m.cost=='standard')&m.test.str.fullmatch(r'202\d')&m.rule.isin(rules)]
 annual.pivot(index='test',columns='rule',values='net_return').reindex(columns=rules).rename(columns=LABELS).mul(100).plot.bar(ax=axes[0,0]);axes[0,0].set(title='独立1万元年度：避险与反弹机会成本',ylabel='收益率 %',xlabel='2026为年内');axes[0,0].legend(fontsize=7)
 a=states[states.asset.eq('original_gross')].set_index('state').reindex(STATES)
 axes[0,1].bar(range(len(a)),a['mean']*100);axes[0,1].set_xticks(range(len(a)),['普涨','20/60日涨','20日跌60日涨','20日涨60日跌','20/60日跌'],rotation=15);axes[0,1].axhline(0,color='gray');axes[0,1].set(title='信号时的状态与下一月目标组合毛收益',ylabel='平均收益 %')
 for j,r in enumerate(a.itertuples()):axes[0,1].text(j,r.mean*100+(.15 if r.mean>=0 else -.4),f'n={r.n}',ha='center',fontsize=8)
 nav=pd.read_parquet(OUT/'daily_nav.parquet')
 for rule in rules[:3]:axes[1,0].plot(nav.index,nav['standard_'+rule]/10000,label=LABELS[rule])
 axes[1,0].set(title='2020–2026连续净值：仓位取舍',ylabel='初始净值=1');axes[1,0].legend(fontsize=8)
 low=states[states.state.ne('high_breadth')].pivot(index='state',columns='asset',values='mean').reindex(['low_up20_up60','low_down20_up60','low_up20_down60','low_down20_down60'])
 low[['original_gross','gold_next','govbond_next']].rename(columns={'original_gross':'低波股票ETF','gold_next':'黄金ETF','govbond_next':'国债ETF'}).mul(100).plot.bar(ax=axes[1,1]);axes[1,1].set_xticklabels(['20/60日涨','20日跌60日涨','20日涨60日跌','20/60日跌'],rotation=15);axes[1,1].set(title='资产观察：毛收益代理，非净策略回测',ylabel='下一月平均收益 %',xlabel='非普涨状态');axes[1,1].legend(fontsize=8)
 for ax in axes.flat:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'weak_market_response.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
