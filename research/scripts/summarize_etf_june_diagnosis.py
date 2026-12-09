"""Explain recent losses, cost mechanics and controlled remedies without changing live rules."""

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

import json,hashlib
import numpy as np
import pandas as pd
from research_etf_june_diagnosis import OUT,ROOT,PERSONAL

LABELS=dict(dashboard='看板现行方案',passive500='此前保留的小额过滤',no_minimum='假设无最低佣金',zero_cost='假设零交易费用',half_low='非普涨低波半仓',cash_low='非普涨现金',rollover_cash='上涨转弱时现金',repair_half='未修复半仓/修复满仓',low3='低波只持3只',momentum5='非普涨追20日涨幅前5',gold_half='非普涨半仓黄金',market_buyhold='沪深300ETF买持',gold_buyhold='黄金ETF买持')
def table(frame,cols,pct=(),money=()):
 d=frame[cols].copy()
 if 'variant' in d:d.variant=d.variant.map(LABELS)
 for c in pct:d[c]=d[c].map(lambda x:f'{100*x:.2f}%')
 for c in money:d[c]=d[c].map(lambda x:f'{x:.2f}')
 if 'sharpe' in d:
  d['sharpe']=[('—' if str(v)=='非普涨现金' else f'{x:.2f}') for v,x in zip(d.variant,d.sharpe)]
 for c in ['beta','turnover']:
  if c in d:d[c]=d[c].map(lambda x:f'{x:.3f}')
 return d.to_markdown(index=False)

def main():
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
 assert all(hashlib.sha256(__import__('pathlib').Path(p).read_bytes()).hexdigest()==h for p,h in protocol['inputs'].items()),'研究输入已改变，不能混用新旧截止日'
 m=pd.read_csv(OUT/'candidate_metrics.csv');sector=pd.read_csv(OUT/'sector_attribution.csv');monthly=pd.read_csv(OUT/'calendar_month_attribution.csv');states=pd.read_csv(OUT/'monthly_states.csv');rank=pd.read_csv(OUT/'initial_pool_hindsight_ranking.csv')
 stats=json.loads((PERSONAL/'summary.json').read_text(encoding='utf-8'));checks=json.loads((OUT/'checks.json').read_text())
 assert checks['attribution_daily_exact'] and checks['dashboard_daily_nav_parity']
 net=stats['final']-10000;fees=stats['fees'];pnl=net+fees
 assert np.isclose(sector.pnl.sum(),net) and np.isclose(sector.fees.sum(),fees)
 # Read prior predeclared candidate contexts; do not silently extend their endpoint.
 old=[]
 mappings=[('research/results/research_etf_weak_market_response_results/metrics.csv',{'passive500':'passive500','all_low_half':'half_low','all_low_cash':'cash_low'}),
  ('research/results/research_etf_weak_transitions_results/metrics.csv',{'no_repair5_half':'repair_half'}),
  ('research/results/research_etf_weak_transitions_results/rollover_control/metrics.csv',{'rollover_cash':'rollover_cash'})]
 for path,map_ in mappings:
  a=pd.read_csv(ROOT/path)
  a=a[(a.cost=='standard')&a.test.isin(['full','2022','2023','2024'])&a.rule.isin(map_)]
  for r in a.to_dict('records'):r['variant']=map_[r['rule']];r['source']=path;old.append(r)
 old=pd.DataFrame(old);old.to_csv(OUT/'historical_candidate_context.csv',index=False,encoding='utf-8-sig')
 # Same Jan-start account before and after June; unlike comparing separate resets.
 annual=ROOT/'research/results/research_etf_tilt_grid_annual_results_10000/daily_nav.parquet'
 year=pd.read_parquet(annual).query("rule=='tilt_500' and years=='2026'").set_index('date').value.sort_index()
 boundary=year.loc[:'2026-05-31'].iloc[-1]
 year_context=dict(account='Earlier January-start independent account; own starting capital/lots, endpoint from saved annual ledger.',may_end_value=float(boundary),may_end_return=float(boundary/10000-1),end=str(year.index[-1].date()),end_value=float(year.iloc[-1]),post_may_account_return=float(year.iloc[-1]/boundary-1))
 (OUT/'year_start_context.json').write_text(json.dumps(year_context,ensure_ascii=False,indent=2),encoding='utf-8')
 # Explicit execution costs by scheduled trade date, including the synthetic terminal liquidation.
 trades=pd.read_parquet(PERSONAL/'trades.parquet')
 costs=trades.groupby('date').agg(orders=('code','size'),fees=('fee','sum'),notional=('price_or_action_cash',lambda x:0.))
 costs['notional']=(trades.signed_shares.abs()*trades.price_or_action_cash).groupby(trades.date).sum();costs.to_csv(OUT/'execution_cost_dates.csv',encoding='utf-8-sig')
 current=m[m.capital.eq(10000)]
 benchmark=current[current.variant.isin(['dashboard','market_buyhold','gold_buyhold'])]
 alternatives=current[~current.variant.isin(['market_buyhold','gold_buyhold'])]
 prior=old[old.test.eq('full')]
 # Raw cash Sharpe from varying excess rates has a near-zero denominator: retain in CSV, do not interpret.
 text=['# 2026年6月以来表现不佳：归因、市场背景与改进对照',
 f"研究日期2026-11-13；行情截至{checks['end']}。这是从6月1日空仓、1万元起步的策略模拟账户，不是个人券商账户的实际盈亏。每日看板、信号和实盘执行代码均未改动。",
 '## 结论',
 f'这段确实没有实现正收益：净亏{-net:.1f}元，收益{stats["net_return"]:.2%}。主要是低波防守分支持续运行，而其微弱的价格/分红表现不足以覆盖1万元账户的最低佣金。相对同期沪深300ETF，防御有作用；绝对收益仍然令人失望，两种评价应同时保留。',
 '## 一、先把损失分清楚',
 f'实际成交路径的精确恒等式：价格与分红损益 {pnl:+.1f}元 − 佣金 {fees:.1f}元 = 净损益 {net:+.1f}元。205元佣金约等于净亏损绝对值的72.5%。这只是会计拆分，不能当作费用的完整因果贡献，因为省下的费用会改变现金、可买份额和后续收益。',
 '实际共41笔交易，其中最后一天模拟清仓5笔、费用25元。若只按期末持仓市值观察、尚未执行这次清仓，账面价值约9742.4元、收益−2.58%；看板按约定显示清仓后的9717.4元、−2.83%。这不是把真实账户清仓，也不是统计错误。',
 table(monthly,['month','pnl','fees','price_dividend_pnl','net_return','end_value'],['net_return'],['pnl','fees','price_dividend_pnl','end_value']),
 '这里是自然月末记账，与看板逐月表一致。6月先亏5.41%，7月修复并盈利8.70%，8—10月再次消耗，11月截至12日只修复一部分。下一节按月初执行日至下月执行日观察，时间端点不同，收益不可直接与自然月表逐项相等。',
 '## 二、6月以来其实没有运行过普涨追强分支',
 table(states,['signal','entry','breadth','branch','industry_median_next','industry_width_next','lowvol_target_next','repair5'],['breadth','industry_median_next','industry_width_next','lowvol_target_next']),
 '六次信号的上涨广度分别约28.57%、37.04%、33.33%、51.85%、10.71%、18.52%，均低于原70%门槛。因此实际始终选择五个低波行业，各20%；A的持续相对强势排序没有参与这六次买入选择，普涨倾斜权重也没有生效。不能把这段亏损直接归结为A排序失效。',
 '原策略的主要收益来源集中在普涨追强分支，低波分支承担过渡和防守功能。这段市场长期没有提供原规则要求的普涨状态，收益发动机没有启动，防守分支却仍保持股票ETF满仓并月度交易。把防守默认等同于“每个月仍然有正收益”，正是需要修正的预期。',
 '年初盈利也不能替代你的起始区间。旧年初独立账户截至5月29日账面13182.6元、+31.83%；截至旧研究终点11月2日为12293.3元，5月末之后该账户账面跌约6.75%。这支持盈利主要在6月之前，不能用全年正收益说明6月入场也顺利。该旧账户带有之前持仓、不同资金和整数份额，终点也不同，不与当前6月空仓账户混比；不能把两个独立收益率直接相减当作前五个月贡献。',
 '## 三、市场并非完全没有机会，但机会很窄',
 table(benchmark,['variant','net_return','volatility','sharpe','alpha','beta','max_drawdown','fees'],['net_return','volatility','alpha','max_drawdown'],['fees']),
 '同样1万元、6月1日收盘买入并在11月12日模拟卖出，沪深300ETF买持约−15.18%、黄金ETF约−12.69%，均已计佣金、整手和清仓。现行方案−2.83%，相对沪深300ETF少亏约12.35个百分点，但相对现金零收益仍落后。这说明低波防守有效缓冲了部分下跌，未能产生足够的绝对回报。',
 table(rank.head(8),['code','name','buyhold_price_return'],['buyhold_price_return']),
 f'在6月开始时已经合格的{len(rank)}个行业代表中，完整区间复权价格上涨的仅{int(rank.buyhold_price_return.gt(0).sum())}只：银行代表约+12.74%、创新药代表约+8.72%。这是起点已知池的事后涨跌排名，不是事前可知名单，也不意味着每个自然月只有这两个行业上涨。',
 '## 四、到底哪些持仓拖累了账户',
 table(sector,['code','name','pnl','fees','price_dividend_pnl'],money=['pnl','fees','price_dividend_pnl']),
 '主要负贡献是钢铁−211.8元、环保−195.4元、建材−171.2元、旅游−145.7元、现代物流−142.6元；银行+221.4元、酒ETF+230元、另一只运输ETF+124元形成抵消。',
 '这些是实际持有时段的净损益，不等于该ETF从6月一直买持的收益。例如酒ETF整段价格下跌，但策略持有的7月窗口有正贡献。同一粗行业标签也不等于同一跟踪指数，现代物流与全指运输不能简单当成可无损互换的基金。',
 '“低波”只是信号日前20日相对其他行业波动较小，并非资产保本承诺；低波名单仍可能包括钢铁、建材、证券等周期或权益敏感行业。实际组合Beta约0.255，说明平均市场暴露已经较低，但行业风险和费用仍足以使账户亏损。年化Alpha约+3.52%只是相对市场回归截距，不是这段实际赚了3.52%，更不是A因子本身的收益。',
 '## 五、费用为什么对1万元尤其重要',
 '每只目标约2000元，最低5元佣金相当于单边0.25%，完整买卖一轮约0.5%；半仓时每只约1000元，往返最低费约1%。降低仓位不一定减少订单数，费用也不会随仓位自动减半。换手3.56倍为买卖成交额合计/(2×平均净值)，含建仓和最后清仓，非年化。',
 table(costs.reset_index(),['date','orders','fees','notional'],money=['fees','notional']),
 '## 六、同区间逐项验证改法',
 table(alternatives,['variant','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','orders'],['net_return','cagr','volatility','alpha','max_drawdown'],['fees']),
 '所有候选均只用原月末当时数据，普涨分支不变；资产买持基准只买一次、卖一次。无最低费/零费用仅作假设对照，不代表你的券商提供这种费率。现金收益仍按统一口径取0；现金不显示夏普，因为收益零波动，逐日无风险率变化会令超额收益比率出现巨大而无实际解释价值的数值，原始统一函数输出保留在CSV供审计。',
 '1. 此前保留的小额过滤：收益改善至−2.41%，费用205→180元，仍亏。说明可以减少摩擦，不能代替收益来源。',
 '2. 取消最低费假设：仍按万五比例收费，收益约−1.19%；零费用仍约−0.84%。费用是重要原因，但不是唯一原因。重新模拟会改变份额与现金，所以零费用结果不必等于固定成交路径加回205元。',
 '3. 非普涨半仓：约−2.21%，最大回撤降至约3.79%，费用仍180元；主要改善风险，绝对收益仍未解决。非普涨现金在这六次信号全为0收益，也没有交易费用，但会有错过反弹的机会成本。',
 '4. 只持低波前三：费用降至110元，收益反而约−4.99%，说明不能只为省费用牺牲组合分散。',
 '5. 非普涨改追20日涨幅前五：约−25.43%、最大回撤约39.55%，明显更差。它只是一个原始动量对照，不等于所有趋势策略都无效，但足以反对根据事后上涨行业直接改成追涨。',
 '6. 半仓黄金：约−8.46%，更差。黄金在这段也跌，不能默认股票不涨时黄金一定能接替。',
 '7. 前次研究的“上涨转弱时持现金”在这六次信号没有触发，所以与保留过滤方案同为−2.41%。它主要应对前期上涨刚受损，不能解决当前这一段低广度持续弱势。',
 '8. 未见5日参与面修复时半仓、修复后满仓：近期约+1.38%，最大回撤约3.67%。它减轻6月、9—10月损耗，并保留7月低波组合的修复收益，是本段相对值得继续检验的候选。',
 '## 七、为什么不直接换成近期最好的一条',
 table(prior,['variant','start','end','net_return','sharpe','max_drawdown'],['net_return','max_drawdown']),
 '上表是此前研究的独立历史上下文，终点2026-11-02，与本次11月12日不同；不能将这些区间混写。5日参与面修复候选虽全期收益较好，但早期2010—2016行业指数未复现，换10日后收益优势明显减弱，剔除2022后对保留方案的累计收益优势消失。近期+1.38%不是新的样本外证明。',
 '非普涨现金在2022年保护更好，却在2024年错过很大一段修复。这是收益来源和风险承受的取舍，不能根据你开始投资后六个月的输赢，反向挑一个刚好最合适的参数。',
 table(m[(m.capital==100000)&m.variant.isin(['dashboard','passive500','no_minimum'])],['variant','capital','net_return','fees'],['net_return'],['fees']),
 '10万元只是固定费用机制对照，份额取整与后续资本路径也随资金改变；不据此建议增加本金来掩盖小资金执行问题。',
 '## 解决思路与优先级',
 '**第一，先解决确定的执行摩擦。** 保留目标比例未变的小额过滤候选，仍按约定万五、最低5元评价。后续更值得研究的是：低波行业的波动排名只发生轻微变化时，换一个行业是否值得支付整笔买卖佣金；将换仓成本放进防守组合决策，而不是先机械选前五、最后再扣费用。降低最低费只是机制对照，不能靠改变费用假设美化结果；也不能为了省费直接牺牲分散或扩大本金。',
 '**第二，把非普涨分支的任务改为明确的风险预算。** 满仓低波是现策略设计，不是必须遵守的市场规律。半仓、现金与参与面修复后恢复仓位应分别作为候选；若要追求绝对回报，允许没有经验证机会时不承担满仓股票ETF风险。先明确可接受的风险与反弹机会成本，再决定是否改规则。',
 '**第三，收益模块继续独立研究。** 银行与创新药等事后赢家说明仍有结构机会，但简单追涨本段更差；低广度行业强势延续的筛选需要同仓位对照和长历史验证。不能把更多复杂指标或回归模型默认当成改进。',
 '当前保留原看板与规则，不直接把近期最优候选写进实盘。下一步分开研究两件事：低波分支的整笔行业替换是否真的有价值；市场参与面能否可靠支持恢复风险仓位。后者已有窗口与早期样本反证，应优先扩样和跟踪新行情，避免反复调参来让这六个月变好看。',
 '## 核验与数据说明',json.dumps(checks,ensure_ascii=False),
 '逐日所有ETF净损益之和与看板每日净值变化相等；佣金逐笔对齐；另一账户内核复现当前看板全部日度净值；六次月末目标与现行选取函数一致。前一轮份额接口延迟不改变10月末已锁定的11月目标，最新报价使用11月12日实际价格，不是沿用11月11日。',
 '精确归因文件：daily_etf_pnl.parquet、sector_attribution.csv、calendar_month_attribution.csv；信号与市场：monthly_states.csv、industry_month_opportunities.csv、initial_pool_hindsight_ranking.csv；方案：candidate_metrics.csv、candidate_nav.parquet、historical_candidate_context.csv。完整风险、修复、换手和调仓指标保存在账户CSV中。',
 '![6月以来诊断](june_diagnosis.png)']
 (OUT/'6月以来策略表现诊断.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
 plot(m,sector,monthly,states,rank)
 print('YEAR CONTEXT',year_context,flush=True);print('REPORT READY',flush=True)

def plot(m,sector,monthly,states,rank):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(3,2,figsize=(15,14))
 monthly.set_index('month')[['price_dividend_pnl','fees']].assign(fees=lambda d:-d.fees).rename(columns={'price_dividend_pnl':'价格与分红','fees':'佣金'}).plot.bar(ax=axes[0,0]);axes[0,0].set(title='自然月损益：收益与费用',ylabel='元',xlabel='11月截至12日')
 a=sector.sort_values('pnl');colors=np.where(a.pnl.ge(0),'#b33d46','#198c72');axes[0,1].barh(a.name,a.pnl,color=colors);axes[0,1].set(title='实际持有期间：ETF净损益',xlabel='元')
 axes[1,0].plot(pd.to_datetime(states.entry),states.breadth*100,'o-',label='信号上涨广度');axes[1,0].axhline(70,color='gray',ls='--',label='原普涨门槛');axes[1,0].set(title='六次信号始终没有进入普涨追强',ylabel='上涨行业占比 %',ylim=(0,100));axes[1,0].legend(fontsize=8)
 picks=['dashboard','passive500','no_minimum','half_low','repair_half','low3','momentum5','gold_half','cash_low']
 a=m[m.capital.eq(10000)].set_index('variant').reindex(picks);axes[1,1].barh([LABELS[x] for x in picks],a.net_return*100);axes[1,1].set(title='固定方案近期净收益对照',xlabel='收益率 %');axes[1,1].axvline(0,color='gray',lw=.6)
 nav=pd.read_parquet(OUT/'candidate_nav.parquet')
 for code,label in [('dashboard','看板现行'),('market_buyhold','沪深300ETF买持'),('repair_half','参与面修复仓位候选')]:axes[2,0].plot(nav.index,nav['10000_'+code],label=label)
 axes[2,0].axhline(10000,color='gray',ls=':');axes[2,0].set(title='同起点1万元净值：相对防守与绝对亏损',ylabel='元');axes[2,0].legend(fontsize=8)
 values=[-(10000-9717.4)+205,-205,-(10000-9717.4)]
 axes[2,1].bar(['价格与分红','佣金','净损益'],values,color=['#607e9d','#dd9f48','#198c72']);axes[2,1].set(title='固定实际成交路径：总损益核对',ylabel='元')
 for ax in axes.flat:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'june_diagnosis.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
