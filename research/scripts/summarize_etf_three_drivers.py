"""Research report: three observable evidence types, not causal regime labels."""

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
import matplotlib.dates as mdates
from matplotlib import font_manager
from research_etf_three_drivers import ROOT,OUT,INDEX

LABEL={'159930.SZ':'中证能源','515220.SH':'煤炭','512980.SH':'传媒','515050.SH':'5G通信','159766.SZ':'旅游主题','515250.SH':'新能源汽车'}
KINDS={'earnings':'盈利增速改善','price_expansion':'上涨扩散、未获盈利确认','repair':'前跌后涨修复'}
def table(df):
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 m=pd.read_parquet(OUT/'driver_panel.parquet');s=pd.read_csv(OUT/'driver_summary.csv');pair=pd.read_csv(OUT/'paired_common_candidates.csv')
 audit=json.loads((OUT/'audit.json').read_text());coverage=pd.read_csv(OUT/'coverage.csv')
 coverage.etf=coverage.etf.map(LABEL)
 for c in ['financial_coverage','price_coverage']:coverage[c]=coverage[c].map(lambda x:f'{x:.1%}')
 coverage.columns=['代理ETF','信号数','平均财务有效权重覆盖','平均价格有效权重覆盖']
 headline=s[s.coverage.eq(60)].copy()
 view=headline[['kind','scope','observations','months','mean','ci_low','ci_high','year2022','year2023','year2024']].copy()
 view.kind=view.kind.map(KINDS);view.scope=view.scope.map({'all':'全部行情','low':'低广度'})
 for c in ['mean','ci_low','ci_high','year2022','year2023','year2024']:view[c]=view[c].map(lambda x:'无样本' if pd.isna(x) else f'{x:.2%}')
 view.columns=['证据','市场','行业月数','覆盖月份','下期平均毛收益','区间下限','区间上限','2022均值','2023均值','2024均值']
 pv=pair.copy()
 pv.feature=pv.feature.map({'earnings_60':'盈利改善有减无','internal_breadth':'内部广度过半减未过半','repair':'前跌后涨减非修复'})
 pv.scope=pv.scope.map({'all':'全部行情','low':'低广度'})
 for c in ['mean','ci_low','ci_high']:pv[c]=pv[c].map(lambda x:f'{x*100:+.3f}')
 pv.columns=['同候选池比较','市场','可配对月份','平均差百分点','区间下限','区间上限']
 examples=[]
 for year,etf in [(2022,'159930.SZ'),(2022,'515220.SH'),(2023,'512980.SH'),(2023,'515050.SH')]:
  g=m[m.entry.dt.year.eq(year)&m.etf.eq(etf)]
  examples.append(dict(年份=year,代理=LABEL[etf],信号数=len(g),盈利改善次数=int(g.earnings_60.sum()),价格扩散但无盈利确认次数=int(g.price_expansion_60.sum()),修复次数=int(g.repair.sum())))
 text=f'''# 三类行情驱动：从解释框架走向历史证据

研究日期2026-11-12。新下载历史指数成分权重、成分股公告日财务指标和复权价格；原实盘规则不变。试点为能源、煤炭、传媒、5G通信、旅游、新能源汽车六个ETF，观察2022—2024三个年份，不代表整个市场。先登记protocol.json及paired_protocol.json，再计算收益。

## 新数据与权限

历史基金持仓接口fund_portfolio、申万行业估值接口sw_daily没有账户权限；财务指标和指数历史权重可用。因此采用ETF基准指数的历史成分研究，不拿今天成分回填历史，也不假装取得基金真实历史持仓。各指数取得14个季度月末快照，共{audit['stocks']}只历史成分股；下载财务{audit['downloaded_financials']}只、股票复权价格{audit['downloaded_stock_prices']}只，构成{audit['signal_rows']}个行业月观察。

使用的权重必须早于信号日至少31个自然日，取满足该条件的最近快照，超过180日不用。权重接口只有交易日期，没有公告时刻，31日缓冲是保守近似，不能替代真正带发布时间的历史档案。季末快照也无法精确还原月中调整；指数成分不等于ETF实际持仓。

财务仅用ann_date严格早于信号日、end_date不晚于ann_date的记录，同一报告期取当时可得的最新公告；同日公告留到后续信号。接口历史数据可能存在更正回填、重复版本或公告日期质量问题，所以本研究是按可用日期字段控制的历史近似，不声称达到不可修订档案级别。字段含义见[Tushare财务指标文档](https://tushare.pro/document/2?doc_id=79)，成分权重字段见[Tushare指数权重文档](https://tushare.pro/document/2?doc_id=96)。

{table(coverage)}

## 严格定义：研究证据，不强行给行情定因果标签

**盈利增速改善证据。** 对每只历史成分股，取信号日前已披露的最新报告的归母净利润同比增速g，以及它相对上一季度报告的同比增速变化Δg。对g、Δg均有效的股票，计算有效成分股数量口径的中位数；仅在其历史快照权重覆盖≥60%时使用。中位g>0且中位Δg>0，记为盈利改善证据。40%、80%覆盖作敏感性诊断，不择优替换60%。

这里Δg不是利润环比；同比增速中位数不等于行业利润总额增长，也不保证所有公司已盈利。亏损基数、非经常性损益和累计报告口径会影响增速。行业增长被市场提前定价时，已公布财报改善也未必带来下一期上涨。该证据仅接近“景气兑现”，不等同完整景气判断。

**价格扩散、未获盈利确认。** ETF最近20日上涨且A>0；历史成分股最近20日上涨权重占有效价格权重至少50%；价格及财务覆盖均≥60%；但没有上述盈利改善证据。缺失财务不会被自动归入此类。这接近“价格先行、盈利尚未确认”，不能据此断言是题材炒作，更没有直接计算估值重估幅度。分红价值行情也可能落入其中。

**前跌后涨修复。** 最近20日ETF收益>0，而此前不重叠40日收益<0。该标签不预先断定修复会失败，也不使用未来收益判断真假。

三类不是互斥的经济学状态。一个行业可以同时有盈利改善与价格修复；分类是可检验的证据轴，而非事后讲故事的唯一原因。A仍使用原模型；在原候选行业代表中无法计算该固定ETF的A时，不将其纳入要求A的价格扩散与共同候选池。

## 下一期表现

下一期指月末信号后的首交易日收盘至下次首交易日收盘，使用原数据中的ETF复权收益。先对同月被标记行业等权平均，再按月份平均，避免行业数多的月份主导结果。95%描述区间按36个月历的6个月循环区块抽样5000次；不同指数成分重叠、财报持续多月不变，观察值并不独立。

{table(view)}

以上是毛收益诊断，不是可执行策略回测。六个固定ETF、各类不同时间覆盖、机会集差异都可能造成均值差异，不能仅比较三类平均值就宣称找到了有效择时器。2024是同样被研究过的历史扩展检查，不是真正全新样本外。

## 进一步控制：相同候选条件内比较

统一要求最近20日上涨、A>0、财务覆盖≥60%，再在同月同时有两类行业时作差。内部广度比较另要求价格覆盖≥60%。这样比直接比较不同群体更接近增量信息检验，但仍未控制具体行业、规模、波动与估值暴露。

{table(pv)}

盈利改善有减无仅有5个可配对月份，均差-6.06个百分点，描述区间虽未跨零，但样本和行业构成极少，不能反向推出“业绩差更值得买”。内部广度比较只有6个月，均差+2.45个百分点；修复比较只有7个月，均差-2.34个百分点，后二者区间跨零。区块抽样不能凭空增加原始样本信息；区间没有覆盖全部历史研究和多次试验的选择偏差。本轮未把这些标记组合为策略或重新优化门槛。

## 2022与2023的案例记录

{table(pd.DataFrame(examples))}

次数可以重叠，不能相加为总月份。标签只告诉我们信号日可观察到什么证据，不能把“某次没有盈利改善证据”解释成该行业没有基本面逻辑，也不能从能源、煤炭的重叠成分推断出两个独立规律。逐月利润增速、变化、内部广度、覆盖和下一期收益已保存driver_panel.parquet供复核。

一个直接观察到的差异是：2022能源的已披露利润同比中位数持续为正；2023传媒早期的价格上涨、成分上涨扩散则领先于已披露利润同比中位数转正。它支持把“利润已改善”和“价格先行”分开记录，不证明市场上涨的唯一原因，也不证明后者是假行情。已披露增长、未来预期及价格变化之间的先后关系值得进一步研究。

## 当前研究边界

这轮增加了此前价格和成交量之外的两类信息：已公告的利润增长、历史成分内部扩散。能否分开“持续上涨”和“短暂反弹”，仍须看共同候选池配对、跨年份一致性与更长独立历史，而不能凭分类名称决定。

尚未取得未来盈利预期修正、订单、商品库存或估值变动分解，故不将本报告称为完整的景气/主题因果识别。ETF资金净流入也没有在本轮得到验证。下一阶段应针对样本和证据最薄弱处补数据，而不是把本轮均值最高的类别直接加入实盘。

本轮没有生成可交易组合，因此不编造手续费后收益、夏普或α/β；六个原对照账户的完整费用与风险结果仍见上一轮低广度报告。原策略及前向跟踪代码未改。

文件：raw为原始下载；index_weights.parquet为历史权重；asof_audit.parquet逐行保存公告日与权重快照时间；driver_panel.parquet为信号证据及标签；driver_summary.csv、paired_common_candidates.csv为统计；audit.json、checks.json为核验。

![三类证据研究](three_drivers.png)
'''
 (OUT/'三类行情驱动研究.md').write_text(text,encoding='utf-8')
 manifest=json.loads((ROOT/'etf_frozen_forward/manifest.json').read_text())
 assert hashlib.sha256((source_path('etf_frozen_tracking.py')).read_bytes()).hexdigest()==manifest['accounting_sha256']
 a=pd.read_parquet(OUT/'asof_audit.parquet');assert (a.ann_date<a.signal).all();assert ((a.signal-a.snapshot).dt.days>=31).all()
 assert not ((m.price_expansion_60)&m.financial_coverage.lt(.6)).any()
 (OUT/'checks.json').write_text(json.dumps(dict(frozen_live_intact=True,announcement_dates_verified=True,weights_lagged=True,missing_financials_not_theme=True),indent=2),encoding='utf-8')
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(16,10));fig.patch.set_facecolor('#f5f7fb')
 h=headline[headline.scope.eq('low')]
 y=np.arange(len(h));ax[0,0].errorbar(h['mean']*100,y,xerr=np.vstack([(h['mean']-h.ci_low)*100,(h.ci_high-h['mean'])*100]),fmt='o',capsize=5)
 ax[0,0].set_yticks(y,[KINDS[k] for k in h.kind]);ax[0,0].axvline(0,color='gray');ax[0,0].set(title='低广度：有该证据的下一期收益',xlabel='每月平均毛收益（%），非配对比较')
 p=pair[pair.scope.eq('low')]
 if len(p):
  names={'earnings_60':'盈利改善有减无','internal_breadth':'内部上涨广度过半减未过半','repair':'前跌后涨减非修复'}
  y=np.arange(len(p));ax[0,1].errorbar(p['mean']*100,y,xerr=np.vstack([(p['mean']-p.ci_low)*100,(p.ci_high-p['mean'])*100]),fmt='o',capsize=5)
  ax[0,1].set_yticks(y,[names[k] for k in p.feature]);ax[0,1].axvline(0,color='gray');ax[0,1].set(title='相同上涨候选池内的配对比较',xlabel='下一期毛收益差（百分点）')
 for i,(etf,year) in enumerate([('159930.SZ',2022),('512980.SH',2023)]):
  g=m[m.etf.eq(etf)&m.entry.dt.year.eq(year)].sort_values('entry');a0=ax[1,i];a1=a0.twinx()
  a0.plot(g.entry,g.profit_yoy_median,color='#227c9d',label='已披露利润同比中位数');a0.axhline(0,color='gray',lw=.6)
  a1.plot(g.entry,g.internal_breadth*100,color='#d28a2e',label='内部上涨权重比例')
  a0.set(title=f'{year} {LABEL[etf]}｜公告日可见的证据',ylabel='归母净利同比中位数（%）');a1.set_ylabel('内部上涨比例（%）');a1.set_ylim(0,100)
  a0.legend(loc='upper left',fontsize=8);a1.legend(loc='upper right',fontsize=8)
  a0.xaxis.set_major_locator(mdates.MonthLocator(interval=2));a0.xaxis.set_major_formatter(mdates.DateFormatter('%m月'))
  a0.set_xlabel('持仓起始月；证据截至上月末信号日')
 for a0 in ax.flat:a0.grid(alpha=.2);a0.set_facecolor('white')
 fig.suptitle('盈利改善、价格扩散与修复｜六ETF、2022—2024试点\n按历史成分与公告日研究，暂不作为实盘规则',fontsize=16)
 fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'three_drivers.png',dpi=145);plt.close(fig)
 print('REPORT',OUT/'三类行情驱动研究.md',flush=True)

if __name__=='__main__':main()
