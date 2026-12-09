"""Readable evidence report for the forecast-revision feasibility study."""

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
from research_etf_expectations import OUT

def main():
 checks=json.loads((OUT/'stock_pilot_checks.json').read_text(encoding='utf-8'))
 coverage=pd.read_csv(OUT/'coverage.csv');paired=pd.read_csv(OUT/'stock_paired.csv')
 reg=pd.read_csv(OUT/'stock_regressions.csv');sub=pd.read_csv(OUT/'stock_subgroups.csv')
 m=pd.read_parquet(OUT/'stock_pilot_panel.parquet');p=m[m.lag.eq(1)]
 status=json.loads((OUT/'download_status.json').read_text(encoding='utf-8'))
 def pct(x):return '缺样本' if not np.isfinite(x) else f'{x*100:+.2f}%'
 def pp(x):return '缺样本' if not np.isfinite(x) else f'{x*100:+.2f}个百分点'
 def table(frame,columns):
  lines=['| '+' | '.join(columns.values())+' |','| '+' | '.join(['---']*len(columns))+' |']
  for r in frame.to_dict('records'):
   lines.append('| '+' | '.join(str(r[k]) for k in columns)+' |')
  return '\n'.join(lines)
 chosen=paired[paired.lag.eq(1)&paired.scope.eq('low')].copy()
 labels={'up':'盈利预期上调 vs 未上调','unpriced':'上调且前期涨幅相对较小 vs 其余'}
 chosen['test']=chosen.flag.map(labels);chosen['period_name']=chosen.period.map({'prior':'之前20个交易日','next':'下一持有月'})
 chosen['value']=chosen.spread.map(pp);chosen['interval']=[f'[{pp(a)}, {pp(b)}]' for a,b in zip(chosen.ci_low,chosen.ci_high)]
 controlled=reg[reg.controls.astype(bool)&reg.lag.eq(1)&reg.scope.eq('low')&reg.feature.eq('up_num')]
 primary=chosen[chosen.flag.eq('up')&chosen.period.eq('next')]
 result=primary.iloc[0] if len(primary) else None
 accepted=coverage[(coverage.lag.eq(1))]
 lines=['# 盈利预期修正：第一轮可行性检验','',
 '本轮只研究盈利预期变化是否包含价格之外的信息，没有修改广度择势策略或每日看板。它是小样本历史机制检验，不是可以实盘的新策略回测。','',
 '**当前结论：尚未证实“低广度时买盈利预期改善、价格尚未上涨的行业”有效，也没有足够数据否定这个想法。股票层面的部分连续回归存在正向关系，但行业覆盖不足、样本窄和历史版本风险使其尚不具备策略依据。**','',
 '## 数据范围与边界','',
 f'- 接口先后实际返回每分钟一次、每小时10次的调用限制，下载在小时额度耗尽后已停止，没有继续后台请求。本轮计划六只历史主要成分股，成功补齐{status["completed_stocks"]}只；完整历史成分股集合为381只。',
 '- 本批三只股票是中国神华、分众传媒、宁德时代。神华同时出现在能源和煤炭成分中，股票观察只保留一份，没有将其重复计作两个独立样本。',
 f'- 有效股票月记录覆盖{checks["earliest"]}至{checks["latest"]}，共{checks["stocks"]}只股票、{checks["months"]}个月；1日与5日延迟合计{checks["stock_month_rows"]}条，两个延迟不是独立样本。',
 '- 样本选择按六个指数全历史平均成分权重决定，未使用收益挑选，但仍属于事后确定覆盖范围；不等于当时可实施的选股规则。每个股票月仍必须满足当时滞后可知的行业成员条件。',
 '- 六类行业分别为能源、煤炭、传媒、5G通信、旅游、新能源汽车，不能代表全部行业。能源与煤炭的股票也可能重叠。',
 '- 历史成分权重延迟31天使用、最旧180天；这是保守近似，未取得成分公布时点档案。',
 f'- 在主要1日延迟定义下，行业月预测覆盖达到60%的记录仅有{int(accepted.pass60.sum())}条；达到40%的记录{int(accepted.pass40.sum())}条。不能把下文的股票结果直接解释为行业ETF选取有效。','',
 '## 计算定义','',
 '1. 每个月信号日t，固定预测目标为下一日历年度的全年净利润，例如2022年任一信号都比较2023Q4，而不是把不同年度盈利直接比较。信号前20个市场交易日记作t₀。',
 '2. 对每只股票、每一家券商、同一个预测年度，分别在t与t₀寻找最近一份已可用且距截点不超过180天的报告。主检验使用报告日期≤截点前1个日历日；敏感性检验使用前5日。同一家券商同一天的重复预测取中位数。',
 '3. 设两次预测为F新、F旧，单家机构修正值：q=2×(F新−F旧)/(│F新│+│F旧│)。两者都为0时q=0。这是对称变化率，跨盈亏零点不会因旧值接近0而无穷大。',
 '4. 股票修正值Q为匹配券商q的中位数，至少两家券商。没有更新的旧预测变化为0；没有足够匹配预测属于缺失，不能填0。Q>10⁻¹²视为上调。不同券商名称未事后合并。',
 '5. 行业修正值为已覆盖成分股Q按历史成分权重归一化后的均值，同时单独计算覆盖率。覆盖不足时不强行产生行业信号。',
 '6. “价格尚未充分反应”仅用一个待检验代理：Q>0且过去20日相对沪深300收益不高于同月可观察股票的中位数。它不等于证明低估。ETF层面的同类定义采用ETF过去20日收益的同月中位数。','',
 '## 股票小样本结果','',
 '下表比较同一个月上调组与对照组的平均收益差，再对月份等权平均；两组必须同月都存在。收益先减去同期沪深300价格收益，属于简单超额收益，不能称为回归Alpha。之前20日和下一持有月长度也不保证相同。','',
 table(chosen,{'test':'比较','period_name':'时间','months':'可配对月份','value':'平均收益差','interval':'95%区间'}),'',
 '置信区间采用5000次、6个月循环分块重采样，保留月内股票相关性。多个定义、分组和敏感性结果均属探索检验，未按显著性选择最优规则，也未宣称多重检验后的发现。','']
 if len(controlled):
  r=controlled.iloc[0]
  lines += [f'控制过去20日超额收益、股票固定效应和月份固定效应后，低广度样本中“上调”对应下一月收益差为{pp(r.coef)}，95%区间[{pp(r.ci_low)}, {pp(r.ci_high)}]。标准误按月份聚类。该回归使用全样本作机制诊断，不能当成前向训练的预测器；也未完整剥离时变风格暴露。','']
 delay=paired[paired.lag.eq(5)&paired.scope.eq('low')&paired.flag.eq('up')&paired.period.eq('next')]
 if len(delay):
  r=delay.iloc[0];lines += [f'把信息可用时间进一步推迟至报告日期后5个日历日，对应配对差为{pp(r.spread)}，{int(r.months)}个月，95%区间[{pp(r.ci_low)}, {pp(r.ci_high)}]。延迟几天不能消除跨年历史回填风险。','']
 continuous=reg[reg.controls.astype(bool)&reg.lag.eq(1)&reg.scope.eq('low')&reg.feature.eq('revision')]
 if len(continuous):
  r=continuous.iloc[0]
  lines += [f'补充结果：用连续修正幅度而非“上调/未上调”分类时，控制前期涨幅和股票、月份效应后的系数为{r.coef:.3f}，95%区间[{r.ci_low:.3f}, {r.ci_high:.3f}]。这条正向关系值得保留为线索，不能因为主要分类检验不显著而省略。',
   '但剔除宁德时代或2021年后，该连续关系的95%区间又跨过零；少量股票和年份造成估计不稳定，不能将它包装成已经确认的独立收益机制。完整结果见stock_continuous_subgroups.csv。',
   '在信号前已经有较大相对涨幅，最多说明预测修正与已有价格信息重叠；本轮不能识别“预测追随价格”还是二者同时响应其他信息。高低广度交互项也未显示清晰差异，不能宣称该线索在弱市尤其有效。','']
 lines += ['## 一致性检查','',table(sub.assign(value=sub.spread.map(pp)),{'group':'年份或剔除股票','months':'可配对月份','value':'下一月平均收益差'}),'',
 '## 为什么暂时不能据此替换低波配置','',
 '- 最重要的限制是股票覆盖太窄，尚未完成行业层面的验证，不能把几只主要成分股当成整个ETF。',
 '- 有研报日期不代表持有不可修改的历史版本。数据更新时间字段包含晚于研报日期的历史回填；可能仅为入库，也可能涉及更正，当前接口无法判定。报告日期延迟和成分权重延迟不能完全修复这个问题。',
 f'- 本批数据库更新时间范围为{checks["create_time_min"]}至{checks["create_time_max"]}。保留原始文件供核查，不把它误当首次公开时间。',
 '- 预测可能追随股价，券商覆盖也不随机；固定效应和过去涨幅控制不能完全解决选择偏差或证明因果。',
 '- 本轮未检验独立估值因子：研报自带PE不等于一致口径、当时可知的ETF估值。盈利预期和估值错配是两个问题，不应混在一起宣布验证成功。',
 '- 没有完整行业持仓和实际交易账户，因此不编造含费用收益、年化波动、夏普、Alpha/Beta、最大回撤、修复期、换手率或调仓频率。它们应在具备可执行ETF规则后，按已有成本与国债利率约定统一计算。','',
 '## 后续优先级','',
 '先补足行业覆盖并核对历史版本可用性，再重复同月配对、逐年和剔除行业检验。若加入过去涨幅控制后、推迟信号后或换行业后就不成立，应停止把它作为独立配置依据。只有行业层面仍保留稳定信息，才进入含交易成本的ETF组合回测。','',
 '原策略和看板保持冻结。早期2010年行业指数的价格数据不能替代当时成分股的历史盈利预测，本轮也没有冒充完成2010年以来的检验。','',
 '数据说明：[Tushare卖方盈利预测接口](https://tushare.pro/wctapi/documents/292.md)。原始数据、协议、覆盖率、同月配对、回归和逐组检验均保存在本目录。','',
 '![覆盖范围与前后收益差](forecast_revision_pilot.png)','']
 (OUT/'盈利预期修正_初步验证.md').write_text('\n'.join(lines),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
 a=axes[0,0];g=p.groupby('entry').agg(stocks=('code','size'),up=('up','sum'));a.plot(g.index,g.stocks,label='可比较股票数');a.plot(g.index,g.up,label='上调股票数');a.legend();a.set_title('股票样本覆盖：并非ETF全市场');a.set_ylim(bottom=0)
 a=axes[0,1];c=pd.read_parquet(OUT/'forecast_panel.parquet');c=c[c.lag.eq(1)];
 for etf,z in c.groupby('etf'):a.plot(z.entry,z.coverage,label=etf,alpha=.8)
 a.axhline(.6,color='black',linestyle='--',label='主要覆盖门槛60%');a.legend(fontsize=8,ncol=2);a.set_ylim(0,1);a.set_title('行业月：匹配预测的成分权重覆盖率')
 a=axes[1,0];v=paired[paired.lag.eq(1)&paired.flag.eq('up')&paired.scope.isin(['all','low','high'])].copy();v['label']=v.scope.map({'all':'全样本','low':'低广度','high':'高广度'})+' / '+v.period.map({'prior':'过去','next':'下一月'})
 x=np.arange(len(v));a.errorbar(x,v.spread*100,yerr=np.maximum(0,np.vstack([v.spread-v.ci_low,v.ci_high-v.spread]))*100,fmt='o',capsize=4);a.axhline(0,color='grey');a.set_xticks(x,v.label,rotation=30,ha='right');a.set_ylabel('收益差 / 百分点');a.set_title('上调组−未上调组：同月比较与95%区间')
 a=axes[1,1];v=sub[~sub.group.str.startswith('omit_')].copy();a.bar(v.group,v.spread*100,color=['#217a63' if t>=0 else '#b44b4b' for t in v.spread]);a.axhline(0,color='grey');a.set_xticks(np.arange(len(v)),[f'{r.group}\nn={int(r.months)}' for r in v.itertuples()]);a.set_title('低广度逐年：上调组下一月收益差（n为配对月数）');a.set_ylabel('百分点')
 fig.suptitle('盈利预期修正第一轮：历史小样本诊断，不是净值回测',fontsize=16)
 fig.savefig(OUT/'forecast_revision_pilot.png',dpi=150);plt.close(fig)
 print('REPORT',OUT/'盈利预期修正_初步验证.md',flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
