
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
import json
import pandas as pd

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_monthly_turnover_candidates_results'

def main():
    text='''# 本轮因子筛选结论

目前最值得保留的候选是“行业相对下跌时的异常换手强度”。它在控制市值等变量后有稳定的正向收益排名相关性，但尚未形成可靠的账户超额收益。“低换手背景偶发放量”这条原先的直觉，本轮没有通过独立信息和组合增量检验。

## 候选一：下跌放量强度

每日定义如下：

- a = 当日换手率 ÷ 此前20个交易日平均换手率。
- L = max(log(a), 0)。只有高于自身近期常态的换手贡献强度，并非仅统计a≥1.5。
- e = 个股当日复权收益 − 排除自身的同行平均收益，至少4个有效同行。
- u = e ÷ 此前20日e的标准差。
- 因子 = 最近20日的 mean[L × max(−u, 0)]。

它反映“相对同行下跌与异常交易活跃同时发生”的累计程度；无法据此确认洗盘、主力行为或资金净流入。

在全候选行业里，控制市值、换手水平、波动、前5/20日收益、自身异常与异常频率后，行业内部分IC约+0.0255，HAC t=4.25。本轮六类单因子检验的BH校正q约0.00013，但这不校正之前多轮历史探索，不能视为样本外成功。

进一步加入“一般下跌强度”（没有异常换手加权）控制后，IC仍约+0.0244、t=4.07。把标准化日收益限制在±3以内后，IC约+0.0227、t=3.80；改用未标准化收益，约+0.0197、t=2.74。方向没有依赖一种波动标准化或少数极端日。

2020—2022与2023—2026两段控制后IC分别约+0.0140、+0.0344，前段证据较弱。整个持仓月中，前五日IC约+0.0023、t=0.27，第6日至月底约+0.0287、t=4.95。它更接近月内后段的相对修复线索，不支持直接改成下周反弹策略；此分段是诊断，尚未据此改变交易规则。

## 候选二：放量时相对上涨的过热程度

最近20日 mean[L × u] 为带方向的放量压力。该值越高代表放量时更倾向相对上涨；与下月行业内收益排名负相关，控制后IC约−0.0199、t=−2.80。加入一般下跌强度控制后约−0.0189、t=−2.63。

它适合继续研究为“避免追逐近期过热股票”的条件；简单反向选股未产生可信超额，不能直接把负相关翻成可交易收益。

## 从相关性到可交易收益，还有距离

先在信号日用市值、换手、波动、前期收益等现有信息剔除因子暴露，再根据剩余信号选股；此过程没有使用未来收益。另做了两种行业配置：全部有效行业各等权、每行业2股，以及旧五个低波动行业各20%、每行业4股。

|配置与方法|每轮20基点费用后的年化收益|
|---|---:|
|全部行业，行业内全持有|2.80%|
|全部行业，行业内低换手选股|3.82%|
|全部行业，按剔除控制后的下跌放量强度选股|4.53%|
|旧五个行业，行业内全持有|5.63%|
|旧五个行业，低换手选股|8.17%|
|旧五个行业，按剔除控制后的下跌放量强度选股|6.63%|

全部行业方案相对行业内全持有，月均多约0.141个百分点，t=1.10；相对低换手多约0.079个百分点，t=0.32。旧五行业方案仍未超过低换手。30基点情景下结论相近。以上年化为账户绝对收益，不是年化超额。

因此可以保留这两个候选，但尚没有充分证据用它们替换低换手基准。全行业IC较强、在五个低波行业里证据较弱，可能涉及行业条件或样本数量差异；不能直接断言旧行业选择限制导致失效。后续行业条件研究同样需要避免事后挑行业。

## 本轮淘汰或降级的思路

低换手背景偶发放量、缩量、放量价格滞涨、长期少放量后首次活跃，没有同时通过独立信息、跨期表现和组合增量检查。把六类因子全塞进年度岭回归，在相同候选池上年化5.94%，低于原模型加市值的6.78%和低换手的8.17%。没有理由因为因子更多就升级模型。

## 样本与执行边界

研究跨度2020年1月至2026年9月，新增因子的完整历史要求留下78个有效调仓月、21,092个候选股票月。2020年3月、2021年9月、2022年8月因固定行业里有效候选不足4只，不新增买入；可用资金留现金，受限未卖持仓仍保留。所有本轮对照执行相同处理。不能将本轮年化与上一轮81个月、不同候选池直接比较。

134个信号日市值数据已补齐，候选股票无市值匹配缺失。流通市值口径见[Tushare每日指标](https://tushare.pro/document/2?doc_id=32)。历史重述、历史成分/行业映射、合并换股与退市清算、停牌、最小手数、冲击成本仍未完整解决，部分组合期末仍约4.6%净值对应未卖持仓。

后半段的稳健性、极端值检查及额外组合是在看见本轮初步结果后追加，均属探索性核验；没有新留出样本。行业权重相同也不等于市场beta中性，全部账户均为多头股票加现金。

## 值得继续做的事

先冻结下跌放量强度的定义、方向与上述参数，再检验：它能否在相同市值/低换手股票中改善排序，以及其收益是否集中于事件发生后某些交易日。下一次验证应减少候选数量，用新增数据和事先固定的规则检验，避免持续在这段历史里找最优组合。

完整六类因子、模型、成本与审计结果见[月频异常换手候选因子研究](月频异常换手候选因子研究.md)。原始比较为pressure_robustness.csv、pressure_account_comparisons.csv，完整账户月收益已保存，便于复核。
'''
    (Q/'本轮因子筛选结论.md').write_text(text,encoding='utf8')
    p=Q/'月频异常换手候选因子研究.md';report=p.read_text(encoding='utf8')
    note='本轮主要发现与后续稳健性核验见[本轮因子筛选结论](本轮因子筛选结论.md)。样本期内三个持仓月因候选不足不新增买入，详见excluded_signal_months.txt；其余未卖持仓仍计入账户。\n\n'
    if note not in report:report=report.replace('## 研究范围\n\n','## 研究范围\n\n'+note,1)
    p.write_text(report,encoding='utf8')
    a=json.loads((Q/'audit.json').read_text(encoding='utf8'))
    a['follow_up']='check_monthly_pressure.py: exploratory after initial results; control generic downside, clip3, raw returns; all/five industry funded accounts'
    a['excluded_holding_months']=['2020-03','2021-09','2022-08']
    (Q/'audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf8')
    p=Q/'excluded_signal_months.txt';txt=p.read_text(encoding='utf8').split('Reason:')[0]
    p.write_text(txt+'Reason: common feature pool leaves fewer than4 names in at least one fixed selected industry. No new purchases in these holding months; available cash stays cash, unresolved positions remain in the account.\n',encoding='utf8')

if __name__=='__main__':main()
