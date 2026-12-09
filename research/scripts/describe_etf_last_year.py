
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
import pandas as pd
q=Path('research/results/research_etf_last_year_domestic_results')
m=pd.read_json(q/'monthly.json',convert_dates=['entry','exit','signal'])
def short(s):
 return '、'.join(x.split()[0].split('.')[0] for x in s.split('；') if x) or '—'
lines=['# 最近12个完整持有月：行业ETF策略','', '区间：2025-11-03收盘至2026-11-02收盘。修订口径在原逐月面板上额外排除名称或基准中的QDII及相关跨境关键词，再选行业代表和重算广度。未逐只穿透验证底层持仓，也未重建更早的基准去重步骤。','',
'## 策略定义','',
'月末按当时的候选池筛选：252个交易日至少240个有效价格，20日平均成交额至少500万元，并保留原有成交活跃度和回归特征的完整性要求。沿用同基准去重后的面板，每类别取20日平均成交额最高的一只，并列按代码。类别为研究标签。','',
'复权收盘价P；区间收益R=P(终点)/P(起点)-1；低波因子为最近20日日对数收益的样本标准差。广度为近20日收益大于零的行业代表数除以有效代表数。','',
'分别在252日和60日窗口用带截距OLS将ETF日收益回归到沪深300ETF日收益及（中证500ETF日收益−沪深300ETF日收益），至少200和50个配对样本；两窗口beta取等权平均。任意20日窗口的调整收益 = ETF区间收益−市场beta×沪深300ETF区间收益−规模beta×（中证500ETF区间收益−沪深300ETF区间收益）。最近20日、此前不重叠20日都高于各自窗口的行业中位数，即持续强势。','',
'广度≥70%时持续强势优先，按最近20日调整收益降序选5只，不足按低波补齐；否则选低波5只。并列按低波和代码。每只目标20%。70%仍为此前固定的研究门槛。','',
'下一月首个交易日收盘买入，再下一月首个交易日收盘全卖；续选产品同样模拟卖出并买回。每腿统一扣净值5基点，净持有期收益=(1+五只等权毛收益)×(1−0.0005)^2−1。持有期间不每日再平衡，日净值按初始份额计算。仅估值可延用上一报价，买卖端点必须有报价。未模拟收盘撮合、真实佣金或冲击成本。','',
'## 逐月换仓','',
'增减列是相对上月目标名单的净变化。续选列表示仍入选，回测同样计两腿费用。每只新目标20%，并非对实际漂移权重的逐笔变动。末期11月2日全部退出，不新增未结束月份。产品全称及每腿记录另存。','',
'| 买入日 | 卖出日 | 广度 | 月净收益 | 净新增 | 净移除 | 续选 |','|---|---|---:|---:|---|---|---|']
for r in m.itertuples():lines.append(f'| {r.entry.date()} | {r.exit.date()} | {r.breadth:.2%} | {r.net:+.2%} | {short(r.added)} | {short(r.removed)} | {short(r.retained)} |')
(q/'复测与交易明细.md').write_text('\n'.join(lines),encoding='utf8')
v=pd.read_parquet(q/'daily_nav.parquet')
assert len(m)==12 and v.notna().all().all()
print('omit Feb and May', (1+m.loc[~m.entry.dt.month.isin([2,5]),'net']).prod()-1)
