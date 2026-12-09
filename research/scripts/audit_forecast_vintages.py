"""Describe archival timestamps without assuming database insertion is publication."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_forecast_vintage_results'
OUT.mkdir(exist_ok=True)
rows=[]
for p in sorted((ROOT/'research/results/research_etf_expectations_results/raw').glob('*_20190101_20261030.parquet')):
 z=pd.read_parquet(p)
 if z.empty:continue
 report=pd.to_datetime(z.report_date,errors='coerce');created=pd.to_datetime(z.create_time,errors='coerce')
 lag=(created-report).dt.total_seconds()/86400
 rows.append(dict(code=p.name.split('_')[0],rows=len(z),missing_create=int(created.isna().sum()),median_lag_days=lag.median(),lag_over5=int(lag.gt(5).sum()),lag_over30=int(lag.gt(30).sum()),lag_over365=int(lag.gt(365).sum()),negative_lag=int(lag.lt(0).sum())))
s=pd.DataFrame(rows);s.to_csv(OUT/'timestamp_audit.csv',index=False)
lines=['# 事前预测历史版本审查','','本轮先审查数据可识别性，不改变实盘策略。create_time仅作为数据库时间字段，不推定为首次公开时间。','', '| 股票 | 记录 | 时间差中位数/天 | 超过5天 | 超过30天 | 超过365天 |','|---|---:|---:|---:|---:|---:|']
for r in s.itertuples():lines.append(f'| {r.code} | {r.rows} | {r.median_lag_days:.1f} | {r.lag_over5} | {r.lag_over30} | {r.lag_over365} |')
lines+=['','## 能说明什么','','较晚数据库时间可能来自历史补录，也可能涉及更正；仅凭时间差无法判别。因此将报告日期滞后1天或5天，不能证明历史数值当时已经相同。反过来，将create_time作为公开时间也会错过真实历史报告，不能把这种保守过滤后的样本称为无偏历史。','','下一次收益检验须把报告日期口径与数据库时间保守口径并列，先报告剩余覆盖率；若覆盖不足，不继续生成策略收益。要验证真实预期差，仍需原始报告、同一预测年度、利润口径及历史版本证据。','','本表只纳入完整区间文件，避免同时统计分段缓存与合并缓存。所有结果是数据审查，不是收益或因果发现。']
(OUT/'历史版本审查.md').write_text('\n'.join(lines),encoding='utf-8')
print(s.to_string(index=False))
