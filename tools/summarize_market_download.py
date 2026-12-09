"""Verify actual new data and report download limits without running a backtest."""
from pathlib import Path
from datetime import datetime
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
OUT=ROOT/'research/results/research_data_expansion_20261115_results'
SUP=ROOT/'data/market_supplement_20261115';WARE=ROOT/'data/etf_full_history_2010'

def main():
 OUT.mkdir(exist_ok=True)
 before=json.loads((SUP/'baseline/etf_manifest_before_inventory_refresh.json').read_text(encoding='utf-8'));after=json.loads((WARE/'manifest.json').read_text(encoding='utf-8'))
 inv=pd.read_csv(WARE/'inventory.csv');assert inv.rows.sum()==after['quote_rows']
 assert after['duplicate_rows']==0 and after['missing_adj_rows']==0 and not after['price_issues']
 quarter=pd.read_parquet(SUP/'index_weights.parquet');assert not quarter.duplicated(['index_code','con_code','trade_date']).any()
 sums=quarter.groupby(['index_code','trade_date']).weight.sum();weights_valid=bool(np.isclose(sums.to_numpy(),100,atol=.1).all())
 assert weights_valid
 requests=pd.read_csv(SUP/'request_results.csv');assert not requests.status.eq('error').any()
 bankroot=ROOT/'data/bank_financial_history_20261115';bank=pd.read_parquet(bankroot/'financial_indicators.parquet');bankcoverage=pd.read_csv(bankroot/'coverage.csv')
 assert bankcoverage.status.eq('complete').all()
 unique_bank_rows=sum(len(pd.read_parquet(p).drop_duplicates()) for p in (bankroot/'per_code').glob('*.parquet'))
 assert unique_bank_rows==len(bank), 'per-code unique totals do not match combined bank table'
 assert pd.to_datetime(bank.end_date).between('2010-01-01','2026-11-13').all()
 anns=pd.to_datetime(bank.ann_date,errors='coerce');known=anns.notna()&anns.le('2026-11-13')
 # Explicit usable view. Unknown/future timestamps remain in raw but not asof inputs.
 bank.loc[known].to_parquet(bankroot/'announced_by_20261113.parquet',index=False)
 cache=ROOT/'research/results/research_etf_expectations_results/raw';frows=[]
 for p in sorted(cache.glob('*_20190101_20261030.parquet')):
  z=pd.read_parquet(p);code=p.name.split('_')[0]
  if len(z):
   assert z.ts_code.eq(code).all() and pd.to_datetime(z.report_date).between('2019-01-01','2026-10-30').all()
   created=pd.to_datetime(z.create_time,errors='coerce');report=pd.to_datetime(z.report_date)
   frows.append(dict(code=code,rows=len(z),first_report=str(report.min().date()),last_report=str(report.max().date()),median_database_lag_days=float(((created-report).dt.total_seconds()/86400).median())))
  else:frows.append(dict(code=code,rows=0,first_report=None,last_report=None,median_database_lag_days=None))
 forecasts=pd.DataFrame(frows);forecasts.to_csv(OUT/'forecast_coverage.csv',index=False)
 baselineforecast=pd.read_csv(SUP/'baseline/forecast_coverage_before.csv');positive=forecasts[forecasts.rows.gt(0)]
 limitstatus=json.loads((ROOT/'research/results/research_etf_expectations_results/download_status.json').read_text(encoding='utf-8'))
 stockstatus=json.loads((ROOT/'data/limitup_flow/history_manifest.json').read_text(encoding='utf-8'));assert stockstatus['complete']==stockstatus['requested'] and stockstatus['end']=='20261113'
 # Verify new stock/ETF snapshots match actual requested days and distinct keys.
 for day in ['20261112','20261113']:
  q=pd.read_parquet(WARE/f'snapshots/fund_daily/{day}.parquet');assert q.trade_date.eq(day).all() and not q.ts_code.duplicated().any()
  for endpoint in ['fund_adj','fund_share']:
   z=pd.read_parquet(WARE/f'snapshots/{endpoint}/{day}.parquet');assert z.trade_date.eq(day).all() and not z.ts_code.duplicated().any()
 for endpoint in ['daily','stk_limit','daily_basic','moneyflow']:
  z=pd.read_parquet(ROOT/f'data/limitup_flow/{endpoint}/20261113.parquet');assert z.trade_date.eq('20261113').all() and not z.ts_code.duplicated().any()
 summary=dict(created_at=datetime.now().astimezone().isoformat(),etf_before=before,etf_after=after,new_etf_quote_rows=after['quote_rows']-before['quote_rows'],
  quarterly_weight_rows=len(quarter),quarterly_nonempty_snapshots=int(quarter[['index_code','trade_date']].drop_duplicates().shape[0]),quarterly_unique_stocks=int(quarter.con_code.nunique()),quarterly_request_status=requests[requests.kind.eq('index_weights')].status.value_counts().to_dict(),
  bank_stocks=int(bank.ts_code.nunique()),bank_rows=len(bank),bank_raw_rows=int(bankcoverage.rows.sum()),bank_exact_duplicates_removed=int(bankcoverage.rows.sum()-len(bank)),bank_usable_ann_rows=int(known.sum()),bank_unknown_or_future_ann_rows=int((~known).sum()),
  forecast_positive_stocks=len(positive),forecast_rows=int(forecasts.rows.sum()),forecast_before_positive_stocks=len(baselineforecast),forecast_before_rows=int(baselineforecast.rows.sum()),forecast_download_errors=limitstatus['errors'],
  stock_market_latest=stockstatus['end'],stock_market_sessions=len(stockstatus['dates']),stock_market_files=stockstatus['complete'],sources='Tushare Pro, raw caches and per-request manifests retained',
  limitations=['Current ETF catalog identification uses fund names; ETF-specific catalog/holdings access remains unavailable.','Index snapshots are not real fund holdings or original publication vintages.','New download of old history is not genuinely unseen OOS data.','Forecast create_time is not assumed to be first publication date.','Entire381stock forecast universe is not complete.'])
 (OUT/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 catalog=pd.read_parquet(WARE/'catalog.parquet');missing=catalog.merge(inv[['ts_code','rows','data_status']],on='ts_code');missing=missing[missing.rows.eq(0)]
 missing.to_csv(OUT/'etf_without_quotes.csv',index=False)
 forecast_new=set(positive.code)-set(baselineforecast.code)
 lines=['# 数据补充下载与质量核验','','下载整理日期：2026-11-15。本轮仅扩充数据，未运行新策略回测，未更改每日策略。',
 '', '| 数据 | 本轮整理后的覆盖 |','|---|---|',
 f'| ETF目录 | {after["catalog_rows"]}只，存续{after["status_counts"]["L"]}、退市{after["status_counts"]["D"]} |',
 f'| ETF行情 | {after["with_quotes"]}只有行情；{after["quote_rows"]:,}行；{after["first_quote"]}—{after["last_quote"]} |',
 f'| 本轮新增ETF行情行 | {summary["new_etf_quote_rows"]:,}行，目录新增{after["catalog_rows"]-before["catalog_rows"]}只 |',
 f'| ETF净值实际文件 | {after["nav_rows"]:,}行；近期11-12、11-13分别收到1695、1675只ETF记录，不保证全市场当日均披露 |',
 f'| ETF分红记录 | {after["dividend_rows"]:,}条；保留原历史并补11-12/13公告、除息、支付日期快照 |',
 f'| 宽基季度成分权重 | 300/500/1000，2010Q1—2026Q3请求201个季度指数组合；182非空、19为空；{len(quarter):,}行、{summary["quarterly_nonempty_snapshots"]}个实际权重快照日 |',
 f'| 银行财务指标 | 历史银行分类42家公司，均取得记录；原始{int(bankcoverage.rows.sum()):,}行，去除完全相同记录后{len(bank):,}条；报告期自2010年起 |',
 f'| 券商盈利预测 | 有记录{len(positive)}只股票，共{summary["forecast_rows"]:,}条；范围2019-01-01—2026-10-30 |',
 f'| A股日线等历史库 | 2020-01-02—2026-11-13，{len(stockstatus["dates"])}个交易日，六类接口共{stockstatus["complete"]:,}个验证文件 |',
 '', '## 重要的完成状态','',
 f'券商预测由上轮{len(baselineforecast)}只非空股票、{summary["forecast_before_rows"]:,}条，扩到{len(positive)}只、{summary["forecast_rows"]:,}条。新增有记录代码为'+ '、'.join(sorted(forecast_new))+'。下载状态中的completed_stocks是本次按顺序走到的代码数，包含空缓存且不包括尚未再次走到的旧缓存；不能据此误报总库只有4只。',
 '', 'report_rc返回每日10次限制后已停止，没有继续后台重试；381只全体历史成分股的预测覆盖尚未完成，缓存支持断点继续。空响应股票不计入有预测覆盖。',
 '', f'ETF仍有{after["without_quotes"]}个目录条目没有行情，名单保存于etf_without_quotes.csv。原库同日份额缺失{after["exact_share_missing"]:,}行仍保留，不用后值回填；最新价格、净值与份额不保证相同披露节奏。',
 '', '基金专用ETF目录与真实持仓权限仍有限：本轮仍沿用基金名称识别，不能称为交易所全历史ETF逐只核验。宽基成分权重是指数快照，不等于ETF真实成分，也不含不可修改的公布时点档案。',
 '', '## 银行财务日期口径','',
 '财务指标接口start_date/end_date按报告期筛选，不是公告期。已按官方字段修正分片和校验，ann_date单独保留。原始表保存全部返回记录；announced_by_20261113.parquet只保留公告日已知且不晚于11-13者。',
 '',f'当前可用于该截止的记录{known.sum():,}条，公告日未知或晚于截止的{(~known).sum():,}条。财务档案可能修订，不能直接称为原版时点财报；这些是实际财务指标，不是分析师预期。默认字段未必包含净息差、不良率等银行专用数据。',
 '', '[Tushare财务指标说明](https://tushare.pro/document/2?doc_id=79) · [净值字段说明](https://tushare.pro/document/2?doc_id=119)',
 '', '## 质量核验与目录','',
 'ETF合并表重复键0、缺失复权因子0、价格基础检查异常0；季度权重无重复指数/成分/日期键，各快照权重合计约100%；新增11-13股票日线、限价、基本指标和资金流核验日期及代码唯一性。上述为程序检查，不是独立数据商的完整性认证。',
 '', '- ETF原始与年度分区：data/etf_full_history_2010/。年度分区已重新生成，历史研究源data/etf_broad_validation未替换。',
 '- 宽基季度权重、近期净值/分红原始响应：data/market_supplement_20261115/。与旧年度快照分开保存，没有覆盖旧研究成分表。',
 '- 银行财务：data/bank_financial_history_20261115/，包含原请求、逐公司原表及可用公告日期视图。',
 '- 券商预测：research/results/research_etf_expectations_results/raw/，完整区间与分片缓存分开，统计不重复加总。',
 '- 全市场六接口：data/limitup_flow/，本轮新增11-13缓存；旧日文件不回写。',
 '', '本轮补下来的旧历史属于扩充开发样本，不自动成为独立样本外。预测/财务历史版本问题仍存在，新增数据量本身不能消除策略过拟合。',
 '', '[本轮完整清单](manifest.json) · [预测覆盖](forecast_coverage.csv) · [无行情目录](etf_without_quotes.csv)']
 (OUT/'数据补充报告.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(quote_row_total_matches=True,quote_duplicates_zero=True,quote_adj_complete=True,quarterly_keys_unique=True,quarterly_weight_sums_valid=weights_valid,bank_coverage_complete=True,recent_stock_and_etf_dates_unique=True,stock_history_complete=True),indent=2),encoding='utf-8')
 print(json.dumps({k:summary[k] for k in ['new_etf_quote_rows','quarterly_weight_rows','quarterly_nonempty_snapshots','bank_stocks','bank_rows','forecast_positive_stocks','forecast_rows','forecast_before_rows','stock_market_files']},indent=2));print('DATA AUDIT PASSED')

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
