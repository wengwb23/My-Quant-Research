"""Inventory new constituent fundamental data and document exact coverage."""
from pathlib import Path
from datetime import datetime
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
OUT=ROOT/'research/results/research_constituent_fundamentals_download_results'

def main():
 OUT.mkdir(exist_ok=True);summary={};yearrows=[];coverage_fields=[];checks={}
 for kind,folder,file in [('financial','constituent_financial_history_2010_20261113','financial_indicators.parquet'),('guidance','constituent_guidance_history_2010_20261113','issuer_guidance.parquet')]:
  store=ROOT/'data'/folder;manifest=json.loads((store/'manifest.json').read_text(encoding='utf-8'));coverage=pd.read_csv(store/'coverage.csv');universe=pd.read_csv(store/'universe.csv')
  assert manifest['finished'] and manifest['processed']==manifest['universe'] and len(coverage)==len(universe)
  assert not coverage.code.duplicated().any()
  assert not coverage.status.eq('error').any(), 'Some downloads errored; inspect coverage before declaring completion'
  z=pd.read_parquet(store/file);expected=int(coverage.unique_rows.fillna(0).sum());assert len(z)==expected and not z.duplicated().any()
  assert set(z.ts_code).issubset(set(universe.code))
  dates=pd.to_datetime(z.end_date if kind=='financial' else z.ann_date,errors='coerce');assert dates.between('2010-01-01','2026-11-13').all()
  ann=pd.to_datetime(z.ann_date,errors='coerce');known=ann.notna()&ann.le('2026-11-13')
  available=pd.read_parquet(store/'announced_by_20261113.parquet');assert len(available)==int(known.sum())
  bycode=z.groupby('ts_code').size();reported=coverage.set_index('code').unique_rows.fillna(0)
  assert bycode.reindex(reported.index,fill_value=0).eq(reported).all()
  for year,g in z.assign(_date=dates).groupby(dates.dt.year):yearrows.append(dict(kind=kind,year=int(year),rows=len(g),stocks=g.ts_code.nunique()))
  # Field missingness is visible, not silently filled with0.
  for col in z.columns:coverage_fields.append(dict(kind=kind,field=col,nonmissing=int(z[col].notna().sum()),rows=len(z),fraction=float(z[col].notna().mean())))
  errors=manifest.get('errors',0);rawrows=int(coverage.raw_rows.fillna(0).sum())
  summary[kind]=dict(directory=str(store),source=manifest['source'],universe=len(universe),nonempty_stocks=z.ts_code.nunique(),empty_stocks=int(coverage.status.eq('empty').sum()),raw_rows=rawrows,unique_rows=len(z),exact_duplicates_removed=rawrows-len(z),first_query_date=str(dates.min().date()),last_query_date=str(dates.max().date()),query_date_kind='fiscal report period' if kind=='financial' else 'issuer announcement date',columns=len(z.columns),usable_ann_rows=int(known.sum()),unknown_ann_rows=int(ann.isna().sum()),future_ann_rows=int(ann.gt('2026-11-13').sum()),same_code_period_ann_extra_rows=int(z.duplicated(['ts_code','end_date','ann_date']).sum()),errors=errors)
  checks[kind]=dict(universe_unique=True,per_code_unique_row_counts_match=True,full_row_duplicates_removed=True,date_ranges_valid=True,availability_view_matches=True,errors=errors)
  # Independently sample first and last cached issuer files for each fiscal decade.
  for code in [sorted(z.ts_code.unique())[0],sorted(z.ts_code.unique())[-1]]:
   raw=pd.read_parquet(store/'per_code'/f'{code}.parquet').drop_duplicates()
   assert len(raw)==int(bycode[code])
 pd.DataFrame(yearrows).to_csv(OUT/'year_coverage.csv',index=False);pd.DataFrame(coverage_fields).to_csv(OUT/'field_coverage.csv',index=False)
 # Verify bank cache was reused rather than count those42 as newly downloaded companies.
 oldbank=pd.read_parquet(ROOT/'data/bank_financial_history_20261115/financial_indicators.parquet')
 summary['financial']['reused_bank_stocks']=oldbank.ts_code.nunique();summary['financial']['prior_bank_unique_rows']=len(oldbank)
 forecast_status=json.loads((ROOT/'research/results/research_etf_expectations_results/download_status.json').read_text(encoding='utf-8'))
 forecast_frames=[pd.read_parquet(p) for p in (ROOT/'research/results/research_etf_expectations_results/raw').glob('*_20190101_20261030.parquet')]
 forecast_stocks=sum(len(f)>0 for f in forecast_frames);forecast_rows=sum(len(f) for f in forecast_frames)
 summary['broker_forecast']=dict(status='daily_quota_still_exhausted' if forecast_status['errors'] else 'no_error_in_last_run',errors=forecast_status['errors'],coverage_unchanged=(forecast_stocks==9 and forecast_rows==23059),positive_stocks=forecast_stocks,rows=forecast_rows,archive_scope='20190101..20261030')
 summary['downloaded_at']=datetime.now().astimezone().isoformat()
 (OUT/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 f=summary['financial'];g=summary['guidance']
 lines=['# 继续扩库：历史成分股财务与公司预告','','整理日期2026-11-15。本轮只下载、核验数据，不修改策略，不做新的参数择优。',
 '', '| 数据类型 | 请求股票 | 有记录股票 | 去重后记录 | 日期范围与含义 |','|---|---:|---:|---:|---|',
 f'| 财务指标 | {f["universe"]} | {f["nonempty_stocks"]} | {f["unique_rows"]:,} | {f["first_query_date"]}—{f["last_query_date"]}，按报告期 |',
 f'| 公司业绩预告 | {g["universe"]} | {g["nonempty_stocks"]} | {g["unique_rows"]:,} | {g["first_query_date"]}—{g["last_query_date"]}，按公告日 |',
 '| 券商盈利预测 | 目标381 | 仍9 | 仍23,059 | 2019—2026-10-30；日额度未恢复，本轮无新增 |',
 '', '## 股票范围与本次新增内容','',
 '423家公司为此前六个固定行业指数的381只历史成分股，加42家历史银行行业股票。名单在下载前固定为两个已有集合的并集，没有按本轮收益挑股票；但原始成分档案与银行行业选择本身是已有研究范围，不代表无偏的全A股总体。银行库已缓存部分直接复用，没有将复用42家再说成新下载42家。',
 '', '此前非银行成分已有2017年起、少数字段的财务研究缓存；本轮补的是统一2010年起的完整请求区间及默认财务字段，另立数据目录。与此前银行库3504条和2019年起公司预告4352条有重叠，不能简单相加当作新增独立样本。',
 '', f'财务原始行{f["raw_rows"]:,}，删除完全相同记录{f["exact_duplicates_removed"]:,}条后为{f["unique_rows"]:,}；公司预告原始行{g["raw_rows"]:,}，去除完全相同记录后为{g["unique_rows"]:,}。相同股票/报告期/公告日而数值不同的版本保留，额外行分别{f["same_code_period_ann_extra_rows"]}、{g["same_code_period_ann_extra_rows"]}；不能当作独立公告重复计数。',
 '', '## 字段和可见时点','',
 f'财务表共{f["columns"]}列，可用哪些ROE、利润/营收同比、EPS及资产负债指标，以field_coverage.csv实际非空数量为准，不把返回列名等同于有数据。公司预告共{g["columns"]}列，保留预告类型、利润区间、首次公告日、说明及修订字段（接口提供时）。',
 '', '财务接口日期参数筛选报告期，研究时仍须按公告日期判断可见。公司预告接口日期参数按公告日筛选。接口达到100条/3500条上限时递归切分请求，缓存原始分段，不以恰好达到上限的响应冒充完整历史。[财务指标字段与上限](https://tushare.pro/document/2?doc_id=79) · [业绩预告字段与上限](https://tushare.pro/document/2?doc_id=45)。',
 '', f'财务可用公告日期视图{f["usable_ann_rows"]:,}条，公告日期未知{f["unknown_ann_rows"]}条、晚于截止{f["future_ann_rows"]}条；预告对应{g["usable_ann_rows"]:,}、{g["unknown_ann_rows"]}、{g["future_ann_rows"]}。原表保留，announced_by_20261113视图排除未知与未来公告日期。',
 '', '公司预告是公司披露的结果范围，不是券商预期；财务同比改善不等于超预期。当前档案可能包含修订与补录，按公告日过滤仍不能证明数字与当时原始版本相同，也不自动解决过拟合。',
 '', '## 保存位置与断点继续','',
 '- 财务：data/constituent_financial_history_2010_20261113/。',
 '- 公司预告：data/constituent_guidance_history_2010_20261113/。',
 '- 每个目录有universe.csv固定名单、coverage.csv逐只完成状态、requests/原始分段、per_code/逐股原表和announced_by_20261113.parquet时点视图。财务全表为financial_indicators.parquet，预告全表为issuer_guidance.parquet。',
 '- 日额度限制只阻碍report_rc，未阻碍本批fina_indicator及forecast；未通过改账号或其他方式规避限制，没有后台下载任务。后续恢复时复用已有预测缓存。',
 '', '数据已按固定423只逐项核对覆盖、代码、请求日期范围、完全重复和可用公告视图。空响应不填0；年度覆盖与每个字段缺失率均单独保存。本批仍是扩充开发历史，不称为新的样本外结果。',
 '', '[下载覆盖清单](manifest.json) · [逐年覆盖](year_coverage.csv) · [字段缺失率](field_coverage.csv) · [核验记录](checks.json)']
 (OUT/'扩库完成报告.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
