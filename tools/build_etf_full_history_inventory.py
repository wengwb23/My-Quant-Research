"""Build year-partitioned research tables and an audited inventory after downloads."""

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
from datetime import datetime
import json,sqlite3,sys
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from download_etf_full_history import ROOT,DEST

COLS=['open','high','low','close','pre_close','change','pct_chg','vol','amount','adj_factor','adj_close','fd_share']
def main():
 sys.stdout.reconfigure(encoding='utf-8');catalog=pd.read_parquet(DEST/'catalog.parquet');rows=[];writers={};total=0;errors=[];year_stats={}
 schema=pa.schema([('ts_code',pa.string()),('date',pa.timestamp('ns'))]+[(c,pa.float64()) for c in COLS])
 for i,r in enumerate(catalog.itertuples()):
  path=DEST/'daily'/f'{r.ts_code}.parquet'
  if not path.exists():rows.append(dict(ts_code=r.ts_code,rows=0,data_status='no_quotes'));continue
  d=pd.read_parquet(path).copy();d['date']=pd.to_datetime(d.date)
  for c in COLS:d[c]=pd.to_numeric(d[c],errors='coerce') if c in d else np.nan
  d=d.sort_values('date')
  duplicate=int(d.duplicated(['ts_code','date']).sum());wrong=int(d.ts_code.ne(r.ts_code).sum())
  invalid=int(((d.high+1e-8<d[['open','close','low']].max(axis=1))|(d.low-1e-8>d[['open','close','high']].min(axis=1))|d[['open','high','low','close']].isna().any(axis=1)|d.close.le(0)|d.vol.lt(0)|d.amount.lt(0)).sum())
  if duplicate or wrong or invalid:errors.append(dict(code=r.ts_code,duplicate=duplicate,wrong_code=wrong,invalid_price_rows=invalid))
  rows.append(dict(ts_code=r.ts_code,rows=len(d),first=str(d.date.min().date()),last=str(d.date.max().date()),adj_missing=int(d.adj_factor.isna().sum()),
   exact_share_missing=int(d.fd_share.isna().sum()),duplicate=duplicate,invalid_price_rows=invalid,data_status='available'))
  for year,g in d.groupby(d.date.dt.year):
   item=year_stats.setdefault(int(year),dict(year=int(year),quote_rows=0,etfs=set()))
   item['quote_rows']+=len(g);item['etfs'].add(r.ts_code)
   if year<2010:raise ValueError('Date outside requested warehouse scope')
   if year not in writers:
    dest=DEST/'daily_by_year'/f'year={year}';dest.mkdir(parents=True,exist_ok=True)
    writers[year]=pq.ParquetWriter(dest/'prices.parquet',schema,compression='zstd')
   writers[year].write_table(pa.Table.from_pandas(g[['ts_code','date',*COLS]],schema=schema,preserve_index=False))
  total+=len(d)
  if i%200==0:print('INVENTORY',i,len(catalog),total,flush=True)
 for w in writers.values():w.close()
 pd.DataFrame([dict(year=y,quote_rows=v['quote_rows'],etfs=len(v['etfs'])) for y,v in sorted(year_stats.items())]).to_csv(DEST/'year_coverage.csv',index=False)
 coverage=pd.DataFrame(rows);coverage.to_csv(DEST/'inventory.csv',index=False,encoding='utf-8-sig');coverage.to_parquet(DEST/'inventory.parquet',index=False)
 merged=catalog.merge(coverage,on='ts_code',how='left');merged['listed']=merged.listed.astype(str);merged['ended']=merged.ended.astype(str)
 with sqlite3.connect(DEST/'inventory.sqlite') as db:
  merged.to_sql('etf_inventory',db,if_exists='replace',index=False);db.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_etf_code ON etf_inventory(ts_code)')
 component_rows=[]
 for path in (DEST/'components'/'stocks').glob('*.parquet'):
  f=pq.read_metadata(path);component_rows.append(dict(file=str(path),rows=f.num_rows,bytes=path.stat().st_size))
 pd.DataFrame(component_rows).to_csv(DEST/'components'/'inventory.csv',index=False,encoding='utf-8-sig')
 def optional(name):
  p=DEST/name
  return pd.read_csv(p) if p.exists() else pd.DataFrame()
 nav=optional('nav_coverage.csv');div=optional('dividend_coverage.csv')
 nav_inventory=pd.DataFrame([dict(code=p.stem,rows=pq.read_metadata(p).num_rows) for p in (DEST/'nav').glob('*.parquet')])
 nav_inventory.to_csv(DEST/'nav_inventory.csv',index=False)
 components=pd.read_csv(DEST/'components'/'stock_sample.csv') if (DEST/'components'/'stock_sample.csv').exists() else pd.DataFrame()
 weights=pd.read_parquet(DEST/'components'/'index_weights.parquet') if (DEST/'components'/'index_weights.parquet').exists() else pd.DataFrame()
 manifest=dict(created_at=datetime.now().astimezone().isoformat(),scope='Shanghai/Shenzhen ETF catalog including delisted, 2010 onwards; not global-listed ETFs',
  catalog_rows=len(catalog),source='Tushare Pro',reused_source_dirs=['data/etf_broad_validation/raw','data/etf_broad_validation/coverage_expansion/raw','data/etf_expanded_20261103/raw'],status_counts=catalog.status.value_counts().to_dict(),with_quotes=int(coverage.rows.gt(0).sum()),without_quotes=int(coverage.rows.eq(0).sum()),
  quote_rows=total,first_quote=coverage['first'].dropna().min(),last_quote=coverage['last'].dropna().max(),
  missing_adj_rows=int(coverage.adj_missing.fillna(0).sum()),exact_share_missing=int(coverage.exact_share_missing.fillna(0).sum()),
  duplicate_rows=int(coverage.duplicate.fillna(0).sum()),price_issues=errors,nav_catalog_checked=len(nav),nav_rows=int(nav_inventory.rows.sum()) if len(nav_inventory) else None,nav_files=len(nav_inventory),
  dividend_catalog_checked=len(div),dividend_rows=pq.read_metadata(DEST/'dividends.parquet').num_rows if (DEST/'dividends.parquet').exists() else None,
  component_sample=len(components),component_files=len(component_rows),index_weight_rows=len(weights),
  catalog_limit='ETF-specific catalog endpoint unavailable; fund_basic names excluding feeder; code-pattern audit in possible_etf_name_gaps.csv',
  holdings_limit='fund_portfolio unavailable; index weights are underlying-index snapshots, not full historical ETF fund holdings',
  data_ready='quote partitions and raw data saved; inspect missing and anomaly reports before research')
 (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 (DEST/'price_quality_issues.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf-8')
 readme=f'''# ETF长期基础数据库

本次目录{len(catalog)}只，取得行情{manifest['with_quotes']}只，行情{total:,}行。实际行情区间{manifest['first_quote']}至{manifest['last_quote']}。存续和退市均纳入，未上市、目录信息不足或接口无记录者保留，不编造价格。最新交易日以接口实际返回为准。

## 文件

- catalog.csv/parquet：当前ETF目录、上市退市日期、管理人、类型、基准与费用字段。目录采用当前信息，不应当作历史当时已知的完整分类。
- raw/：每只ETF原始日线fund_daily、复权fund_adj、份额fund_share。
- daily/：按代码合并数据，保留原始OHLC、量额、复权因子与同日份额。
- daily_by_year/year=YYYY/prices.parquet：统一字段的年度分区研究表，可只读取需要年份。
- nav/：基金净值、累计净值、净资产及公告日等原始字段；与交易价格分开。不同类型ETF净值单位需核对，不能直接统一算折溢价。
- dividends.parquet：分红记录；corporate_actions/per_etf/保留每只请求结果，包括明确的空响应。
- components/index_weights.parquet：沪深300、中证500、中证1000年度12月历史权重及本次最新月份；部分早期接口为空，不补造。
- components/stock_sample.csv：各指数最近快照前20、各历史快照前3，以及此前已下载的基础样本，selection_role注明来源；不是全部成分股。stocks/有日线、复权因子和每日估值/市值等daily_basic。
- inventory.csv/parquet、inventory.sqlite：每只数据覆盖与质量；coverage.csv是请求状态，inventory是实际文件核验。
- year_coverage.csv：每年的实际ETF数量和行情行数。早期只有当时已上市的少量产品，不能给后上市ETF补造2010年的价格。
- manifest.json：总覆盖；price_quality_issues.json和coverage里的缺口用于复核。

## 字段与单位

交易价open/high/low/close单位元，vol为手（100份），amount为千元，fd_share为万份。adj_close=close×adj_factor，是研究用复权价格，不是可下单成交价。股票daily_basic的市值通常为万元、换手率为百分数，PE/PB为倍数，具体以对应接口文档为准。

份额只保留记录当日值，不使用未来份额回填，也未把当前份额当作历史值。缺失份额不代表零；计算可交易时点的换手应另用已知前值和滞后规则。指数权重只有快照日，不等于公告时刻；财务和净值要结合公告日。复权因子变化不应直接当作准确份额拆合比例，现金账户回测仍需核验公司行动。

## 覆盖限制

ETF专用目录和真实基金持仓接口未开通。本次名称识别已另做ETF代码段遗漏检查，但不能声称已与交易所全部历史名录逐项核验。QDII、商品、债券、货币等原始数据一起保存，不能与境内股票行业混作同一投资池。行情日历缺口可能来自停牌、上市边界或供应商缺失，需区分；没有为了凑齐日历填入假价格。

各ETF从2010年或其上市日起下载，不存在的上市前历史不补齐。未知上市日期条目单列，接口无行情的也保留。原实盘策略、冻结目录及此前回测数据库没有被替换。

## 断点继续

主下载脚本：D:\\Projects\\Quant-Research\\download_etf_full_history.py。阶段参数--catalog-only、默认行情、--dividends-only、--extras-only；--end YYYYMMDD指定截止。NAV补充脚本download_etf_nav_history.py，本次固定截至2026-11-12。原始请求和每只状态可复用；本次脚本用于这次扩库，不应不经检查就当作任意未来日期的全自动更新系统。

本说明根据实际落盘核验生成，总量详见manifest.json。接口权限、行情缺口和质量异常未隐藏。
'''
 (DEST/'数据库说明.md').write_text(readme,encoding='utf-8');print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
