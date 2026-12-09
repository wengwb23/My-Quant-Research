"""Validate built partitions and independently compare raw-source samples."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
import numpy as np
import pyarrow.dataset as ds
from a_share_store import STORE

def main():
 m=STORE.manifest();rows=0
 for month in m['months']:
  p=ROOT/m['tables']['bars']/f'year={month["month"][:4]}/month={month["month"][4:]}/part.parquet'
  assert hashlib.sha256(p.read_bytes()).hexdigest()==month['output_sha256']
  z=pd.read_parquet(p);rows+=len(z);assert len(z)==month['rows'] and not z.duplicated(['ts_code','date']).any()
 assert rows==m['rows']
 calendar=STORE.calendar(m['first'],m['last']);assert len(calendar)==m['days']
 for month in m['months'][::12]+[m['months'][-1]]:
  day=month['first'];key=pd.Timestamp(day).strftime('%Y%m%d')
  original=pd.read_parquet(ROOT/f'data/limitup_flow/daily/{key}.parquet').set_index('ts_code')
  basic=pd.read_parquet(ROOT/f'data/limitup_flow/daily_basic/{key}.parquet').set_index('ts_code')
  factors=pd.read_parquet(ROOT/f'data/a_share_foundation/raw/adj_factor/{key}.parquet').set_index('ts_code')
  chosen=original.index[:3].tolist();loaded=STORE.bars(chosen,day,day).set_index('ts_code')
  np.testing.assert_allclose(loaded.close,original.close.reindex(loaded.index))
  np.testing.assert_allclose(loaded.adj_factor,factors.adj_factor.reindex(loaded.index),equal_nan=True)
  np.testing.assert_allclose(loaded.turnover_rate,basic.turnover_rate.reindex(loaded.index),equal_nan=True)
 financials=STORE.financials(as_of='2020-01-01');assert financials.announcement_date.le('2020-01-01').all()
 known=STORE.adjusted_prices('000001.SZ',start='2020-01-02',end='2020-01-10',method='qfq');assert known.date.le('2020-01-10').all()
 result=dict(rows=rows,days=m['days'],start=m['first'],end=m['last'],partition_hashes_verified=True,keys_unique=True,calendar_days_match=True,raw_samples_match=True,historical_financial_cutoff_checked=True,
  missing_basic=sum(x['missing_basic'] for x in m['months']),missing_adj=sum(x['missing_adj'] for x in m['months']),missing_limit=sum(x['missing_limit'] for x in m['months']),missing_flow=sum(x['missing_flow'] for x in m['months']))
 codes=ds.dataset(ROOT/m['tables']['bars'],format='parquet',partitioning='hive').to_table(columns=['ts_code']).column('ts_code').unique().to_pylist()
 master=STORE.securities();unmatched=sorted(set(codes)-set(master.ts_code));pd.DataFrame({'ts_code':unmatched}).to_csv(ROOT/'data/a_share_store/codes_missing_current_master.csv',index=False)
 result.update(quote_codes=len(codes),master_records=len(master),codes_missing_current_master=len(unmatched))
 (ROOT/'data/a_share_store/audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
 lines=['# A股本地数据仓库建设与核验','','行情截止：'+m['last']+'；本次构建：'+m['built_at']+'。',
 '', '| 项目 | 结果 |','|---|---|',f'| 日频研究主表 | {rows:,}行，{m["days"]}个交易日，{len(codes)}个历史代码 |',f'| 覆盖日期 | {m["first"]}—{m["last"]} |',f'| 当前证券主表 | {len(master)}条，含上市与退市状态 |',f'| 历史代码未匹配当前主表 | {len(unmatched)}个，保留行情，不自动剔除 |',f'| 缺估值/基本指标匹配行 | {result["missing_basic"]:,} |',f'| 缺复权匹配行 | {result["missing_adj"]:,} |',f'| 缺限价匹配行 | {result["missing_limit"]:,} |',f'| 缺资金流匹配行 | {result["missing_flow"]:,} |',
 '', '日线、每日估值换手、复权、限价和资金流已按股票/交易日统一。原始价格与调整后价格分开；财务与预告按明确as_of读取，同期冲突版本不会任意覆盖。证券主表和行业归属仍有档案版本与历史名称限制。',
 '', '分区文件哈希、代码日期唯一性、交易日历总数及跨年原始行情/复权/换手抽样对照通过。缺失不填0，不给停牌日补造价格。部分早期北交所记录的基本指标或复权仍缺失，详见月度覆盖，不能宣称所有字段完整。',
 '', '库采用分版本构建，成功后才切换入口；未改原始数据的月份复用旧分区。后续更新行情不自动补全所有财务和券商预测。全市场行情当前从2020年起，2010年财务仅为423家公司，不能当作2010年全A股完整库。',
 '', '[使用说明与命令](../../docs/A股本地数据仓库.md) · [逐月覆盖](coverage_monthly.csv) · [字段字典](field_dictionary.csv) · [机器核验](audit.json) · [未匹配当前主表的代码](codes_missing_current_master.csv)']
 (ROOT/'data/a_share_store/建设核验报告.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':main()
