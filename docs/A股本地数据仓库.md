# A股本地研究数据仓库

原始缓存继续保留；统一研究入口为 `src/a_share_store.py`。股票主表包含当前存续和退市记录，不能把当前名称、行业或ST状态当作历史属性。全市场日线主表从2020年起；2010年起的ETF和部分股票财务另有独立数据，不能称为全市场2010年行情已齐备。

## 命令

```powershell
python "run.py" a_share_data.py status
python "run.py" a_share_data.py update
python "run.py" a_share_data.py build
python "run.py" a_share_data.py export --codes 000001.SZ 600000.SH --start 2026-01-01 --end 2026-11-13 --output "data\exports\bank_sample.parquet"
```

update默认按北京时间选择截止日期，16点前避开当天；非交易日由日历处理。若供应商尚未发布完整数据会报缺口，旧原始缓存可复用。更新会检查全期原始文件，续传日线、每日指标、限价、资金流、龙虎榜与复权；不会自动补全所有公司的财务或券商预测。build按月合并，输入未变化的月份跳过；不应手工修改派生表。缺失数据不填零，不填不存在的交易日。

每次构建保留一个版本，未变月份通过硬链接复用（不支持时复制）。整批构建完成才切换latest.json；行情与财务的覆盖截止分别记录。显式查询结束日超出本地行情覆盖、查询早于全市场覆盖年份或财务as_of超出已下载截止时会报错，避免返回一小段数据却被误认为完整区间。

## Python研究

在项目根目录启动Python，或先把项目绝对目录加到sys.path：

```python
import project_paths
from a_share_store import STORE

bars = STORE.bars(
    codes=['000001.SZ', '600000.SH'],
    start='2020-01-01', end='2026-11-13',
    columns=['ts_code', 'date', 'close', 'amount', 'turnover_rate', 'pe_ttm', 'pb'])
adjusted = STORE.adjusted_prices('000001.SZ', start='2020-01-01',
                                 end='2026-11-13', method='qfq')
financials = STORE.financials(as_of='2023-04-30', latest=False)
guidance = STORE.guidance(as_of='2023-04-30')
members = STORE.industry_members(as_of='2023-04-30')
securities = STORE.securities(as_of='2023-04-30')
events = STORE.events('top_list', start='2026-01-01', end='2026-11-13')
```

bars保留原始OHLC，基本指标、复权因子、涨跌停价和带flow_前缀的资金流。has_basic/has_adj/has_limit/has_flow表示原始行是否匹配，不表示所有字段有效。vol为手、amount为千元；股票股本和市值通常分别为万股与万元，换手率为百分数。资金流金额为万元，分类不是投资者身份。[每日指标](https://tushare.pro/document/2?doc_id=32)、[资金流](https://tushare.pro/document/2?doc_id=170)以官方字段为准。

复权方法增加adjusted_open/high/low/close，保留原价。后复权乘累计因子，前复权还除以明确截止时点的因子；禁止用查询结束后的因子作锚。pre_close仍保留原始接口口径，不混称为复权前收盘。复权价格不可当作成交价，也不能替代分红、拆并的现金账户核验。停牌缺报价仍缺失，跨缺口的收益不能直接当作单日收益。

财务和预告必须提供as_of，按公告日排除未来信息；公司预告可以针对尚未结束的报告期。latest=True遇到同一最新期、同一公告日的冲突版本会报错，需明确核查，不能任取一条。公告日筛选不能恢复不可修改的历史原版，财务档案仍存在修订风险。

历史行业采用in_date严格小于查询日、out_date严格大于查询日的保守边界；档案不是原始公布时点证明。securities(as_of)只用上市退市日期过滤，其他属性仍是当前快照。行业/基本指标缺失、北交所历史代码变化和历史ST状态要另行审查，不凭当前证券名回填。

## 数据位置

- data/a_share_foundation：证券快照、交易日历、全市场复权因子原始缓存。
- data/limitup_flow：原始日线、指标、限价、资金流及龙虎榜。
- data/a_share_store：按年月分区的派生主表、latest.json、coverage_monthly.csv和字段字典。
- data/constituent_financial_history_2010_20261113：423家公司财务档案。
- data/constituent_guidance_history_2010_20261113：公司业绩预告。
- data/etf_full_history_2010：独立ETF长期库，使用etf_history_store.prices读取。

数据权限和缺口以清单为准；分钟线、真实历史ST名单、完整原版财报、全市场券商预测与2010年起全市场日线尚未齐备。新增数据是开发历史扩充，不自动成为策略样本外。
