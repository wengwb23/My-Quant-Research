# 个人量化研究

用中国 A 股与境内 ETF 的时点数据做策略研究，覆盖行业轮动、个股选取、组合风险与交易执行。独立模拟 1 万元、10 万元两个账户，按实际整手、现金、佣金、适用税费及可交易性核算。历史结果用于研究与复盘。

## 代表性研究

| 主题 | 归档 |
|---|---|
| E007 双席配置、退出与黄金防守 | [策略档案](个人量化库/策略库/E007_双席择势.md) · [收益归因](research/results/research_e007_attribution_improvements/E007归因与改善.md) |
| E007 共同暴露 | [两席共振与换标](research/results/research_e007_pair_overlap/E007两席共振与换标.md) · [覆盖复核](research/results/research_e007_pair_overlap_audit/coverage.csv) |
| 跨境宽基 | [收益互补与溢价执行](research/results/research_us_premium_execution/第二策略与两席风险复核.md) |
| 行业信号迁移到个股 | [行业信号迁移](research/results/research_e007_stock_transfer/E007行业信号迁移到个股.md) · [个股复核频率](research/results/research_stock_sector_cadence/个股策略频率检验.md) |
| 个股动量 | [动量与追强](research/results/research_stock_sector_momentum/个股动量与追强检验.md) |

统一口径和样本规则见[统一回测口径](个人量化库/统一回测口径.md)及[ETF 研究覆盖约定](个人量化库/ETF研究样本覆盖约定.md)。

## 代码与复现

- `src/` 存放数据访问和回测、复核模块。
- `research/scripts/` 存放各项研究及复现入口。
- `research/results/` 存放代表性历史报告、图表和汇总。报告中提到的部分底表由本地研究流程生成。
- `tools/` 和 `tests/` 存放数据准备、维护与核验工具。

使用 Python 3.11。克隆后从仓库目录执行：

```powershell
python -m pip install -r requirements.txt
python run.py --list
```

行情、财务、指数成分和部分流程中间数据需要单独按相应数据源权限准备。Tushare 凭据通过本机环境变量 `TUSHARE_TOKEN` 或已忽略的根目录 `token.txt` 配置，参见 [A 股本地研究数据仓库](docs/A股本地数据仓库.md)。部分历史实验使用特定版本的本地缓存。使用 AkShare 的辅助工具需要另外安装 `akshare`。
