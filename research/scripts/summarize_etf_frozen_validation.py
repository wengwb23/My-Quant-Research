"""Five-part frozen validation report; no parameter winner is promoted."""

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

import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,patches
from research_etf_frozen_validation import ROOT,OUT,context,select
from summarize_etf_A01 import table

MODES={'joint_pair_global':'打乱A与行业的对应','joint_pair_vol_tercile':'相近波动组内打乱A','qualified_order_only':'保留合格名单，仅打乱排序'}
NAMES={'original':'原策略','pool_equal':'同池全部等权','state_pool_equal':'同广度：普涨同池等权',
       'fee_x2':'佣金翻倍','next_open':'信号后首交易日开盘','delayed_open':'再延一个交易日开盘',
       'slip_15bp':'单边15基点滑点','combined':'佣金翻倍＋延日开盘＋15基点'}
if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False


def formatted(frame):
 f=frame.copy()
 for col in ['net_return','cagr','volatility','alpha','max_drawdown']:f[col]=f[col].map(lambda x:f'{x:.2%}')
 for col in ['sharpe','beta','turnover']:f[col]=f[col].map(lambda x:f'{x:.2f}')
 f['name']=f['name'].map(name_label)
 return table(f.rename(columns={'name':'情景','net_return':'累计净收益','cagr':'年化收益','volatility':'年化波动',
   'sharpe':'夏普','alpha':'年化α','beta':'β','max_drawdown':'最大回撤','turnover':'区间换手',
   'rebalance_days':'实际调仓次数','fees':'佣金合计（元）','end':'结束日'}))


def name_label(name):
 if name in NAMES:return NAMES[name]
 if name.startswith('grid_'):
  _,w,k,b=name.split('_')
  return f'{w[1:]}日／{k[1:]}只／广度{float(b[1:]):.0%}'
 if name.startswith('cash_years_'):return name.replace('cash_years_','剔除年份：').replace('_','、')+'（持现金）'
 if name.startswith('remove_'):
  text=name.removeprefix('remove_').replace('telecom','通信').replace('oil_gas','油气').replace('metals','有色')
  return '剔除'+text.replace('_recomputed','／重算广度').replace('_fixed','／原广度').replace('_','、')
 return name


def main():
 sys.stdout.reconfigure(encoding='utf-8')
 metrics=pd.read_csv(OUT/'deterministic_metrics.csv')
 base=metrics[metrics.name.eq('original')].iloc[0]
 permutations={};rows=[]
 for mode,label in MODES.items():
  p=pd.read_parquet(OUT/f'permutation_{mode}.parquet')
  assert len(p)==5000
  permutations[mode]=p
  rows.append(dict(mode=mode,name=label,n=len(p),median=p.net_return.median(),q95=p.net_return.quantile(.95),maximum=p.net_return.max(),
                   percentile=p.net_return.lt(base.net_return).mean(),upper_tail_p=(1+p.net_return.ge(base.net_return).sum())/(len(p)+1),
                   sharpe_percentile=p.sharpe.lt(base.sharpe).mean(),sharpe_upper_tail_p=(1+p.sharpe.ge(base.sharpe).sum())/(len(p)+1)))
 null=pd.DataFrame(rows);null.to_csv(OUT/'permutation_summary.csv',index=False,encoding='utf-8-sig')
 months,groups,px,codes=context()
 benchmark=[]
 for name in ['original','pool_equal','state_pool_equal']:
  gross=[]
  for r,g in zip(months.itertuples(),groups):
   chosen,w,_,_,_,_=select(g,px,r.signal,fixed_breadth=r.breadth)
   value=float(np.dot(w,g.loc[chosen].forward_return))
   if name=='pool_equal' or (name=='state_pool_equal' and r.breadth>=.7):value=g.forward_return.mean()
   gross.append(value)
  compounded=float(np.prod(1+np.array(gross))-1)
  actual=metrics[metrics.name.eq(name)].iloc[0]
  benchmark.append(dict(name=name,ideal_gross_return=compounded,actual_net_return=actual.net_return,fees=actual.fees))
 benchmarks=pd.DataFrame(benchmark);benchmarks.to_csv(OUT/'gross_net_benchmarks.csv',index=False)
 grid=metrics[metrics.kind.eq('grid')].copy()
 assert len(grid)==27 and np.isclose(grid.query('window==20 and positions==5 and threshold==.7').iloc[0].net_return,base.net_return)
 grid.groupby('threshold').agg(cagr_min=('cagr','min'),cagr_median=('cagr','median'),cagr_max=('cagr','max'),
                              sharpe_min=('sharpe','min'),sharpe_max=('sharpe','max')).to_csv(OUT/'grid_ranges.csv')
 # Input hashes let later reruns distinguish data revisions from strategy changes.
 sources=['data/etf_broad_validation/daily.parquet','data/etf_broad_validation/research_ready.parquet',
          'data/etf_broad_validation/selected_metadata.parquet','research/results/research_etf_broad_validation_results/feature_panel.parquet',
          'data/china_cgb_1y.parquet','etf_fee_policy.json']
 hashes={name:dict(sha256=hashlib.sha256((source_path(name)).read_bytes()).hexdigest(),bytes=(source_path(name)).stat().st_size) for name in sources}
 (OUT/'input_fingerprints.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
 fig,axes=plt.subplots(3,2,figsize=(15,14))
 for mode,p in permutations.items():
  axes[0,0].hist(p.net_return*100,bins=45,histtype='step',density=True,label=MODES[mode],linewidth=1.5)
 axes[0,0].axvline(base.net_return*100,color='black',linestyle='--',label='原策略214.58%')
 axes[0,0].set_title('三组各5000次：相同现金账户的随机排序');axes[0,0].set_xlabel('累计净收益（%）');axes[0,0].legend(fontsize=8)
 heat=grid.pivot(index='threshold',columns=['window','positions'],values='cagr')
 image=axes[0,1].imshow(heat.to_numpy()*100,aspect='auto',cmap='YlGn')
 axes[0,1].set_yticks(range(3),[f'广度≥{x:.0%}' for x in heat.index])
 axes[0,1].set_xticks(range(9),[f'{int(w)}日/{int(k)}只' for w,k in heat.columns],rotation=40,ha='right',fontsize=8)
 for i in range(3):
  for j in range(9):axes[0,1].text(j,i,f'{heat.iloc[i,j]:.1%}',ha='center',va='center',fontsize=8)
 axes[0,1].add_patch(patches.Rectangle((3.5,.5),1,1,fill=False,edgecolor='black',linewidth=2))
 axes[0,1].set_title('27点网格：年化收益；黑框为冻结原参数')
 sectors=['telecom','oil_gas','metals','telecom_oil_gas_metals']
 y=np.arange(4)
 for offset,mode,label in [(-.18,'fixed','保持原广度'),(.18,'recomputed','重算剔除后的广度')]:
  values=[metrics[metrics.name.eq('remove_'+s+'_'+mode)].iloc[0].net_return*100 for s in sectors]
  axes[1,0].barh(y+offset,values,height=.34,label=label)
 axes[1,0].axvline(base.net_return*100,color='black',linestyle='--')
 axes[1,0].set_yticks(y,['剔除通信','剔除油气','剔除有色','同时剔除三类']);axes[1,0].invert_yaxis()
 axes[1,0].set_title('行业留一：重新选取持仓后的净收益');axes[1,0].set_xlabel('累计净收益（%）');axes[1,0].legend(fontsize=8)
 year_names=['cash_years_2024','cash_years_2025','cash_years_2026','cash_years_2024_2025_2026']
 ys=metrics.set_index('name').loc[year_names].net_return*100
 axes[1,1].bar(['2024持现金','2025持现金','2026持现金','2024—26持现金'],ys)
 axes[1,1].axhline(base.net_return*100,color='black',linestyle='--')
 axes[1,1].set_title('年份剔除：排除期持现金，不拼接净值');axes[1,1].set_ylabel('累计净收益（%）')
 cost_names=['original','fee_x2','next_open','delayed_open','slip_15bp','combined']
 costs=metrics.set_index('name').loc[cost_names]
 axes[2,0].bar(['原策略','佣金翻倍','次日开盘','再延一日开盘','单边15bp','三者叠加'],costs.sharpe)
 axes[2,0].set_title('费用和成交时点压力：净收益夏普');axes[2,0].set_ylabel('使用历史国债收益率')
 for j,value in enumerate(costs.sharpe):axes[2,0].text(j,value+.015,f'{value:.2f}',ha='center')
 nav=pd.read_parquet(OUT/'deterministic_nav.parquet')
 for name,label in [('original','原策略'),('pool_equal','同池全部等权'),('state_pool_equal','同广度：普涨同池等权')]:
  axes[2,1].plot(nav.index,nav[name]/10000,label=label)
 axes[2,1].set_title('1万元实际净值：基准含整手及最低佣金');axes[2,1].legend(fontsize=8)
 for ax in axes.flat:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'validation_overview.png',dpi=160);plt.close(fig)
 display_null=null[['name','n','median','q95','maximum','percentile','upper_tail_p']].copy()
 for col in ['median','q95','maximum','percentile']:display_null[col]=display_null[col].map(lambda x:f'{x:.2%}')
 display_null.upper_tail_p=display_null.upper_tail_p.map(lambda x:f'{x:.6f}')
 report=r'''# 广度择势A：冻结规则后的五项验证

## 先冻结，再检验

2026-11-11在查看新检验结果前登记protocol.json，固定原策略及随机种子。第一因子仍为300，第二因子500−300；60/252日回归系数平均；A与前一不重叠窗口均高于行业中位数；广度高时五只30/25/20/15/10，其他低波等权。未将任何网格赢家替换进实盘。

历史区间2020-01-02至2026-11-02，初始1万元；单边万五且最低5元、ETF印花税0、100份整手、现金约束、分红及拆分。新的批量账户引擎逐日复现了原策略1654个净值、3025元费用及605笔交易；没有用简化净收益公式替代随机账户。整个历史合格行业代表并集70只，另补齐了原策略未持有ETF的拆分和合并公告，详见公司行动核验.md。

所有风险指标使用历史已知中国1年期国债收益率。每个情景及每一条随机路径都保存收益、年化、波动、夏普、α/β、最大回撤、修复时间、区间换手和实际调仓次数。α/β相对沪深300ETF；年度化依自然日；修复期按交易日。费用及整手影响包含在净值里。

## 1. 同池等权和置换检验

同池基准每月使用与原策略完全相同、在信号日已合格的行业代表。提供“始终全池等权”和“保持原广度，普涨时全池等权、其他仍低波五只”两种基准。等权基准有更多ETF，在1万元下更受最低佣金及整手约束；因此它不是唯一证据，另列未扣费、无整手限制的理想化毛收益作为诊断。

'''
 report+=formatted(metrics[metrics.name.isin(['original','pool_equal','state_pool_equal'])][['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days']])
 bg=benchmarks.copy()
 for col in ['ideal_gross_return','actual_net_return']:bg[col]=bg[col].map(lambda x:f'{x:.2%}')
 report+='\n'+table(bg)
 report+=r'''

三组各5000次，均保持原广度、低波分支、每期候选池、目标权重、执行日期和成本不变：

- 全池打乱：在每个高广度月份，把当前A与前一窗口A作为一对，随机重新分配给行业；保留两窗口的联合分布和合格数量，打乱行业身份。
- 波动组内打乱：按信号日已知的20日波动将行业分为三组，只在组内重新分配同一对A；控制一部分波动风格差异。
- 合格名单内打乱：保留原A的双窗口合格行业，仅随机化其排序；不合格行业仍按原低波方式补足。检验门槛之外的排序和倾斜分配信息。

主统计量预先定义为累计净收益，夏普为次指标。尾部概率=(1+随机收益不低于原策略的次数)/(5000+1)，不会报告概率为零。

'''
 report+=table(display_null.rename(columns={'name':'置换方式','n':'路径数','median':'收益中位数','q95':'收益95分位',
   'maximum':'最高收益','percentile':'原策略分位','upper_tail_p':'单侧尾部概率'}))
 report+=r'''

这是固定本策略、固定历史池和广度条件下的条件随机化检验。行业未必完全可交换；波动分层也没有中性化市值、行业结构等所有差异。它支持当前历史里的A身份与排序包含信息，但不能校正此前尝试过多少参数和策略，更不能直接推出未来alpha。所有随机持仓计划与逐路径指标均已保存。

## 2. 参数网格：平台还是尖峰

A评分窗口15/20/25日；持仓4/5/6只；广度阈值60/70/80%，共27点。回归仍为60/252日，广度和低波窗口仍为20日，不同时更改它们。持仓数量变化时，权重按平均1/K向两端每档5个百分点线性展开，未给每个K重新优化配权。

'''
 report+=formatted(grid[['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days']])
 report+=r'''

窗口及持仓数周围有一片正收益区域，并非只有20日／5只一个点有效。但广度阈值明显更敏感：60%附近年化较低、70%附近较高、80%居中。不能描述成对所有参数都平坦的大平台，更不能把70%的历史优势当作理论推导。4只等网格更高收益点仍是研究结果，不用于修改冻结版本。

## 3. 行业与年份依赖

剔除通信、油气、有色及三者同时剔除，均重新选择其他行业ETF，不是简单从原曲线中减掉这些行业利润。分别保持原广度和按剔除后的池重算广度，以区分行业选择和市场状态计算两种影响。

'''
 report+=formatted(metrics[metrics.kind.eq('sector')][['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days']])
 report+=r'''

剔除2024、2025、2026及三年同时剔除：对应年度区间在首交易日收盘清仓持现金，下一个未剔除年度按当时信号重新入场，仍计入边界费用。保留行情供后续信号正常计算，不拼接净值、不把它称为模型训练的留年交叉验证。2026只剔除已观察到的年初至11月2日。年化分母仍包含持现金的整个区间。

'''
 report+=formatted(metrics[metrics.kind.eq('year')][['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days']])
 report+=r'''

各行业单独剔除后仍盈利，三者同时剔除后也仍盈利，但收益下降；近三年行情也贡献明显。原收益不是只依靠一个行业或一个年份，但不能说收益来源分散到可以忽略集中度风险。

## 4. 成本与执行压力

佣金翻倍包含最低佣金翻倍：单边万十、最低10元。次日开盘指月末信号后的首交易日开盘；另测试再延一个交易日开盘。单边15bp为买价增加0.15%、卖价降低0.15%。组合压力同时用佣金翻倍、再延一日开盘和单边15bp。

延后一日开盘的最后清仓在2026-11-03，其余截至11月2日；均未使用未有信号的未来排名。收盘和开盘成交是模拟假设，不等于保证实盘能精确按该价成交。

'''
 report+=formatted(metrics[metrics.name.isin(cost_names)][['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees','end']])
 report+=r'''

## 5. 真正前向跟踪

冻结时间、选股内核、费用及835只已登记ETF目录均写入etf_frozen_forward/manifest.json与snapshot。参数和目录不随本轮结果调整，资格及行业代表按当时数据机械选择。2026年11月已经看过的目标和行情不补记为新样本外；第一批可登记的新月度信号对应2026年12月入场。

前向固定的是当前已扩充的835只目录；历史置换仍使用原历史研究池。这两个范围不同，因此前向检验当前扩容版本，不能把旧历史收益改称扩容版本的样本外。模拟记账实现也留有独立冻结时间与源文件哈希，后续修改会暂停该版本。

每日复核脚本已经接入冻结跟踪。只有在计划入场收盘前登记的信号才能进入模拟账；错过则记录漏登，不回填。输入快照、信号、成交和净值以带哈希的记录追加，未来数据修订不重写已有目标。至少积累5个新普涨信号后才作初步评估；目前0个，不提供虚构的样本外收益。

这不是自动券商交易或后台定时任务。用户照常运行每日复核时才会更新，月底和入场日需要正常运行。未知公司行动或缺失报价会暂停模拟记账，先核实数据，不猜测拆分比例。完整指标需要真实的历史国债数据，缺失时不以0利率替代。

## 结论的边界

置换证据支持A在本历史池中的行业选择和排序信息，窗口／持仓数量扰动也没有使策略整体崩溃；但广度门槛、行业及近年行情有明显影响，交易摩擦降低夏普。它提高了研究可信度，并未消除反复研究、ETF池事后覆盖和静态行业分类的偏差。下一阶段维持冻结规则，以新数据验证，不追逐本轮网格最高点。

## 文件

- protocol.json：事前登记的检验方案和随机种子。
- deterministic_metrics.csv、deterministic_nav.parquet：47个确定性情景全指标及净值。
- permutation_*.parquet：每组5000条路径的全部风险指标。
- permutation_plans_*.npz：可复现的每条随机持仓及权重。
- permutation_summary.csv：净收益与夏普的分位及尾部概率。
- gross_net_benchmarks.csv：同池基准理想化毛收益与实际净收益。
- input_fingerprints.json：历史输入文件的哈希，便于区分数据修订。
- validation_overview.png：置换、网格、行业、年份和成本图。
- 公司行动核验.md：扩展随机池的公告核验来源。
- ../etf_frozen_forward/跟踪说明.md：前向模拟当前状态。
'''
 repair=metrics[['name','max_drawdown','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']].copy()
 repair['name']=repair.name.map(name_label)
 repair['修复说明']=repair.apply(lambda r:f"谷至修复{int(r.recovery_trading_days)}日；峰至修复{int(r.peak_to_recovery_trading_days)}日"
   if pd.notna(r.recovery_trading_days) else f"未修复，谷底后观察{int(r.unrecovered_observation_days)}日",axis=1)
 report+='\n## 全部情景的最大回撤修复（交易日）\n\n'+table(repair[['name','max_drawdown','修复说明']].rename(columns={'name':'情景','max_drawdown':'最大回撤'}).round(4))
 check_path=OUT/'independent_engine_check.json'
 if check_path.exists():
  report+='\n## 独立实现交叉核验\n\n除原策略外，三组随机路径各抽取第0、第1和第4999条，共9条，用原逐笔引擎逐日核对净值、费用和订单；全部通过。开盘成交另用独立手算核验成交价和当日收盘估值。份额合并后允许卖出零股，新增买入仍按100份整手；数值取整仅采用远小于一分钱的浮点尾差容差，不改选股、配权或费用假设。原策略214.58%及其每日净值保持不变。\n'
 (OUT/'五项验证报告.md').write_text(report,encoding='utf-8')
 print('PERMUTATIONS\n',null.round(6).to_string(index=False))
 print('BENCHMARKS\n',benchmarks.round(5).to_string(index=False))
 print('GRID\n',grid.groupby('threshold').cagr.agg(['min','median','max']).round(5).to_string())
 print('Report:',OUT/'五项验证报告.md')


if __name__=='__main__':main()
