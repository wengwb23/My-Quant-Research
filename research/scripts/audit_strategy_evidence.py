"""Read-only research evidence audit; no new model selection or trading changes."""
from pathlib import Path
import sys,json,hashlib,re,csv,ast
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
import numpy as np
OUT=ROOT/'research/results/research_strategy_evidence_audit_results'
RESULTS=ROOT/'research/results'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True)
 livepaths=[ROOT/p for p in ['etf_daily_review.py','src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_fee_policy.json','etf_frozen_tracking.py']]
 livebefore={str(p.relative_to(ROOT)):sha(p) for p in livepaths}
 inventory=[]
 for folder in sorted(RESULTS.iterdir()):
  if not folder.is_dir() or folder==OUT:continue
  protocols=sorted(folder.glob('*protocol*.json'));notes=[]
  for p in protocols:
   try:
    v=json.loads(p.read_text(encoding='utf-8-sig'));stamp=next((v[k] for k in ['registered_at','created','created_at','date'] if k in v),None)
    notes.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),declared_time=stamp))
   except (ValueError,TypeError):notes.append(dict(path=p.relative_to(ROOT).as_posix(),error='unreadable_json'))
  inventory.append(dict(directory=folder.name,protocol_files=len(protocols),reports=len(list(folder.glob('*.md'))),csv_tables=len(list(folder.glob('*.csv'))),protocols=json.dumps(notes,ensure_ascii=False)))
 pd.DataFrame(inventory).to_csv(OUT/'research_inventory.csv',index=False)
 sources={
  'frozen_metrics':RESULTS/'research_etf_frozen_validation_results/deterministic_metrics.csv',
  'permutations':RESULTS/'research_etf_frozen_validation_results/permutation_summary.csv',
  'grid':RESULTS/'research_etf_frozen_validation_results/grid_ranges.csv',
  'modules':RESULTS/'research_etf_module_mechanisms_results/account_metrics.csv',
  'conditional':RESULTS/'research_etf_module_mechanisms_results/conditional_differences.csv',
  'breadth_regression':RESULTS/'research_etf_module_mechanisms_results/breadth_regressions.csv',
  'passive_metrics':RESULTS/'research_etf_passive_filter_results/metrics.csv',
  'single_random':RESULTS/'research_low_single_identification_results/random_summary.csv',
  'single_metrics':RESULTS/'research_low_single_identification_results/metrics.csv',
  'single_exclusions':RESULTS/'research_low_single_identification_results/paired_exclusions.csv',
  'low_rotation_metrics':RESULTS/'research_etf_lowvol_rotation_results/metrics.csv',
 }
 tables={k:pd.read_csv(p) for k,p in sources.items()}
 (OUT/'input_fingerprints.json').write_text(json.dumps({k:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),rows=len(tables[k])) for k,p in sources.items()},ensure_ascii=False,indent=2),encoding='utf-8')
 frozen=tables['frozen_metrics'];modules=tables['modules'];passive=tables['passive_metrics']
 benchmark=[]
 for name in ['original','pool_equal','state_pool_equal']:
  r=frozen[frozen.name.eq(name)].iloc[0].to_dict();r.update(source='frozen_validation',audit_label=name);benchmark.append(r)
 for name in ['always_A_tilt','always_lowvol','always_raw_tilt','raw_single_equal','raw_single_tilt','A_single_tilt']:
  # Read exact saved names; absent aliases are handled below without creating results.
  s=modules[modules.name.eq(name)]
  if len(s):r=s.iloc[0].to_dict();r.update(source='module_mechanisms',audit_label=name);benchmark.append(r)
 for r in modules.to_dict('records'):
  if r.get('branch')!='switch' and r['name'] not in [x['name'] for x in benchmark]:r.update(source='module_mechanisms',audit_label=r['name']);benchmark.append(r)
 r=passive[(passive.test=='full')&(passive.cost=='standard')&(passive.capital==10000)&(passive.name=='passive_500')].iloc[0].to_dict();r.update(source='passive_filter',audit_label='execution_candidate_passive500');benchmark.append(r)
 bm=pd.DataFrame(benchmark);bm.to_csv(OUT/'verified_benchmarks.csv',index=False)
 original=frozen[frozen.name.eq('original')].iloc[0];module_original=modules[modules.name.eq('A_dual_tilt')].iloc[0]
 assert np.isclose(original.net_return,module_original.net_return)
 assert np.isclose(r['net_return'],2.21781)
 manifest=json.loads((ROOT/'etf_frozen_forward/manifest.json').read_text(encoding='utf-8'));status=json.loads((ROOT/'etf_frozen_forward/status.json').read_text(encoding='utf-8'))
 hashchecks=[]
 for filename,expected in manifest['source_hashes'].items():
  path=project_paths.source_path(filename)
  hashchecks.append(dict(name=filename,resolved_path=path.relative_to(ROOT).as_posix(),exists=path.exists(),hash_matches=path.exists() and sha(path)==expected))
 pd.DataFrame(hashchecks).to_csv(OUT/'legacy_forward_source_hashes.csv',index=False)
 # Record evidence of wiring, not inference from a file named frozen.
 source=(ROOT/'src/etf_daily_review.py').read_text(encoding='utf-8')
 frozen_kernel=ast.parse((ROOT/'etf_frozen_forward/snapshot/frozen_selection.py').read_text(encoding='utf-8'))
 def function_ast(text,name):
  tree=ast.parse(text) if isinstance(text,str) else text
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
  return ast.dump(node,include_attributes=False)
 core_equal={name:function_ast(source,name)==function_ast(frozen_kernel,name) for name in ['select','apply_target_weights']}
 core_equal['frames']=function_ast(project_paths.source_path('research_etf_residual.py').read_text(encoding='utf-8'),'frames')==function_ast(frozen_kernel,'frames')
 wiring=bool(re.search(r'(^|\n)\s*(?:from\s+etf_frozen_tracking\s+import|import\s+etf_frozen_tracking)',source))
 recordpaths=list((ROOT/'etf_frozen_forward').glob('signals/*.json'))
 forward=dict(manifest=manifest,status=status,daily_entry_imports_tracker=wiring,signal_json_files=len(recordpaths),source_hash_comparisons=hashchecks,core_function_AST_matches=core_equal,
  interpretation='No documented forward results. Old status may be stale; source differences can be layout changes, not automatically rule changes. Do not silently refresh frozen hashes or backfill trades.')
 (OUT/'forward_audit.json').write_text(json.dumps(forward,ensure_ascii=False,indent=2),encoding='utf-8')
 # Trace each parameter to the actual implementation rather than unrelated old config files.
 parameters=[
  ('20交易日收益/广度/波动窗口','经验期限，无最优理论证明','主代码select与frames','多轮窗口比较；保留历史候选'),
  ('广度70%','历史状态分界，无理论最优证明','主代码select','60/70/80结果差异大；关键选择风险'),
  ('五只行业ETF','分散与账户成本折中，经过比较','主代码select.head(5)','4/5/6有收益差异；非先验唯一值'),
  ('5个百分点权重间隔','经验配权，经过多档比较','RANK_WEIGHTS_5','不是风险定理推导出的最优权重'),
  ('60/252日β各半','短长估计混合，经验设定','主代码select','回归斜率可算，不意味着窗口和混合权重最优'),
  ('因子300与500−300','可观测参照代理','主代码select','不能等同纯市场与纯Size，行业/风格仍混合'),
  ('两窗口A均超过截面中位数','持续性假说筛选','主代码persistent','模块拆解增益不明确；中位数也属规则选择'),
  ('252日至少240报价/20日500万元成交额','质量与流动性过滤','主代码select','有执行理由；具体数值仍经验，历史池存在覆盖选择'),
  ('小额500元过滤','最低费5元/1%费用容忍的候选','研究passive_engine','费用代数明确；1%容忍非最优理论，当前每日目标未自动加入此规则')]
 pd.DataFrame(parameters,columns=['parameter','source_type','implementation','audit_judgment']).to_csv(OUT/'parameter_ledger.csv',index=False)
 claims=[
  ('账户能复现、费用整手公司行动已做核验','较强：实现层','多引擎逐日核对与源表一致','不能推出未来可盈利'),
  ('A在已研究池中具有排序信息','中等：条件历史证据','三组5000次置换、模块拆解','研究选择未校正；风格与行业交换性有限'),
  ('高广度时追强比低波更有利','中等偏弱：状态关联','24期高状态，配对区间正','控制市场后连续广度独立信息未明确'),
  ('70%是合理且最优阈值','不支持最优性','阈值敏感；没有理论推导','保留为经验定义，不能宣称普适'),
  ('双窗口筛选提高收益','弱/未确认','单窗口对照历史收益更高','不能凭原故事认定必要，也不直接换成新赢家'),
  ('5个百分点倾斜是全面优化','需降级','已研究高广度期内有增益','多档历史筛选；集中风险；无新数据确认'),
  ('低广度低波可防亏损','不支持','弱市与个人区间仍亏','低波主要改变风险，非绝对收益保证'),
  ('被动小额过滤可改善1万元经济性','中等：执行机制较清楚','成本、资金规模与零费用反证','不是新Alpha；阈值和适用账户仍需冻结验证'),
  ('低广度半仓一只是通用改良','明显降级','银行剔除失败、前五随机不突出','银行暴露与2022风险控制解释重要'),
  ('存在可靠的样本外表现','目前无可核查支持','前向状态0登记，入口未接线','不把旧年份重切或事后方案称样本外')]
 pd.DataFrame(claims,columns=['claim','evidence_grade','support','limit']).to_csv(OUT/'claim_register.csv',index=False)
 lines=['# 广度择势ETF：研究证据审计','','审计日期2026-11-15。此文只重读、核对已有证据，不新增参数优化，不修改实盘或旧冻结记录。',
 '','## 审计结论','','**策略有值得保留的历史信息，但尚未建立经研究选择校正、可独立前向确认的收益证据。应将它称为历史候选策略，而非已证实稳健的实盘优势。**',
 '', '不能把后来半仓一只的失败直接推广为原A毫无信息：原A在固定池、固定广度下的条件置换很强。也不能因置换很强便宣称已排除过拟合：产生A、门槛、窗口与权重的整条选择过程没有被随机化。',
 '',f'本轮索引到{len(inventory)}个既有研究结果目录（含非ETF研究），其中{sum(x["protocol_files"]>0 for x in inventory)}个含名称匹配protocol的JSON。目录数、账户数、置换次数、滚动起点都不等于独立试验数。档案不能完整还原所有人工尝试，故不编造“有效试验次数”或精确过拟合概率。',
 '','## 1. 当前运行版本究竟是什么','','当前入口是根目录etf_daily_review.py，经project_paths跳转至src/etf_daily_review.py。select按20日上涨行业比例计算广度，B≥70%使用A双窗口强势筛选，不足五只补低波；apply_target_weights施加30/25/20/15/10，其余五只20%。A用60/252日回归β各半，参照300及500−300。',
 '', '研究中的500元被动小额过滤是单独执行候选，不等于当前选出目标自动实施了过滤。221.78%的候选收益与214.58%的原研究版本应分别标注。历史原池的结果也不能自动代表当前扩容池的全历史表现。',
 '', '项目根目录etf_rotation_frozen_v1.json记录的是早期成交量单槽轮换规则；etf_volatility_config.json是另一个早期周频配置。不能因文件名含frozen或config，就将其当作当前广度择势的唯一规范。审计按实际代码、账户来源和元数据识别版本，没有删除旧文件。',
 '','## 2. 参数来源账本','','| 参数 | 来源 | 审计判断 |','|---|---|---|']
 for name,kind,implementation,judgment in parameters:lines.append(f'| {name} | {kind} | {judgment} |')
 lines+=['','回归能数学地算出β，不代表选用哪两个因子、哪个期限和怎样混合也由数学唯一决定。广度阈值、仓位数量与配权间隔同理。理论动机和事后最优性必须分别表述。',
 '','## 3. 同口径已保存的基准','','以下均为旧历史2020-01-02—2026-11-02、1万元、实际交易约束账户，尚非新样本外。来源和全部指标见verified_benchmarks.csv，不能把净收益与理想无成本毛收益混排。',
 '', '| 方案 | 净收益 | 年化 | 波动 | 夏普 | 年化α | β | 最大回撤 |','|---|---:|---:|---:|---:|---:|---:|']
 for r in bm.to_dict('records'):lines.append(f'| {r["audit_label"]} | {r["net_return"]:.2%} | {r["cagr"]:.2%} | {r["volatility"]:.2%} | {r["sharpe"]:.3f} | {r["alpha"]:.2%} | {r["beta"]:.3f} | {r["max_drawdown"]:.2%} |')
 lines+=['','原策略214.58%优于同池等权−9.22%，但后者在1万元账户受更多订单和最低佣金影响；理想毛收益对照仍有差别，却不构成可直接成交收益。基准不是单一输赢结论，需同时看持仓数和成本暴露。所有完整表仍包含修复期、换手和调仓，本文未重算这些指标。',
 '','## 4. A的支持与反证必须同时保留','','原A三组置换每组5000条路径，主统计预先固定为全期净收益：全池打乱、波动组内打乱、仅合格名单内打乱的单侧条件尾部分别约0.00020、0.00020、0.00120。它们支持“固定这个规则后，行业身份与A排序在这段历史中有关联”。',
 '', '但行业未必可交换，低波分组未中性化行业结构与其他风格，且历史赢家是在此前选择后才被冻结。该概率不是未来失败概率，也不是整个研究过程中发现假信号的概率。不能用其为全部设计背书。',
 '', '模块拆解中高广度仅24期，A对原始涨幅每期平均增益1.711个百分点，正向13/24，月度增益中位数仅0.140个百分点。前后段均值相近但各自区间跨零。存在少数大行情贡献，不能描述为每期稳定获胜。',
 '', '同一20日/五只下，广度60%净收益57.40%，70%214.58%，80%139.54%。窗口和持仓数附近有正收益区域，却不是所有参数都平坦的平台；70%敏感性必须明确。',
 '', '广度连续回归控制过去市场收益、500−300及市场波动后，“追强减低波”系数t约−0.23，没有确认独立增量。高状态组平均好，不等于广度提供了超出市场趋势的稳定预测力。双窗口相对仅当前A排名没有明确增益。',
 '', '最近半仓一只候选，银行剔除后优势消失；低波前五随机500条有109条超过候选；固定银行事后对照更好。它应降级，不能因为总收益261.71%大于原策略而升级。',
 '','## 5. 证据分级','','分级是对当前证据的定性审计，不是统计置信概率。',
 '', '| 判断 | 当前证据级别 | 支持 | 限制 |','|---|---|---|---|']
 for claim,grade,support,limit in claims:lines.append(f'| {claim} | {grade} | {support} | {limit} |')
 lines+=['','## 6. 为什么目前不能给出准确过拟合概率','','检验日期前登记，只能约束那一轮，不能抹掉此前看过的数据。年度/留一年/滚动起点都复用旧行情；强相关的账户、费用档位和置换不能简单相加当独立试验。',
 '', '档案没有完整记录每次人的选择和放弃理由，候选之间又高度相关。此时给所有历史收益补一个Bonferroni系数，或凭目录数计算Deflated Sharpe/PBO，会制造精确错觉。缺少完整候选和当时选择过程时，不报告这些数字。重做旧历史训练/验证划分也不能追溯恢复真正未见数据。',
 '', '本轮协议JSON时间为本地自报信息，文件哈希证明当前内容一致，不是独立时间戳。不能把有protocol.json等同于从未看过历史的预注册。研究过程的过拟合无法用“代码无未来函数”替代检查。',
 '','## 7. 前向证据核查','','旧manifest声明2026-11-11冻结、首个入场月2026-12，登记目录835只；status仍停留在2026-11-11、registered_signals=0。当前每日入口没有导入或调用冻结跟踪器。现有记录未证明前向成绩，不补填11月收益，不把旧状态当成今天已运行的证明。',
 '', f'核对旧manifest的{len(hashchecks)}个源文件，'+str(sum(v['hash_matches'] for v in hashchecks))+'个当前解析源与旧哈希一致。进一步静态比较select、apply_target_weights和frames三个函数的语法树，结果为'+str(core_equal)+'。核心函数一致与全程序哈希变化应分别说明；这不是端到端输入管道重放，不能宣称完整冻结链无变化。原始哈希和状态保持不动，详细见forward_audit.json。',
 '', '此前“冻结版本前向登记已经接入每日复核”的旧报告描述，至少不再适用于当前入口。五个新普涨信号只能作为一次初步描述检查，远不足以保证统计可信。',
 '','## 8. 后续验证约束','','这是拟采用的研究约束，不会自动发单、创建后台任务或恢复旧跟踪。',
 '', '1. 当前所有已研究到的历史标为开发样本；各变体保留档案，不再挑最高收益替换实盘。原策略与passive500执行候选分成两个独立版本。',
 '2. 若启动新的前向版本，先解决运行入口、冻结内核、ETF目录及代码哈希差异。以事先登记的规则和当时输入计算目标，在执行前保存，漏登就记漏登。旧交易不回填。最早可用新的月末信号为2026年11月末、对应12月入场，是否有效取决于届时是否提前完成登记。',
 '3. 只固定少量对照：原策略、始终低波五只、始终当前A前五、同池等权。费用、报价与公司行动同源；低资金等权成本明显，因此同时保存毛收益诊断。对照不随未来输赢更换。',
 '4. 主目标采用原策略相对同池等权的累计净收益差，并保留月度配对差；次指标按统一约定报告收益、年化、波动、夏普、α/β、最大回撤与修复、换手和调仓。季度复核数据/执行，累计至少24个月及足够高低状态后再作阶段性效果评价；24个月仍不保证显著，不能提前按最佳曲线结束。',
 '5. 后续每项新规则只登记一个主要比较和失败条件；看过结果再改变规则，必须另立版本并重新累计未来样本。未出现想要的状态不是失败，也不能无限追加入选条件。',
 '','## 9. 现在应如何称呼这套策略','','建议统一描述为：“一套基于行业上涨广度切换追强与低波配置的ETF历史候选策略；A在既有样本中有条件排序证据，但参数最优性、独立市场状态信息与未来收益尚未确认。”',
 '', '实盘本身是新数据观察，但资金实际交易不能替代提前登记规则与完整账本。暂不将任何新增仓位或行业排除写入每日目标。',
 '', '[参数账本](parameter_ledger.csv) · [结论证据表](claim_register.csv) · [基准完整指标](verified_benchmarks.csv) · [历史研究目录](research_inventory.csv) · [前向审查](forward_audit.json) · [输入哈希](input_fingerprints.json)']
 (OUT/'策略证据审计.md').write_text('\n'.join(lines),encoding='utf-8')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,3,figsize=(16,5.5),constrained_layout=True)
 selected=['pool_equal','always_low','A_always_strength','raw_single_tilt','original','A_single_tilt','execution_candidate_passive500']
 labels=['同池等权','始终低波','始终追强A','广度切换原始涨幅','原策略','只用当前A对照','小额过滤候选']
 bars=bm.set_index('audit_label').reindex(selected)
 axes[0].barh(labels,bars.net_return*100,color='#4689a3');axes[0].axvline(0,color='grey',lw=1);axes[0].set(title='同一旧历史的账户对照',xlabel='累计净收益（%）')
 grid=tables['grid']
 axes[1].errorbar(grid.threshold*100,grid.cagr_median*100,yerr=np.array([(grid.cagr_median-grid.cagr_min)*100,(grid.cagr_max-grid.cagr_median)*100]),fmt='o',capsize=6,color='#bb533d')
 axes[1].set(title='广度阈值敏感性',xlabel='阈值（%）',ylabel='年化收益（%）');axes[1].set_xticks([60,70,80]);axes[1].text(.03,.02,'点为窗口/持仓网格中位数\n线为最小至最大，非置信区间',transform=axes[1].transAxes,fontsize=9)
 conditional=tables['conditional'];sub=conditional[(conditional.comparison=='A_vs_raw')&conditional.condition.isin(['high','early_high','late_high','low'])].set_index('condition').reindex(['high','early_high','late_high','low'])
 axes[2].errorbar(range(4),sub['mean']*100,yerr=np.array([(sub['mean']-sub.ci_low)*100,(sub.ci_high-sub['mean'])*100]),fmt='o',capsize=5,color='#4689a3');axes[2].axhline(0,color='grey',lw=1)
 axes[2].set_xticks(range(4),['高广度\n24期','前段高\n11期','后段高\n13期','低广度\n58期']);axes[2].set(title='A对原始涨幅的月均增益',ylabel='百分点（旧研究条件95%区间）')
 fig.suptitle('证据审计：历史收益、参数敏感性与有限状态样本\n2020—2026已研究样本；没有新增样本外收益',fontsize=14)
 fig.savefig(OUT/'evidence_audit.png',dpi=160);plt.close(fig)
 with (OUT/'策略证据审计.md').open('a',encoding='utf-8') as f:f.write('\n\n![历史证据与边界](evidence_audit.png)\n')
 assert all(sha(ROOT/p)==h for p,h in livebefore.items())
 for p in OUT.glob('*.md'):
  for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):assert (p.parent/target).exists()
 (OUT/'checks.json').write_text(json.dumps(dict(original_cross_report_metrics_match=True,passive500_return_matches=True,live_files_unchanged=True,report_links_valid=True,inventory_directories=len(inventory),input_tables=len(sources),benchmarks=len(bm)),indent=2),encoding='utf-8')
 print(bm[['audit_label','net_return','sharpe']].to_string(index=False));print('FORWARD',wiring,status.get('registered_signals'),hashchecks);print('AUDIT PASSED')

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
