"""Build navigable result index and update moved daily-review instructions."""
from pathlib import Path
import json,os,re

ROOT=Path(__file__).resolve().parents[2]


def main():
    reg=json.loads((ROOT/'project_structure.json').read_text(encoding='utf-8'))
    lines=['# 研究索引','','研究脚本集中在 `scripts/`，每轮结果集中在 `results/`。历史未通过检验的想法和负面结果保留，供后续避免重复试验。当前每日策略以项目根目录的入口和个人策略库为准。','',
        '运行方式：在项目根目录执行 `python run.py 脚本名.py 参数`，或使用 run.py 的绝对路径。','',
        '## 最近的研究','',
        '- [A的快慢分量：不重叠15/5日、周度松紧、双本金与机制证据](results/research_fast_slow_A_results/A的快慢分量与周度松紧管理检验.md)',
        '- [多时间尺度：月度选行业、日/周提前退出与黄金切换，五池双本金](results/research_multiscale_execution_results/月度选行业与日周度执行的双本金检验.md)',
        '- [黄金预算增量信息：因果均仓/固定半仓、双本金、旧时点循环与成段重采样](results/validate_gold_budget_information_results/动态黄金预算的增量信息检验.md)',
        '- [双本金正式复核：1万/10万、原策略/黄金/限仓/过滤、年度滚动及成交压力](results/research_dual_capital_strategy_audit_results/双本金复核与策略改良充分性评估.md)',
        '- [黄金现金执行层合成：固定500过滤、起点/本金敏感度与整数手数误差](results/research_gold_execution_integration_results/黄金现金执行层合成与起点敏感度检验.md)',
        '- [黄金限仓再优化：五次名义决策、逐次撤销与2014起独立黄金模块](results/research_gold_budget_reference_results/黄金风险参考优化与单事件依赖检验.md)',
        '- [黄金现金对现行实盘规则：隔离行业池差异、仅黄金限仓与不利执行](results/compare_live_rule_gold_defense_results/黄金现金与现行广度择势的比较及改良.md)',
        '- [更广泛风险预算：2018六月起、四个行业池、独立估计与同类仓位置换](results/research_risk_budget_broad_validation_results/更广泛风险预算回测与机制拆解.md)',
        '- [风险预算改良：退出反例、沪深300相对风险仓位、固定半仓及执行压力](results/research_benchmark_risk_budget_results/趋势反转退出与宽基风险预算改良.md)',
        '- [持仓趋势反转：行业与黄金分别退出、旧行情滚动及损益成本拆解](results/research_trend_failure_exits_results/行业与黄金趋势失效退出检验.md)',
        '- [简化候选独立测试：完整指标、六月已有持仓与延迟/滑点压力](results/test_simplified_gold_cash_strategy_results/简化策略独立回测与执行压力检验.md)',
        '- [策略优化：现金回补风险预算、黄金退出频率及资产配置对照](results/research_gold_exit_optimization_results/策略优化_现金风险预算与黄金退出验证.md)',
        '- [保留黄金：现金回补与事前等风险配权的历史失败检验](results/research_cash_only_risk_budget_results/保留黄金与现金回补风险预算优化.md)',
        '- [扩大历史：截至2025的滚动资金回测、2010行业机制及2026六月独立/连续对照](results/research_historical_scope_audit_results/扩大历史回测与分阶段收益来源.md)',
        '- [恢复层收益来源：同择时换篮子、市场Beta缩放及等暴露天数置换](results/research_recovery_profit_sources_results/恢复层的行业风险与择时收益来源.md)',
        '- [两层配置：黄金防守、股票恢复确认、双向退出与假反弹成本](results/research_two_layer_stock_recovery_results/黄金防守与股票恢复两层配置检验.md)',
        '- [黄金与现金稳健性：九组相邻参数、2019扩展、反弹代价与双倍费用](results/research_gold_cash_robustness_results/黄金现金的参数稳定性与反弹代价.md)',
        '- [低广度防御：黄金、白银LOF、趋势过滤与现金的168个账户](results/research_low_breadth_metals_cash_results/低广度的黄金白银与空仓检验.md)',
        '- [A的风格控制：两种模型候选、分层排序置换与72个现金账户](results/research_A_style_controlled_selection_results/A的风格控制与模型改良检验.md)',
        '- [原组合盈亏归因：成长价值暴露、弱市亏损与回撤](results/research_A_expanded_risk_attribution_results/原策略的动态风格与实际盈亏.md)',
        '- [H的外部风险：成长价值、商品、黄金与国债代理](results/research_H_external_risks_results/H中的风格与跨资产风险.md)',
        '- [控制身份和风险后的A：行业与指数效应、标签净化及逐年预测](results/research_A_identity_controls_results/控制行业与风险后的A信息检验.md)',
        '- [H与D分歧：固定40日路径、定义敏感性与失败检验](results/research_A_disagreement_results/H与D分歧后的延续与回吐.md)',
        '- [A的平均水平与近期偏离：72个新增账户及双窗口机制](results/research_A_component_accounts_results/A的平均水平与近期偏离账户检验.md)',
        '- [A内部拆解：截距、近期偏离、行业差额与关键交易日](results/research_A_path_selection_results/A的内部构成与行业趋势.md)',
        '- [A的经济机制：真实市场风格风险、固定11类与同预算排序](results/research_A_economic_mechanism_results/A的市场风险与趋势收益机制.md)',
        '- [扩展行情与分类纠正：收益来源、逐年压力及小额执行改良](results/research_extended_price_history_results/扩大行情检验与收益机制.md)',
        '- [黄金候选审计：过拟合、股票黄金费用归因与去趋势过滤对照](results/audit_low_breadth_gold_sources_results/过拟合风险与收益来源详解.md)',
        '- [低广度投入改良：趋势预算、黄金承接和单向回补的四阶段现金对照](results/research_low_breadth_gold_reentry_results/低广度改良_仓位黄金与回补阶段总结.md)',
        '- [低广度逆势与分散：条件残差信息、广池及行业分散现金回测](results/research_low_breadth_resilience_accounts_results/低广度研究_逆势与分散阶段结论.md)',
        '- [阶段总结与执行改良：原版、被动500及主动小额过滤的独立账户](results/research_stage_execution_review_results/阶段研究总结与策略改良回测.md)',
        '- [坐标运动与ETF关系：固定前后集合及年度向前误差检验](results/research_coordinate_relationship_changes_results/坐标变化与ETF联动延续检验.md)',
        '- [市场坐标系应用：同指数修复状态与全部跨指数配对联动](results/research_coordinates_pair_dynamics_results/市场坐标系与ETF相对波动.md)',
        '- [跨指数ETF共同波动：去除事前市场风格投影后的剩余联动](results/research_etf_neighbor_residuals_results/跨指数共同风险与剩余联动.md)',
        '- [同指数ETF回摆核验：净值、基差与入场前跳空分解](results/research_etf_pair_nav_audit_results/ETF价差回摆的净值与时点核验.md)',
        '- [ETF相对波动：同指数全产品配对与跨指数邻居稳定性](results/research_etf_relative_dynamics_results/ETF共同波动与相对偏离研究.md)',
        '- [弱市机会地图：全市场个股、行业与广池ETF分开验证](results/research_weak_opportunity_map_results/弱市行业ETF与个股机会地图.md)',
        '- [优质国企研究的银行试点：公告时点、四年盈利稳定性与估值](results/research_bank_quality_shelter_results/银行财务韧性与估值试点.md)',
        '- [银行与中石油收益暴露：事前Beta与剔除自身的能源同行对照](results/research_banks_petro_exposures_results/银行与中石油弱市收益的暴露分解.md)',
        '- [中石油与银行股弱市：六大行、其他银行与绝对/相对收益](results/research_banks_petro_weak_results/中石油与银行股的弱市表现研究.md)',
        '- [高开机制：发生频率、条件幅度、条件日内表现与区间解释](results/research_high_open_mechanism_results/高开频率幅度与条件表现研究.md)',
        '- [高开回落混杂：跳空、波动、流动性与风格代理控制](results/research_giveback_controls_results/高开回落的独立信息与混杂检验.md)',
        '- [隔夜/日内分解：低开回升、高开回落与长历史同行业验证](results/research_gap_structure_results/隔夜日内分解与市场规律验证.md)',
        '- [低重叠因子的动态：固定三端点、变化与转向](results/research_factor_transitions_results/低重叠因子的变化与转向研究.md)',
        '- [多类型因子：趋势路径、尾部、波动、流动性及日内结构](results/research_alternative_risk_factors_results/多类型因子与弱市机会研究.md)',
        '- [机会质量与空仓候选：前序留出误差校准及现金比例随机对照](results/research_opportunity_quality_results/机会质量与空仓候选研究.md)',
        '- [弱市独立风险坐标：下行分散健康度未支持低值空仓](results/research_downside_diversification_results/下行分散健康度与广度独立性研究.md)',
        '- [全市场状态内部因子：弱市绝对机会与相对抗跌分开建模](results/research_allstate_internal_model_results/全状态内部结构与弱市机会研究.md)',
        '- [结构化模型：广池原A重建、内部参与面及同池信息增量](results/research_structured_market_model_results/A与内部参与面的结构化模型研究.md)',
        '- [模型能力升级：线性、非线性加性和市场状态交互](results/research_nonlinear_market_model_results/市场非线性模型首轮研究.md)',
        '- [新旧ETF换仓增量：广池价格差、成本门槛与历史向前判断](results/research_switch_increment_results/新旧ETF换仓增量与成本检验.md)',
        '- [保持率与旧仓：自然短周补齐、原代码收益及少换仓对照](results/research_incumbent_retention_results/保持率与旧ETF持仓质量检验.md)',
        '- [保持率独立周频执行：一万元账户、费用压力及时间分段失败结果](results/research_retention_cash_test_results/保持率冻结执行与成本验证.md)',
        '- [固定参考价因子独立性：控制价格、波动和分母后的关联](results/research_fixed_reference_controls_results/固定参考价因子的独立信息检验.md)',
        '- [固定参考价参与变化：新增跨越、失守与强势保持率](results/research_fixed_reference_participation_results/固定参考价参与变化研究.md)',
        '- [参与面窗口分解：当前扩散与旧窗变化的同池比较](results/research_breadth_window_decomposition_results/参与面变化的窗口分解研究.md)',
        '- [细分参与面的阶段：同成分重算启动、延续和转弱](results/research_theme_breadth_phases_results/细分参与面阶段检验.md)',
        '- [精确指数成分参与面：细分ETF内部选择的同池验证](results/research_exact_theme_breadth_results/细分指数自身参与面验证.md)',
        '- [弱市细分ETF选择：行业内追强检验与128指数历史成分扩充](results/research_weak_subtheme_selection_results/弱市行业内部细分ETF选择研究.md)',
        '- [弱市行业内部参与面：扩散、市场暴露与持续机会的广池检验](results/research_weak_industry_participation_results/弱市ETF与行业内部参与面研究.md)',
        '- [弱市局部主线：领先延续、反弹与短期回调的控制检验](results/research_weak_theme_continuation_results/弱市局部主线的延续与反弹研究.md)',
        '- [弱市上涨机会：广池主题赢家与事前特征分开检验](results/research_weak_market_winners_results/弱市上涨主题与事前特征研究.md)',
        '- [弱市提前退出：原月度选行业不变，净账户与反弹代价](results/research_weak_exit_timing_results/弱市提前退出与反弹代价验证.md)',
        '- [持续资格的条件信息：控制A强度/波动/行业后的弱市复核](results/research_A_persistence_controls_results/持续资格的条件信息检验.md)',
        '- [弱市局部机会：阶段分层、留现金与同仓位参与代价](results/research_weak_market_opportunities_results/弱市局部机会与参与代价审计.md)',
        '- [A资格变化：新进入与持续强势的入场事件审计](results/research_A_qualification_events_results/A资格变化与入场事件审计.md)',
        '- [A窗口与退出：周频同池A5/10/20及保留资格对照](results/research_A_signal_horizon_results/A窗口与周度行业选择验证.md)',
        '- [A与交易时机：按现有倾斜配权/最低佣金重检月周频率](results/research_A_execution_timing_results/A信号买卖时机_频率口径复核.md)',
        '- [组合共同风险：同五只、同五档比例的协方差配权验证](results/research_portfolio_common_risk_results/购买组合共同风险与配权验证.md)',
        '- [状态与组合优势：广度/趋势增量、时间检验与失败审计](results/research_state_relative_advantage_results/广度趋势与组合相对优势检验.md)',
        '- [被动小额调仓：固定500元候选更新至11月18日](results/research_passive_rebalance_update_results/被动小额调仓更新验证.md)',
        '- [广度择势：2026逐月回顾、六月独立账户与收益归因](results/review_strategy_2026_results/广度择势2026年表现回顾.md)',
        '- [尾盘增量：控制全天涨跌、同长时段对照与行业扩散](results/research_tail_increment_diffusion_results/尾盘增量与行业扩散检验.md)',
        '- [尾盘行情：1274只原始ETF、质量审计与15日共同效果](results/research_etf_tail_followup_results/尾盘行情_广池短样本验证.md)',
        '- [尾盘交易：制度变化、量价定义与受限分钟试点](results/research_etf_tail_trading_results/尾盘交易研究_定义与数据试点.md)',
        '- [N/D/H/Q含义与效果：同类资产、参与边界及风险扩张](results/research_coordinate_meaning_effect_results/坐标含义与多窗口效果验证.md)',
        '- [市场坐标增量：同类ETF偏离与D的冗余检验](results/research_coordinate_incremental_information_results/坐标的产品偏离与参与扩散检验.md)',
        '- [市场坐标系：净值推进、交易偏离与D/H共同检验](results/research_weekly_asset_trading_coordinates_results/市场坐标的资产与交易层拆分.md)',
        '- [ETF异常收益分解：净值、交易偏离与流动性](results/research_etf_nav_shocks_results/ETF异常的净值与交易偏离分解.md)',
        '- [ETF日线短期异常：扩池、波动刻度与热度意外](results/research_etf_short_shocks_results/ETF短期异常与热度意外检验.md)',
        '- [H的持续性来源：换手水平、周环比与打乱日序参照](results/research_heat_memory_mechanism_results/H的持续性来源检验.md)',
        '- [持续热度之后：价格推进与参与扩散的同周对照](results/research_coordinates_persistent_heat_results/持续热度与价格推进检验.md)',
        '- [三坐标的持续性：广泛样本中的状态记忆与收益信息](results/research_coordinates_persistence_broad_results/三坐标的持续性检验.md)',
        '- [三坐标有效性：市场参照与状态条件信息](results/research_coordinate_market_reference_results/三坐标的绝对与相对有效性.md)',
        '- [三坐标制度覆盖：10%与20%同行的同池检验](results/research_coordinates_limit_regime_coverage_results/三坐标的制度覆盖检验.md)',
        '- [三坐标扩池：全目录审查、产品分组与行业等权](results/research_coordinates_broad_universe_results/三坐标扩池检验.md)',
        '- [涨停与ETF：历史指数成分权重传导检验](results/research_ETF_constituent_limit_link_results/涨停与ETF成分权重传导.md)',
        '- [周度热度的股票身份：重复涨停还是换人](results/research_weekly_limit_identity_results/热度的重复与换人检验.md)',
        '- [周度三坐标：路径与记忆的时间推进检验](results/research_weekly_coordinate_memory_results/三坐标的周度记忆检验.md)',
        '- [周度三坐标：一致与背离检验](results/research_weekly_three_coordinates_results/周度三坐标的背离检验.md)',
        '- [涨停之外：普通同行周度扩散与换手](results/research_weekly_peer_diffusion_results/普通同行扩散检验.md)',
        '- [周内热度时序：周初/周末与股票同业后续](results/research_weekly_heat_timing_results/周内热度时序验证.md)',
        '- [周度ETF走势与每日行业涨停热度](results/research_weekly_ETF_limit_heat_results/周度ETF与行业涨停研究.md)',
        '- [有含义的市场坐标系：共同、领涨与业绩分化](results/research_economic_coordinates_results/有含义的市场坐标系.md)',
        '- [E与高A后的下行风险、回撤及涨幅回吐](results/research_E_downside_results/E与高A后的下行风险.md)',
        '- [E固定公司、同财报期的严格检验](results/research_E_fixed_cohort_results/E固定公司与财报期.md)',
        '- [E的水平与变化：行业控制检验](results/research_E_level_change_results/E的水平与变化.md)',
        '- [因子E：扩库后的独立信息检验](results/research_E_expanded_results/E扩库后的信息检验.md)',
        '- [独立业绩证据：补数试点与覆盖限制](results/research_A_earnings_evidence_results/独立业绩证据初检.md)',
        '- [高A的持续性与关系变化：冻结模型诊断](results/research_A_relationship_change_results/高A的持续性与关系变化.md)',
        '- [A的敏感度结构：长期、近期变化与波动关联](results/research_A_beta_structure_results/A的敏感度结构.md)',
        '- [500减300的经济含义与行业排名影响](results/research_spread_identity_results/第二代理的经济含义.md)',
        '- [A调整项机制：市场项与500减300项的消融](results/research_A_adjustment_mechanism_results/A调整项机制检验.md)',
        '- [A的经济身份：原始强势、风格代理与增量信息](results/research_A_economic_identity_results/A的经济身份初检.md)',
        '- [A的PCA分解：共同方向与其余信息](results/research_A_PCA_parts_results/A的PCA分解检验.md)',
        '- [行业ETF市场坐标系：解释能力、稳定性与A的位置](results/research_market_coordinates_results/行业ETF市场坐标系.md)',
        '- [原A排序加近期低分排除：随机对照](results/research_A_weak_filter_results/低分排除检验.md)',
        '- [近期独立分量：市场状态与前五组合收益](results/research_A_component_states_results/近期分量的状态与组合检验.md)',
        '- [A时间分量：边界扰动与正交顺序稳健性](results/research_A_component_robustness_results/时间分量稳健性.md)',
        '- [A的时间分量与信号日正交化](results/research_A_time_components_results/A的时间分量研究.md)',
        '- [A、行业扩散与异常换手匹配检验](results/research_A_diffusion_turnover_results/扩散与异常换手检验.md)',
        '- [A与行业内部参与度、大市值拉动](results/research_A_industry_participation_results/A与行业内部参与度.md)',
        '- [A本身的质量：价格方向、积累路径与信噪比](results/research_A_signal_quality_results/A本身的质量检验.md)',
        '- [A近期有效性E与排名稳定性P检验](results/research_A_meta_factors_results/A的有效性与稳定性.md)',
        '- [A失效时的市场结构与低波机会](results/research_A_failure_states_results/A失效机制初检.md)',
        '- [A加入ETF周、月、季度排序的配对检验](results/research_etf_A_time_scales_results/A与多尺度检验.md)',
        '- [ETF周、月、季度多尺度行情检验](results/research_etf_time_scales_results/多尺度行情检验.md)',
        '- [2010起成分股财务与公司预告扩库](results/research_constituent_fundamentals_download_results/扩库完成报告.md)',
        '- [2026-11-15数据扩充与质量核验](results/research_data_expansion_20261115_results/数据补充报告.md)',
        '- [广度择势：研究证据与过拟合风险审计](results/research_strategy_evidence_audit_results/策略证据审计.md)',
        '- [低广度半仓一只：银行依赖、留一年与随机对照](results/research_low_single_identification_results/验证结论.md)',
        '- [低广度仓位：滚动起点、成本与集中度复核](results/research_low_allocation_robustness_results/验证结论.md)',
        '- [低广度固定仓位账户回测](results/research_low_breadth_allocation_results/仓位回测.md)',
        '- [持仓恶化退出初检](results/research_holding_exit_gate_results/退出机制初检.md)',
        '- [整笔换仓机会成本复核](results/research_rotation_opportunity_results/换仓机会成本复核.md)',
        '- [网格研究：往返路径持续性](results/research_grid_path_results/路径持续性检验.md)',
        '- [事前预测历史版本审查](results/research_forecast_vintage_results/历史版本审查.md)',
        '- [业绩消息与价格反应：随后是否延续](results/research_guidance_reaction_results/验证结论.md)',
        '- [领导者更替与行业内部参与：机制验证](results/research_leadership_participation_results/验证结论.md)',
        '- [二级、三级行业与补涨：共同事件检验](results/research_limitup_industry_depth_results/验证结论.md)',
        '- [研究阶段评估与识别复核](results/research_turnover_identification_audit_results/研究评估与下一步协议.md)',
        '- [预期外换手变化：滚动预测与收益机制](results/research_turnover_surprise_results/验证结论.md)',
        '- [等待缩量与价格确认后，收益能否延续](results/research_limitup_confirmation_results/验证结论.md)',
        '- [异常换手与收盘位置的后续信息](results/research_limitup_acceptance_results/验证结论.md)',
        '- [行业热度的启动、扩散与回落](results/research_limitup_phases_results/验证结论.md)',
        '- [涨停之后的机会：开盘时点、收益贡献及参与面](results/research_limitup_leaders_results/验证结论.md)',
        '- [行业涨停之后，未涨停同业是否补涨？](results/research_limitup_spillover_results/研究结论与边界.md)',
        '- [行业扩散的价格时序与参与面](results/research_limitup_spillover_results/行业涨停扩散_时序与参与面.md)',
        '- [涨停资金结构：2020—2026扩大历史检验](results/research_limitup_flow_history_results/扩大历史资金结构与行业动向.md)',
        '- [扩大历史数据覆盖与口径](results/research_limitup_flow_history_results/扩大数据覆盖与口径.md)',
        '- [涨停注意力：45日初检](results/research_limitup_flow_results/涨停与资金偏好_研究框架及初检.md)',
        '- [盈利预期修正初步验证](results/research_etf_expectations_results/盈利预期修正_初步验证.md)',
        '- [低波整笔换仓的成本与价值](results/research_etf_lowvol_rotation_results/低波整笔换仓的成本与价值.md)',
        '- [6月以来策略表现诊断](results/research_etf_june_diagnosis_results/6月以来策略表现诊断.md)',
        '- [后续研究议程](../个人量化库/广度择势后续研究议程.md)','',
        '## 全部结果目录','','| 研究目录 | 说明或入口 |','|---|---|']
    for name,rel in sorted(reg['results'].items()):
        directory=ROOT/rel
        reports=sorted(directory.glob('*.md')) or sorted(directory.glob('*.html'))
        path=reports[0] if reports else directory
        target=path.relative_to(ROOT/'research').as_posix()
        label=reports[0].name if reports else '文件目录'
        lines.append(f'| {name} | [{label}]({target}) |')
    (ROOT/'research/README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'docs/ETF每日复核使用说明.md'
    text=path.read_text(encoding='utf-8')
    text=text.replace('    python etf_daily_review.py','    python "D:\\Projects\\Quant-Research\\etf_daily_review.py"')
    text=text.replace('脚本沿用已修正跨境筛选的策略与现有720只ETF目录；目录包含退市记录，当前日线不会要求退市品种有报价。新上市产品不会自动进池，目录变更应先复测。',
        '脚本沿用已修正跨境筛选的策略，读取本地ETF目录及已登记扩容信息；目录包含退市记录，当前日线不会要求退市品种有报价。行情仓库与实际策略可投资池分别维护，新目录变更应先复测。')
    text=text.replace('18点前只请求此前已结束的交易日；18点后才尝试当天，且接口未齐时停止。',
        '15点前只请求此前已结束的交易日；15点后尝试当天已收盘行情。行情与复权数据不完整时停止，份额数据延迟则按严格滞后和有效期约束处理并提示。')
    text=text.replace('原规则是 B>=70% 时选五只调整后持续强势行业，不足低波补齐；其他月份选五只低波行业，每只20%。',
        '当前规则是 B>=70% 时选五只调整后持续强势行业，不足低波补齐，按排名依次分配30%、25%、20%、15%、10%；其他月份选五只低波行业，每只20%。')
    text=text.replace('五只目标ETF及各20%的目标权重','五只目标ETF及当前分支对应的目标权重')
    path.write_text(text,encoding='utf-8')
    # Repair actual source links in the factor/strategy library after moving scripts.
    guides=[ROOT/'README.md',ROOT/'research/README.md']+list((ROOT/'docs').glob('*.md'))+list((ROOT/'个人量化库').rglob('*.md'))
    fixed=0
    for guide in guides:
        original=guide.read_text(encoding='utf-8-sig')
        def relocate(match):
            nonlocal fixed
            target=match[1]
            if target.startswith(('http:','https:','#','data:')):return match[0]
            old=(guide.parent/target).resolve()
            if old.parent==ROOT and old.name in reg['sources']:
                actual=ROOT/reg['sources'][old.name]
                replacement=os.path.relpath(actual,guide.parent).replace('\\','/')
                if replacement!=target:fixed+=1;return ']('+replacement+')'
            return match[0]
        rewritten=re.sub(r'\]\(([^)\n]+)\)',relocate,original)
        if rewritten!=original:guide.write_text(rewritten,encoding='utf-8')
    print('Source links repaired',fixed)
    print('Updated guides; indexed',len(reg['results']),'result directories')


if __name__=='__main__':main()
