"""Predeclared descriptive tests of weak-market theme continuation, not a cash backtest."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'research/results/research_weak_market_winners_results'
OUT = ROOT/'research/results/research_weak_theme_continuation_results'
STATES = ['持续上涨', '下跌后反弹', '上涨后回落', '持续下跌']


def block_interval(frame, column, seed=1120):
    """Resample whole calendar half-years; dates and overlapping labels stay together."""
    x = frame[['signal', column]].dropna().copy()
    x['block'] = x.signal.dt.year*2 + x.signal.dt.month.gt(6).astype(int)
    blocks = [g[column].to_numpy() for _, g in x.groupby('block')]
    if len(blocks) < 4:
        return [np.nan, np.nan]
    sums = np.array([b.sum() for b in blocks]); sizes = np.array([len(b) for b in blocks])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(blocks), size=(2000, len(blocks)))
    means = sums[idx].sum(axis=1)/sizes[idx].sum(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def summarize(records, groupcols, columns):
    rows = []
    for key, g in records.groupby(groupcols):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groupcols, key)); row['dates'] = len(g)
        for c in columns:
            row[c] = g[c].mean()
        if 'excess' in columns:
            row['excess_low'], row['excess_high'] = block_interval(g, 'excess')
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    protocol = dict(weak='CSI300 past20 < 0, known at weekly signal',
        states='past20/past60 signs: ++ continuation; +- rebound; -+ pullback; -- decline',
        leader='top ceiling(20% * eligible index groups) by prior20 return, ties liquidity then code',
        prediction='next1/4 natural week adjusted open-to-close, current representative held unchanged',
        benchmarks='same-date identical finite-feature/label pool mean and positive fraction; leader hit vs exact future top-quintile base rate',
        parameters='20/60 copied from preceding study; signs fixed at zero, quintile descriptive not optimized; no parameter search',
        uncertainty='2000 calendar half-year block resamples, exploratory intervals, no multiplicity correction',
        no_new_OOS=True, no_live_change=True, not_cash_backtest=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    p = pd.read_parquet(SOURCE/'broad_signal_panel.parquet')
    dates = pd.read_csv(SOURCE/'weak_week_opportunity.csv', parse_dates=['signal']).signal
    p = p[p.signal.isin(dates)].copy()
    assert not p.duplicated(['signal', 'key']).any()
    assert p.entry.dropna().gt(p.loc[p.entry.notna(), 'signal']).all()
    features = ['past5', 'past20', 'past60', 'vol20', 'activity']
    p['state'] = np.select([p.past20.gt(0)&p.past60.gt(0),
        p.past20.gt(0)&p.past60.le(0), p.past20.le(0)&p.past60.gt(0)], STATES[:3], default=STATES[3])
    state_rows = []; leader_rows = []; conditional = []; cov = []; controls = []
    for signal, raw in p.groupby('signal'):
        g = raw[np.isfinite(raw[features]).all(axis=1)].copy()
        cov.append(dict(signal=signal, asof_groups=len(raw), finite_feature_groups=len(g),
            missing_feature_groups=len(raw)-len(g), missing1=int(g.return_1.isna().sum()), missing4=int(g.return_4.isna().sum())))
        if len(g) < 10:
            continue
        # Establish membership before checking any forward label, including leader selection.
        g = g.sort_values(['past20', 'liquidity', 'code'], ascending=[False, False, True])
        g['leader'] = False; g.loc[g.index[:int(np.ceil(len(g)*.2))], 'leader'] = True
        positive = g[g.past20.gt(0)]
        # P20 includes P5: the pullback group mechanically had a stronger earlier15.
        # Separate that arithmetic selection from the recent5 sign, without a trading rule.
        for h in [1, 4]:
            z = positive[np.isfinite(positive[f'return_{h}'])].copy()
            z['pullback'] = z.past5.le(0).astype(float)
            if len(z) < 15 or z.pullback.sum() < 3 or (1-z.pullback).sum() < 3:
                continue
            z['earlier15'] = (1+z.past20)/(1+z.past5)-1
            ranks = z[['earlier15', 'past60', 'vol20', 'activity']].rank(pct=True)
            X = np.column_stack([np.ones(len(z)), z.pullback, ranks])
            if np.linalg.matrix_rank(X) != X.shape[1]:
                continue
            beta = np.linalg.lstsq(X, z[f'return_{h}'], rcond=None)[0]
            nuisance = X[:, [0, 2, 3, 4, 5]]
            residual_indicator = X[:, 1]-nuisance@np.linalg.lstsq(nuisance, X[:, 1], rcond=None)[0]
            assert np.isclose(beta[1], residual_indicator@z[f'return_{h}'].to_numpy()/(residual_indicator@residual_indicator), atol=1e-10)
            controls.append(dict(signal=signal, horizon=h, groups=len(z), pullback_groups=int(z.pullback.sum()),
                raw_difference=float(z.loc[z.pullback.eq(1), f'return_{h}'].mean()-z.loc[z.pullback.eq(0), f'return_{h}'].mean()),
                controlled_difference=float(beta[1])))
        activity_median = positive.activity.median()
        masks = {'上涨且近周上涨': g.past20.gt(0)&g.past5.gt(0),
            '上涨但近周回落': g.past20.gt(0)&g.past5.le(0),
            '上涨且活跃偏高': g.past20.gt(0)&g.activity.gt(activity_median),
            '上涨且活跃偏低': g.past20.gt(0)&g.activity.le(activity_median)}
        for h in [1, 4]:
            col = f'return_{h}'; known = g[np.isfinite(g[col])].copy()
            if len(known) < 10:
                continue
            base = known[col].mean(); upbase = known[col].gt(0).mean()
            for state in STATES:
                z = known[known.state.eq(state)]
                if len(z):
                    state_rows.append(dict(signal=signal, horizon=h, state=state, n=len(z),
                        gross=z[col].mean(), excess=z[col].mean()-base, positive=z[col].gt(0).mean(),
                        positive_uplift=z[col].gt(0).mean()-upbase))
            # Label completeness is reported. No replacement into available-label leaders.
            selected = g[g.leader]
            valid = selected[col].notna().all()
            future_top = set(known.sort_values([col, 'code'], ascending=[False, True]).head(int(np.ceil(len(known)*.2))).key)
            hit = selected.key.isin(future_top).mean() if valid else np.nan
            leader_rows.append(dict(signal=signal, horizon=h, selected=len(selected), valid=bool(valid),
                gross=selected[col].mean() if valid else np.nan,
                excess=selected[col].mean()-base if valid else np.nan,
                positive=selected[col].gt(0).mean() if valid else np.nan,
                future_top_hit=hit, random_base=len(future_top)/len(known),
                hit_uplift=hit-len(future_top)/len(known) if valid else np.nan,
                keys='；'.join(selected.key.astype(str))))
            for name, mask in masks.items():
                z = known[mask.reindex(known.index)]
                if len(z):
                    conditional.append(dict(signal=signal, horizon=h, condition=name, n=len(z),
                        gross=z[col].mean(), excess=z[col].mean()-base, positive=z[col].gt(0).mean()))
    states = pd.DataFrame(state_rows); leaders = pd.DataFrame(leader_rows); conditions = pd.DataFrame(conditional)
    coverage = pd.DataFrame(cov)
    control_dates = pd.DataFrame(controls)
    control_summary = summarize(control_dates, ['horizon'], ['groups', 'raw_difference', 'controlled_difference'])
    for h, z in control_dates.groupby('horizon'):
        lo, hi = block_interval(z, 'controlled_difference')
        control_summary.loc[control_summary.horizon.eq(h), ['low', 'high', 'median_difference']] = [lo, hi, z.controlled_difference.median()]
    control_dates.to_csv(OUT/'pullback_controlled_dates.csv', index=False)
    control_summary.to_csv(OUT/'pullback_controlled_summary.csv', index=False)
    control_dates.assign(year=control_dates.signal.dt.year).groupby(['year', 'horizon']).agg(dates=('signal', 'size'), coefficient=('controlled_difference', 'mean')).to_csv(OUT/'pullback_controlled_yearly.csv')
    for name, df in [('state_dates', states), ('leader_dates', leaders), ('condition_dates', conditions), ('coverage_dates', coverage)]:
        df.to_csv(OUT/f'{name}.csv', index=False, encoding='utf-8-sig')
    ss = summarize(states, ['state', 'horizon'], ['n', 'gross', 'excess', 'positive', 'positive_uplift'])
    ls = summarize(leaders[leaders.valid], ['horizon'], ['gross', 'excess', 'positive', 'future_top_hit', 'random_base', 'hit_uplift'])
    for h, z in leaders[leaders.valid].groupby('horizon'):
        lo, hi = block_interval(z, 'hit_uplift')
        ls.loc[ls.horizon.eq(h), ['hit_uplift_low', 'hit_uplift_high', 'missing_label_dates']] = [lo, hi, int((leaders.horizon.eq(h)&~leaders.valid).sum())]
    cs = summarize(conditions, ['condition', 'horizon'], ['n', 'gross', 'excess', 'positive'])
    # Paired dates prevent group/date composition from masquerading as a state contrast.
    paired = states.pivot(index=['signal', 'horizon'], columns='state', values='gross').reset_index()
    paired['difference'] = paired['持续上涨']-paired['下跌后反弹']
    ps = summarize(paired.dropna(subset=['difference']), ['horizon'], ['difference'])
    for h, z in paired.groupby('horizon'):
        lo, hi = block_interval(z, 'difference')
        ps.loc[ps.horizon.eq(h), ['paired_dates', 'difference_low', 'difference_high']] = [z.difference.count(), lo, hi]
    paired.to_csv(OUT/'continuation_vs_rebound_paired_dates.csv', index=False)
    cp = conditions.pivot(index=['signal', 'horizon'], columns='condition', values='gross').reset_index()
    cp['近周回落减近周上涨'] = cp['上涨但近周回落']-cp['上涨且近周上涨']
    cp['活跃偏高减偏低'] = cp['上涨且活跃偏高']-cp['上涨且活跃偏低']
    cp_rows = []
    for h, z in cp.groupby('horizon'):
        for c in ['近周回落减近周上涨', '活跃偏高减偏低']:
            zz = z.dropna(subset=[c]); lo, hi = block_interval(zz, c)
            cp_rows.append(dict(horizon=h, comparison=c, dates=len(zz), difference=zz[c].mean(), low=lo, high=hi))
    cps = pd.DataFrame(cp_rows)
    cps.to_csv(OUT/'condition_paired_summary.csv', index=False, encoding='utf-8-sig')
    cp.to_csv(OUT/'condition_paired_dates.csv', index=False, encoding='utf-8-sig')
    cpy = cp.assign(year=cp.signal.dt.year).groupby(['year', 'horizon']).agg(
        pullback_dates=('近周回落减近周上涨', 'count'), pullback_difference=('近周回落减近周上涨', 'mean'),
        activity_dates=('活跃偏高减偏低', 'count'), activity_difference=('活跃偏高减偏低', 'mean')).reset_index()
    cpy.to_csv(OUT/'condition_paired_yearly.csv', index=False)
    cp['era'] = np.where(cp.signal.dt.year.le(2019), '2010-2019', '2020-2026')
    ce = summarize(cp, ['era', 'horizon'], ['近周回落减近周上涨', '活跃偏高减偏低'])
    ce.to_csv(OUT/'condition_paired_eras.csv', index=False, encoding='utf-8-sig')
    yearly = states.assign(year=states.signal.dt.year).groupby(['year', 'state', 'horizon']).agg(dates=('signal', 'size'), mean_groups=('n', 'mean'), gross=('gross', 'mean'), excess=('excess', 'mean'), positive=('positive', 'mean')).reset_index()
    ly = leaders.assign(year=leaders.signal.dt.year).groupby(['year', 'horizon']).agg(dates=('signal', 'size'), valid_dates=('valid', 'sum'), gross=('gross', 'mean'), excess=('excess', 'mean'), hit=('future_top_hit', 'mean'), hit_uplift=('hit_uplift', 'mean')).reset_index()
    coverage.assign(year=coverage.signal.dt.year).groupby('year').agg(dates=('signal', 'size'), min_pool=('asof_groups', 'min'), median_pool=('asof_groups', 'median'), max_pool=('asof_groups', 'max'), median_feature_pool=('finite_feature_groups', 'median'), missing_features=('missing_feature_groups', 'sum'), missing1=('missing1', 'sum'), missing4=('missing4', 'sum')).to_csv(OUT/'coverage_yearly.csv')
    # Fixed chronological split, not optimized for a favorable break point.
    states['era'] = np.where(states.signal.dt.year.le(2019), '2010-2019', '2020-2026')
    eras = summarize(states, ['era', 'state', 'horizon'], ['gross', 'excess', 'positive'])
    for name, df in [('state_summary', ss), ('leader_summary', ls), ('condition_summary', cs), ('paired_summary', ps), ('state_yearly', yearly), ('leader_yearly', ly), ('state_eras', eras)]:
        df.to_csv(OUT/f'{name}.csv', index=False, encoding='utf-8-sig')
    meta = dict(source_ETF=1283, actual_ETF=int(p.code.nunique()), index_text_groups=int(p.key.nunique()),
        weak_dates=len(coverage), analyzed_dates=int(states.signal.nunique()),
        first_signal=str(p.signal.min().date()), last_signal=str(p.signal.max().date()),
        label_end=str(p.exit_4.max().date()), pool_min=int(coverage.asof_groups.min()), pool_max=int(coverage.asof_groups.max()),
        finite_feature_pool_min=int(coverage.finite_feature_groups.min()),
        excluded_feature_rows=int(coverage.missing_feature_groups.sum()), no_new_OOS=True,
        feature_eligible_ETF=int(p[np.isfinite(p[features]).all(axis=1)].code.nunique()),
        feature_eligible_groups=int(p[np.isfinite(p[features]).all(axis=1)].key.nunique()),
        source_coverage=json.loads((SOURCE/'coverage.json').read_text()))
    (OUT/'coverage.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT/'checks.json').write_text(json.dumps(dict(unique_signal_theme=True, entry_after_signal=True,
        controls_FWL_parity=True, leader_selection_before_labels=True, missing_selected_label_not_replaced=True,
        paired_condition_comparisons=True, earlier15_excludes_recent5=True), indent=2))
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']; plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for h, shift in [(1, -.17), (4, .17)]:
        z = ss[ss.horizon.eq(h)].set_index('state').reindex(STATES)
        axes[0].bar(np.arange(4)+shift, z.excess*100, width=.32, label=f'随后{h}周')
    axes[0].set_xticks(range(4), STATES); axes[0].set_ylabel('相对同周全部候选组的毛收益差（百分点）'); axes[0].set_title('上涨延续与反弹能否提前区分'); axes[0].legend()
    for h in [1, 4]:
        z = ly[ly.horizon.eq(h)]
        axes[1].plot(z.year, z.hit_uplift*100, marker='o', label=f'随后{h}周')
    axes[1].set_ylabel('进入未来前20%的概率增量（百分点）'); axes[1].set_title('过去20日领涨组：超出随机命中的程度'); axes[1].legend()
    for ax in axes: ax.axhline(0, color='gray', lw=.8)
    fig.suptitle('弱市局部主线｜2010—2026历史诊断，非净账户回测')
    fig.savefig(OUT/'weak_continuation.png', dpi=160); plt.close(fig)
    report = ['# 弱市局部主线的延续与反弹研究', '',
        '重点是弱市上涨机会能否事先识别，而非增加退出规则。用同周全部可观察指数主题组作基准，区分持续上涨、下跌后反弹、上涨后回落及持续下跌。所有状态只取信号前信息；下一周或四周是否上涨仅是结果标签。', '',
        '## 本轮结论', '',
        '弱市局部领先确有排名上的延续：事前20日排名前20%的主题，随后1周进入前20%的概率约27.5%，高于同周约20.7%的随机基准；4周约26.9%。但相对同周全池的平均毛收益仅多0.082/0.110个百分点，半年分块区间都跨零，不能据此宣称可交易优势。', '',
        '入场路径最初有一条线索：在过去20日仍上涨的主题内部，最近5日回落组，下一周比最近5日也上涨组同周平均多0.524个百分点，探索性95%区间约0.195至0.853个百分点。但P20包含P5，回落仍能保持P20正往往意味着更早涨得强；控制此前15日涨幅及长窗涨幅、波动和活跃后，130个可估计周的回落系数仅约0.114个百分点，区间约-0.071至0.296个百分点，不能确认独立优势。同130周未控制差另列，避免把日期筛选变化误当控制效果。成交额活跃偏高与偏低也没有稳定差异。', '',
        '仅用20/60日正负，把主题叫作持续上涨或反弹，尚不能稳定预测未来；较新样本中持续上涨4周有正差，但旧样本方向相反。应保留局部领先与短期回调两条独立线索，不将状态名称当作未来保证。', '',
        '## 定义与比较方法', '',
        '弱市：信号收盘时沪深300过去20个交易日累计收益小于零。P20、P60分别是ETF复权收盘价过去20、60个交易日累计收益；二者皆正为持续上涨，P20正而P60非正为下跌后反弹，P20非正而P60正为上涨后回落，二者非正为持续下跌。它们是观察状态，并不保证真实经济趋势。', '',
        '事前领涨组取P20排序前20%，向上取整；同值按事前流动性和代码固定排序。未来前20%按随后收益排序，仅作结果；命中率减去该周实际未来前组占比才是超出随机的部分。主题身份按指数文本key而非ETF代码统计；同指数换代表不当行业轮动。', '',
        '收益从下周首个交易日开盘到第1/4个自然周末收盘，持有信号时那只代表ETF，不跳到未来代表。特征要求共同完整；未来标签缺失不补选，逐周缺失与池规模另存。状态收益为有标签组的平均，未将缺失当零。', '',
        '## 状态分组结果', '', ss.to_markdown(index=False), '',
        'gross为组内平均毛标签收益；excess为同周减全部共同候选组平均；positive为上涨比例，positive_uplift为相对共同池的上涨概率差。每周等权而非让新品多的年份按产品条数放大。', '',
        '## 持续上涨与反弹的同周直接比较', '', ps.to_markdown(index=False), '',
        'difference为持续上涨减下跌后反弹；只在两组同时存在的日期比较。分组总体均值差不能替代这一配对差。', '',
        '## 领涨组是否继续领涨', '', ls.to_markdown(index=False), '',
        '进入下一期前20%与盈利是两个问题：可能少亏而仍领涨，也可能普遍反弹但原领涨组落后。详见逐年结果。', '',
        '领涨组309个日期未来标签完整，另45个日期因至少一只被选代表缺标签而不计算整组；没有补入其他ETF。因此命中统计是完整标签子样本，仍可能受缺失机制影响，不是全部354周的无条件估计。各年缺失比例详见leader_yearly.csv。', '',
        '## 上涨主题的近周变化和成交活跃', '', cs.to_markdown(index=False), '', cps.to_markdown(index=False), '',
        '条件限P20正的主题；近周上涨/回落按P5正负，活跃偏高/低按当周上涨主题的活跃指标中位数分组。活跃指标为最近5日成交额均值与此前20日均值之比的对数，不代表资金净流入。未优化这些切分，也未将探索性结果升级为策略。', '',
        '### 排除重叠窗口造成的混淆', '',
        'P20本身含最近5日，因此P5为负而P20仍正的主题，往往前15日涨得更多。设H15=(1+P20)/(1+P5)-1，代表最近5日之前的15日涨幅。逐周在P20正的共同池回归下一期收益对回落指示、H15排名、P60排名、波动排名、活跃排名，并带截距；每周至少15组且回落/上涨各至少3组，要求设计矩阵满秩。这些为估计可识别性要求，不是交易门槛。', '',
        control_summary.to_markdown(index=False), '',
        'controlled_difference是每周回落指示系数的等权均值，区间仍按半年整块重抽；不与未控制193周的差直接解释为纯控制贡献，因为可估计日期不同。控制是全历史解释诊断，不是前瞻训练模型，也不是因果结论。', '',
        '## 时间稳定性', '', eras.to_markdown(index=False), '', ce.to_markdown(index=False), '',
        '固定分为2010—2019与2020—2026；逐年结果另存，包括2021—2023与2026。95%区间按半年整块重抽2000次，保留周标签重叠，仍是探索性区间且未做多重比较校正；不据单个区间宣称因果。', '',
        '## 样本覆盖与限制', '', '```json', json.dumps(meta, ensure_ascii=False, indent=2), '```', '',
        '沿用广池境内股票ETF历史目录与事前流动性代表，非仅原五只持仓。1283为源目录，不是每期可交易数量；上游少于10组的12个弱市周排除。逐周池规模、缺特征及缺标签在coverage_dates.csv。未请求新数据：本轮所需代表行情文件上游审计无缺失，复用已有冻结历史，末端四周标签完整性限制信号截止，不声称研究到今天。', '',
        '指数文本组不等于独立行业，不同组可高度重叠；静态目录命名及指数更名、经济暴露重合仍是限制。未使用成分权重或宣称资金行为与因果机制。源全产品池1283只不等于1283个独立样本。', '',
        '这是机制与排序诊断，不是万元资金净账户：未扣佣金、整手或滑点，不报告不可对应的夏普/Alpha/Beta/回撤等账户指标。若形成交易候选须按统一费用及全指标另跑。冻结实盘策略及每日看板均未修改；旧历史扩展不属于真正新增样本外。', '',
        '![弱市主线延续](weak_continuation.png)', '',
        '[逐年状态](state_yearly.csv) · [逐年领涨命中](leader_yearly.csv) · [逐周覆盖](coverage_dates.csv) · [协议](protocol.json)']
    (OUT/'弱市局部主线的延续与反弹研究.md').write_text('\n'.join(report), encoding='utf-8')
    print('CONTROLLED\n', control_summary.to_string(index=False)); print('CONDITION ERAS\n', ce.to_string(index=False)); print('COVERAGE', meta)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
