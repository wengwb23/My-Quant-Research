"""Second research round: normalized vol-of-vol and price/turnover context.

Run: python research_context.py. All inputs are local; original results untouched.
"""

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
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = PROJECT_ROOT
OUT = ROOT / 'research/results/research_context_results'
BASE = ['vol5', 'turnover_rate', 'abnormal_turnover', 'earnings_yield', 'ret5']
NEW = ['cv_vov5', 'raw_vov5', 'vol_expansion']


def hac(s, lag=8):
    a = pd.Series(s).dropna().to_numpy()
    if len(a) < 3:
        return np.nan
    z = a - a.mean()
    var = z @ z / len(z)
    for k in range(1, min(lag + 1, len(z))):
        var += 2 * (1 - k / (lag + 1)) * (z[k:] @ z[:-k]) / len(z)
    return a.mean() / np.sqrt(var / len(z)) if var > 0 else np.nan


def features(px, turnover):
    r = np.log(px / px.shift(1))
    vol = r.rolling(5, min_periods=5).std()
    mean = vol.rolling(5, min_periods=5).mean().where(lambda x: x > 1e-8)
    raw = vol.rolling(5, min_periods=5).std()
    return {
        'vol5': vol, 'raw_vov5': raw, 'cv_vov5': raw / mean,
        'vol_expansion': vol / vol.shift(1).rolling(5, min_periods=5).mean().where(lambda x: x > 1e-8),
        'ret5': px / px.shift(5) - 1,
        'abnormal_turnover': turnover / turnover.shift(1).rolling(20, min_periods=20).mean().where(lambda x: x > 1e-8),
        # Compression threshold is a past-only, per-stock rolling quantile.
        'prior_compressed': vol.shift(1).rolling(20, min_periods=20).mean() / vol.shift(21).rolling(120, min_periods=100).median().where(lambda x: x > 1e-8),
    }


def build():
    p = pd.read_parquet(ROOT / 'data/prices.parquet')
    b = pd.read_parquet(ROOT / 'data/daily_basic.parquet')
    assert not p.duplicated(['date', 'code']).any()
    assert not b.duplicated(['date', 'code']).any()
    px = p.pivot(index='date', columns='code', values='adj_close').sort_index()
    turnover = b.pivot(index='date', columns='code', values='turnover_rate').reindex(index=px.index, columns=px.columns)
    f = features(px, turnover)
    r = np.log(px / px.shift(1))
    for h in [1, 5, 20]:
        f[f'fwd_ret{h}'] = px.shift(-(h + 1)) / px.shift(-1) - 1
        f[f'fwd_risk{h}'] = sum(r.shift(-k).pow(2) for k in range(2, h + 2)).pow(.5)
    membership = pd.read_parquet(ROOT / 'data/membership.parquet')
    snaps = pd.DatetimeIndex(sorted(membership.trade_date.unique()))
    rows = []
    # Same starting anchor and 5-day cadence as round one. Incomplete labels stay NaN.
    for i in range(15, len(px.index) - 2, 5):
        date = px.index[i]
        k = snaps.searchsorted(date, side='left') - 1
        if k < 0:
            continue
        codes = membership.loc[membership.trade_date.eq(snaps[k]), 'code']
        g = pd.DataFrame({'date': date, 'code': codes.to_numpy()})
        for name, v in f.items():
            g[name] = v.loc[date].reindex(codes).to_numpy()
        g['label_end5'] = px.index[i + 6] if i + 6 < len(px.index) else pd.NaT
        rows.append(g)
    panel = pd.concat(rows, ignore_index=True).merge(b[['date', 'code', 'turnover_rate', 'pe_ttm']], on=['date', 'code'], how='left', validate='one_to_one')
    panel['earnings_yield'] = 1 / panel.pe_ttm.where(panel.pe_ttm.gt(0))
    panel = panel.replace([np.inf, -np.inf], np.nan)
    # Causality test: truncating future data must preserve all signal values.
    i = len(px.index) // 2
    prefix = features(px.iloc[:i + 1], turnover.iloc[:i + 1])
    for name in prefix:
        np.testing.assert_allclose(f[name].iloc[i], prefix[name].iloc[-1], equal_nan=True)
    row = panel.dropna(subset=['fwd_ret5', 'fwd_risk5']).iloc[100]
    j = px.index.get_loc(row.date)
    s = px[row.code]
    assert np.isclose(row.fwd_ret5, s.iloc[j + 6] / s.iloc[j + 1] - 1)
    assert np.isclose(row.fwd_risk5, np.sqrt(r[row.code].iloc[j + 2:j + 7].pow(2).sum()))
    return panel


def diagnostics(panel):
    rows, corr, matched = [], [], []
    for date, g in panel.groupby('date'):
        c = g[['raw_vov5', 'cv_vov5', 'vol5']].corr(method='spearman')
        corr.append([date, c.loc['raw_vov5', 'vol5'], c.loc['cv_vov5', 'vol5']])
        for h in [1, 5, 20]:
            common = g.dropna(subset=BASE + NEW + [f'fwd_ret{h}', f'fwd_risk{h}'])
            if len(common) < 100:
                continue
            ranks = common[BASE + NEW].rank(pct=True) - .5
            bins = pd.qcut(common.vol5.rank(method='first'), 10, labels=False)
            bucket_spreads = []
            for _, bucket in common.groupby(bins):
                q = pd.qcut(bucket.cv_vov5.rank(method='first'), 3, labels=False)
                hi, lo = bucket[q.eq(2)], bucket[q.eq(0)]
                bucket_spreads.append([hi[f'fwd_ret{h}'].mean() - lo[f'fwd_ret{h}'].mean(),
                                       hi[f'fwd_risk{h}'].mean() - lo[f'fwd_risk{h}'].mean()])
            a = np.mean(bucket_spreads, axis=0)
            matched.append([date, h, a[0], a[1]])
            x = np.column_stack([np.ones(len(ranks)), ranks[BASE]])
            for name in ['raw_vov5', 'cv_vov5']:
                residual = ranks[name].to_numpy() - x @ np.linalg.lstsq(x, ranks[name], rcond=None)[0]
                for target in [f'fwd_ret{h}', f'fwd_risk{h}']:
                    y = common[target].rank(pct=True).to_numpy()
                    yres = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
                    rows.append([date, h, name, target, len(common), spearmanr(common[name], common[target]).statistic,
                                 np.corrcoef(residual, yres)[0, 1]])
    diag = pd.DataFrame(rows, columns=['date', 'horizon', 'factor', 'target', 'n', 'ic', 'partial_rank_corr'])
    diag.to_csv(OUT / 'incremental_ic_periods.csv', index=False)
    groups = ['horizon', 'factor', 'target']
    summary = diag.groupby(groups)[['ic', 'partial_rank_corr']].mean()
    summary['partial_hac_t'] = diag.groupby(groups).partial_rank_corr.apply(hac)
    summary['periods'] = diag.groupby(groups).size()
    summary.to_csv(OUT / 'incremental_ic_summary.csv')
    diag.assign(year=diag.date.dt.year).groupby(['year'] + groups)[['ic', 'partial_rank_corr']].mean().to_csv(OUT / 'incremental_ic_yearly.csv')
    pd.DataFrame(corr, columns=['date', 'raw_vov_vol_corr', 'cv_vov_vol_corr']).to_csv(OUT / 'vol_redundancy.csv', index=False)
    match = pd.DataFrame(matched, columns=['date', 'horizon', 'return_spread', 'risk_spread'])
    match.to_csv(OUT / 'vol_matched_periods.csv', index=False)
    tab = match.groupby('horizon')[['return_spread', 'risk_spread']].mean()
    tab['return_hac_t'] = match.groupby('horizon').return_spread.apply(hac)
    tab['risk_hac_t'] = match.groupby('horizon').risk_spread.apply(hac)
    tab.to_csv(OUT / 'vol_matched_summary.csv')
    return summary


def event_study(panel):
    d = panel.copy()
    # Fixed thresholds declared before examining event returns; no threshold search.
    valid = d[['ret5', 'vol_expansion', 'abnormal_turnover']].notna().all(axis=1)
    direction = np.where(d.ret5 > 0, 'up', np.where(d.ret5 < 0, 'down', 'flat'))
    vol_state = np.where(d.vol_expansion >= 1.25, 'expand', np.where(d.vol_expansion <= .8, 'contract', 'normal'))
    turn_state = np.where(d.abnormal_turnover >= 1.5, 'high_turn', 'ordinary_turn')
    d['event'] = pd.Series(direction, index=d.index) + '_' + vol_state + '_' + turn_state
    d = d[valid].copy()
    rows = []
    for h in [1, 5, 20]:
        col = f'fwd_ret{h}'
        z = d.dropna(subset=[col]).copy()
        # Benchmark uses exactly the same valid date/horizon population.
        z['excess'] = z[col] - z.groupby('date')[col].transform('mean')
        for (date, event), g in z.groupby(['date', 'event']):
            if len(g) >= 10:
                rows.append([date, event, h, len(g), g[col].mean(), g.excess.mean()])
        # Additional prespecified compression-breakout hypothesis.
        z = z[z.prior_compressed.le(.7) & z.vol_expansion.ge(1.25) & z.abnormal_turnover.ge(1.5)]
        for date, g in z.groupby('date'):
            if len(g) >= 10:
                rows.append([date, 'compression_breakout', h, len(g), g[col].mean(), g.excess.mean()])
    periods = pd.DataFrame(rows, columns=['date', 'event', 'horizon', 'n', 'ret', 'excess'])
    periods.to_csv(OUT / 'event_periods.csv', index=False)
    groups = ['event', 'horizon']
    summary = periods.groupby(groups)[['ret', 'excess', 'n']].mean()
    summary['periods'] = periods.groupby(groups).size()
    summary['excess_hac_t'] = periods.groupby(groups).excess.apply(hac)
    summary.to_csv(OUT / 'event_summary.csv')
    periods.assign(year=periods.date.dt.year).groupby(['year'] + groups)[['excess', 'n']].mean().to_csv(OUT / 'event_yearly.csv')
    return summary


def models(panel):
    needed = BASE + NEW + ['fwd_ret5', 'fwd_risk5', 'label_end5']
    d = panel.dropna(subset=needed).copy()
    assert (d.label_end5 > d.date).all()
    d[BASE + NEW] = d.groupby('date')[BASE + NEW].rank(pct=True) - .5
    d['price_x_vol'] = d.ret5 * d.vol_expansion
    d['price_x_turn'] = d.ret5 * d.abnormal_turnover
    d['vol_x_turn'] = d.vol_expansion * d.abnormal_turnover
    sets = {'baseline': BASE, 'add_raw': BASE + ['raw_vov5'], 'add_cv': BASE + ['cv_vov5'],
            'expansion_only': BASE + ['vol_expansion'],
            'context': BASE + ['cv_vov5', 'vol_expansion', 'price_x_vol', 'price_x_turn', 'vol_x_turn']}
    predictions = []
    for year in range(2020, int(d.date.dt.year.max()) + 1):
        boundary = pd.Timestamp(year, 1, 1)
        train = d[(d.date < boundary) & (d.label_end5 < boundary)]
        test = d[d.date.dt.year.eq(year)]
        if len(train) < 1000 or test.empty:
            continue
        for target in ['return', 'risk']:
            if target == 'return':
                y = train.fwd_ret5 - train.groupby('date').fwd_ret5.transform('mean')
            else:
                y = train.groupby('date').fwd_risk5.rank(pct=True) - .5
            weights = 1 / train.groupby('date').date.transform('size')
            weights /= weights.mean()
            for name, cols in sets.items():
                for algo, model in [('ridge', Ridge(alpha=100)), ('tree', HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10, random_state=42))]:
                    model.fit(train[cols], y, sample_weight=weights)
                    z = test[['date', 'code', 'fwd_ret5', 'fwd_risk5']].copy()
                    z['prediction'] = model.predict(test[cols])
                    z['target'] = target
                    z['model'] = name + '_' + algo
                    predictions.append(z)
        print(f'Finished walk-forward year {year}', flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    assert not pred.duplicated(['date', 'code', 'target', 'model']).any()
    pred.to_parquet(OUT / 'predictions.parquet', index=False)
    counts = pred.groupby(['target', 'model', 'date']).size().unstack(['target', 'model'])
    assert counts.nunique(axis=1).eq(1).all()
    rows = []
    for (target, model, date), g in pred.groupby(['target', 'model', 'date']):
        label = 'fwd_ret5' if target == 'return' else 'fwd_risk5'
        q = pd.qcut(g.prediction.rank(method='first'), 5, labels=False)
        top, low = g.loc[q.eq(4)], g.loc[q.eq(0)]
        rows.append([date, target, model, len(g), spearmanr(g.prediction, g[label]).statistic,
                     top.fwd_ret5.mean() - g.fwd_ret5.mean(), low.fwd_risk5.mean() / g.fwd_risk5.mean(),
                     low.fwd_ret5.mean() - g.fwd_ret5.mean()])
    perf = pd.DataFrame(rows, columns=['date', 'target', 'model', 'n', 'ic', 'top_return_excess', 'low_risk_ratio', 'low_return_excess'])
    perf.to_csv(OUT / 'oos_periods.csv', index=False)
    groups = ['target', 'model']
    summary = perf.groupby(groups)[['ic', 'top_return_excess', 'low_risk_ratio', 'low_return_excess']].mean()
    summary['periods'] = perf.groupby(groups).size()
    summary['top_excess_hac_t'] = perf.groupby(groups).top_return_excess.apply(hac)
    summary.to_csv(OUT / 'oos_summary.csv')
    delta = []
    for target in ['return', 'risk']:
        z = perf[perf.target.eq(target)]
        for algo in ['ridge', 'tree']:
            baseline = z[z.model.eq('baseline_' + algo)].set_index('date')
            for name in ['add_raw', 'add_cv', 'expansion_only', 'context']:
                other = z[z.model.eq(name + '_' + algo)].set_index('date')
                for metric in ['ic', 'top_return_excess', 'low_risk_ratio']:
                    dif = other[metric] - baseline[metric]
                    delta.append([target, name + '_' + algo, metric, dif.mean(), hac(dif), len(dif)])
            expansion = z[z.model.eq('expansion_only_' + algo)].set_index('date')
            context = z[z.model.eq('context_' + algo)].set_index('date')
            dif = context.ic - expansion.ic
            delta.append([target, 'context_minus_expansion_' + algo, 'ic', dif.mean(), hac(dif), len(dif)])
    pd.DataFrame(delta, columns=['target', 'model', 'metric', 'paired_delta', 'hac_t', 'periods']).to_csv(OUT / 'paired_model_deltas.csv', index=False)
    perf.assign(year=perf.date.dt.year).groupby(['year'] + groups)[['ic', 'top_return_excess', 'low_risk_ratio']].mean().to_csv(OUT / 'oos_yearly.csv')
    return summary


def plot(perf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for target, ax in zip(['return', 'risk'], axes):
        for name in ['baseline_tree', 'add_cv_tree', 'expansion_only_tree', 'context_tree']:
            z = perf[(perf.target == target) & (perf.model == name)].sort_values('date')
            ax.plot(z.date, z.ic.rolling(26, min_periods=13).mean(), label=name)
        ax.axhline(0, color='grey', lw=.7)
        ax.set_title(target + ': trailing 26-period mean rank IC')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / 'rolling_oos_ic.png', dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    panel = build()
    panel.to_parquet(OUT / 'panel.parquet', index=False)
    print('Panel constructed; causality and label checks passed', flush=True)
    diag = diagnostics(panel)
    events = event_study(panel)
    with threadpool_limits(limits=4):
        summary = models(panel)
    plot(pd.read_csv(OUT / 'oos_periods.csv', parse_dates=['date']))
    (OUT / 'audit.json').write_text(json.dumps({'panel_rows': len(panel), 'dates': panel.date.nunique(), 'sample_every_n_days': 5,
        'oos_start_year': 2020, 'hac_lag': 8, 'minimum_event_stocks': 10,
        'event_thresholds': {'vol_expand': 1.25, 'vol_contract': .8, 'abnormal_turnover': 1.5, 'prior_compression': .7},
        'industry_size_controls_available': False, 'causality_checks_passed': True}, indent=2), encoding='utf-8')
    print(diag.round(4).to_string())
    print(events.round(5).to_string())
    print(summary.round(5).to_string())


if __name__ == '__main__':
    main()
