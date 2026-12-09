"""Reproducible, chronological volatility-of-volatility research. No network calls."""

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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

ROOT = PROJECT_ROOT
OUT = ROOT / 'research/results/research_results'


def build():
    p = pd.read_parquet(ROOT / 'data/prices.parquet')
    assert not p.duplicated(['date', 'code']).any()
    px = p.pivot(index='date', columns='code', values='adj_close').sort_index()
    ret = np.log(px / px.shift())
    sigma = ret.rolling(5, min_periods=5).std(ddof=1)
    # Two distinct ideas: instability of volatility and today's relative shock.
    vov = sigma.rolling(5, min_periods=5).std(ddof=1)
    relative = sigma / sigma.shift().rolling(5, min_periods=5).mean() - 1
    # Signal at t close, hypothetical entry t+1 close, exit t+6 close.
    target = px.shift(-6) / px.shift(-1) - 1
    risk = pd.concat([ret.shift(-k).pow(2) for k in range(2, 7)], keys=range(5)).groupby(level=1).sum(min_count=5).pow(.5)
    dates = px.index[15:-6:5]
    m = pd.read_parquet(ROOT / 'data/membership.parquet')
    snaps = sorted(m.trade_date.unique())
    rows = []
    features = {'vov5': vov, 'relative_vol5': relative, 'vol5': sigma}
    for d in dates:
        # Strictly earlier snapshot: monthly snapshots are not exact effective dates.
        previous = [s for s in snaps if s < d]
        if not previous:
            continue
        codes = m.loc[m.trade_date.eq(previous[-1]), 'code']
        g = pd.DataFrame({'code': codes.values, 'date': d})
        for name, frame in features.items():
            g[name] = frame.loc[d].reindex(codes).to_numpy()
        g['fwd_ret5'] = target.loc[d].reindex(codes).to_numpy()
        g['fwd_risk5'] = risk.loc[d].reindex(codes).to_numpy()
        g['label_end'] = px.index[px.index.get_loc(d) + 6]
        rows.append(g)
    panel = pd.concat(rows, ignore_index=True)
    basic = ROOT / 'data/daily_basic.parquet'
    if basic.exists():
        b = pd.read_parquet(basic)
        assert not b.duplicated(['date', 'code']).any()
        panel = panel.merge(b[['date', 'code', 'turnover_rate', 'pe_ttm']], on=['date', 'code'], how='left')
        panel['earnings_yield'] = 1 / panel.pe_ttm.where(panel.pe_ttm.gt(0))
    return panel, p


def main():
    OUT.mkdir(exist_ok=True)
    panel, prices = build()
    factors = ['vov5', 'relative_vol5', 'vol5']
    if 'turnover_rate' in panel:
        factors += ['turnover_rate', 'earnings_yield']
    panel.to_parquet(OUT / 'panel.parquet', index=False)
    ic_rows = []
    for d, g in panel.groupby('date'):
        for f in factors:
            for y in ['fwd_ret5', 'fwd_risk5']:
                z = g[[f, y]].dropna()
                if len(z) >= 100 and z[f].nunique() > 1:
                    ic_rows.append([d, f, y, spearmanr(z[f], z[y]).statistic])
    ic = pd.DataFrame(ic_rows, columns=['date', 'factor', 'target', 'rank_ic'])
    ic.to_csv(OUT / 'factor_ic.csv', index=False)
    summary = ic.groupby(['factor', 'target']).rank_ic.agg(['mean', 'std', 'count'])
    summary['naive_t'] = summary['mean'] / (summary['std'] / np.sqrt(summary['count']))
    def hac_t(s, lag=5):
        a = s.to_numpy() - s.mean()
        n = len(a)
        variance = np.dot(a, a) / n
        for k in range(1, min(lag + 1, n)):
            variance += 2 * (1 - k / (lag + 1)) * np.dot(a[k:], a[:-k]) / n
        return s.mean() / np.sqrt(variance / n) if variance > 0 else np.nan
    summary['hac_t_lag5'] = ic.groupby(['factor', 'target']).rank_ic.apply(hac_t)
    summary.to_csv(OUT / 'factor_summary.csv')
    ic.assign(year=ic.date.dt.year).groupby(['year', 'factor', 'target']).rank_ic.mean().to_csv(OUT / 'yearly_ic.csv')
    # Per-date rank normalization uses only the contemporaneous cross section.
    ranked = panel.groupby('date')[factors].rank(pct=True) - .5
    d = panel.copy()
    d[factors] = ranked
    sets = {'vol_only': ['vol5'], 'vov_only': ['vov5'], 'vol_plus_vov': ['vol5', 'vov5', 'relative_vol5']}
    if 'turnover_rate' in d:
        sets['turnover_value'] = ['turnover_rate', 'earnings_yield']
        sets['three_ideas'] = ['vov5', 'turnover_rate', 'earnings_yield']
        sets['common_vol_only'] = ['vol5']
        sets['common_turnover_value'] = ['turnover_rate', 'earnings_yield']
        sets['common_three_ideas'] = ['vov5', 'turnover_rate', 'earnings_yield']
    predictions = []
    for year in range(2020, int(d.date.dt.year.max()) + 1):
        boundary = pd.Timestamp(year, 1, 1)
        for name, cols in sets.items():
            required = ['vol5', 'vov5', 'turnover_rate', 'earnings_yield'] if name.startswith('common_') else cols
            train = d[(d.date < boundary) & (d.label_end < boundary)].dropna(subset=required + ['fwd_ret5'])
            test = d[d.date.dt.year.eq(year)].dropna(subset=required + ['fwd_ret5'])
            if len(train) < 1000 or test.empty:
                continue
            y = train.fwd_ret5 - train.groupby('date').fwd_ret5.transform('mean')
            weights = 1 / train.groupby('date').date.transform('size')
            weights = weights / weights.mean()
            for model_name, model in [('ridge', Ridge(alpha=100)), ('tree', HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10, random_state=42))]:
                model.fit(train[cols], y, sample_weight=weights)
                z = test[['date', 'code', 'fwd_ret5']].copy()
                z['prediction'] = model.predict(test[cols])
                z['model'] = name + '_' + model_name
                predictions.append(z)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_parquet(OUT / 'predictions.parquet', index=False)
    rows = []
    for (name, date), g in pred.groupby(['model', 'date']):
        g = g.copy()
        g['q'] = pd.qcut(g.prediction.rank(method='first'), 5, labels=False)
        q = g.groupby('q').fwd_ret5.mean()
        rows.append([name, date, spearmanr(g.prediction, g.fwd_ret5).statistic, q[4], q[0], g.fwd_ret5.mean()])
    perf = pd.DataFrame(rows, columns=['model', 'date', 'ic', 'top', 'bottom', 'universe'])
    perf['top_excess'] = perf.top - perf.universe
    perf['spread'] = perf.top - perf.bottom
    perf.to_csv(OUT / 'oos_periods.csv', index=False)
    agg = perf.groupby('model')[['ic', 'top', 'top_excess', 'spread']].mean()
    agg['periods'] = perf.groupby('model').size()
    agg['excess_hac_t'] = perf.groupby('model').top_excess.apply(hac_t)
    # Fixed cost sensitivity, not an estimate of realized trading costs.
    agg['excess_after_20bp_per_period'] = agg.top_excess - .002
    agg.to_csv(OUT / 'oos_summary.csv')
    perf.assign(year=perf.date.dt.year).groupby(['year', 'model'])[['ic', 'top_excess', 'spread']].mean().to_csv(OUT / 'oos_yearly.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, g in perf.groupby('model'):
        if name.endswith('_ridge'):
            ax.plot(g.date, (1 + g.top).cumprod() / (1 + g.universe).cumprod(), label=name)
    ax.set(title='Walk-forward top quintile / eligible equal-weight universe (gross)', ylabel='Relative wealth')
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / 'oos_relative_wealth.png', dpi=150)
    plt.close(fig)
    audit = {'rows': len(prices), 'stocks': int(prices.code.nunique()), 'start': str(prices.date.min().date()), 'end': str(prices.date.max().date()), 'basic_available': 'turnover_rate' in panel, 'signal_dates': int(panel.date.nunique()), 'sample_rows': len(panel)}
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))
    print(summary.round(4).to_string())
    print(agg.round(5).to_string())


if __name__ == '__main__':
    main()
