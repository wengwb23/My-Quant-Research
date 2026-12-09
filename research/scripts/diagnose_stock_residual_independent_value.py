"""Hold recent price strength and volatility comparable before testing the double-window score."""
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_stock_residual_industry_state import OUT as STATE, PRIOR, R, exact_pool
from diagnose_stock_residual_path import prices


OUT = R / 'research_stock_residual_independent_value'
FACTORS = ['raw', 'A20', 'low_vol', 'raw_path', 'two_halves']
CONTROLS = ['raw', 'vol']


def diagnostics_input(stocks):
    _, quotes = prices()
    daily = np.log(quotes['close']).diff()
    vol = daily.rolling(20, min_periods=20).std()
    historical = daily.rolling(252, min_periods=200).std().shift(20)
    half = daily.rolling(10, min_periods=10).sum()
    previous_half = half.shift(10)
    raw_sum = daily.rolling(20, min_periods=20).sum()
    parts = []
    for signal, g in stocks.groupby('signal'):
        codes = g.code
        assert np.allclose(raw_sum.loc[signal, codes], g.raw, atol=1e-6)
        s = historical.loc[signal, codes].where(lambda x: x.gt(1e-8))
        raw_path = np.minimum(half.loc[signal, codes], previous_half.loc[signal, codes])/(s*np.sqrt(10))
        parts.append(pd.DataFrame(dict(signal=signal, code=codes.to_numpy(), vol=vol.loc[signal, codes].to_numpy(),
                                       raw_path=raw_path.to_numpy())))
    return pd.concat(parts, ignore_index=True)


def outcome(stock):
    return stock.assign(loss=stock.forward.clip(upper=0),
                        tail=stock.forward.lt(-.10).where(stock.forward.notna()))


def first_quintile(g):
    k = math.ceil(len(g)/5)
    rows = []
    for f in FACTORS:
        sorted_g = g.sort_values([f, 'code'], ascending=[False, True])
        top = sorted_g.head(k)
        if top.forward.notna().mean() < .90:
            return []
        rows.append(dict(factor=f, ic=g[f].corr(g.forward, method='spearman'),
                         excess=top.forward.mean()-g.forward.mean(), loss=top.loss.mean()-g.loss.mean(),
                         tail=top['tail'].mean()-g['tail'].mean()))
    return rows


def partial_ic(g):
    full = g.dropna(subset=['forward'])
    ranking = full[[*CONTROLS, 'two_halves', 'raw_path', 'forward', 'loss']].rank(pct=True)
    r, v = ranking.raw, ranking.vol
    design = np.column_stack([np.ones(len(full)), r, v, r*r, v*v, r*v])
    y = ranking[['two_halves', 'raw_path', 'forward', 'loss']].to_numpy()
    fit = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    residual = pd.DataFrame(fit, columns=['double', 'raw_path', 'ret', 'loss'])
    residual.loc[:, residual.std().le(1e-10)] = np.nan
    metrics = residual.corr()
    return [dict(factor=f, ic=metrics.loc[x, 'ret'], loss_ic=metrics.loc[x, 'loss'])
            for f, x in [('two_halves', 'double'), ('raw_path', 'raw_path')]]


def comparable(g):
    ranks = g[CONTROLS].rank(pct=True)
    split = np.ceil(ranks*3).astype(int)
    out = []
    for (raw, vol), q in g.groupby([split.raw, split.vol]):
        if len(q) < 6:
            continue
        n = len(q)//3
        for f in ('two_halves', 'raw_path'):
            o = q.sort_values([f, 'code'], ascending=[False, True])
            top, bottom = o.head(n), o.tail(n)
            if top.forward.notna().mean() < .80 or bottom.forward.notna().mean() < .80:
                continue
            out.append(dict(factor=f, raw_bin=raw, vol_bin=vol, cell_n=len(q), arm_n=n,
                            excess=top.forward.mean()-bottom.forward.mean(),
                            loss=top.loss.mean()-bottom.loss.mean(), tail=top['tail'].mean()-bottom['tail'].mean(),
                            raw_gap=top.raw.mean()-bottom.raw.mean(), vol_gap=top.vol.mean()-bottom.vol.mean()))
    cells = pd.DataFrame(out)
    if not len(cells):
        return []
    paired = cells.groupby(['raw_bin', 'vol_bin']).filter(lambda b: len(b)==2)
    return paired.to_dict('records')


def gather(panel):
    out = {'quintile': [], 'partial': [], 'cells': []}
    for (scope, entry, industry), g in panel.groupby(['scope', 'entry', 'industry']):
        g = outcome(g.dropna(subset=FACTORS))
        if len(g) < 15 or g.forward.notna().mean() < .90:
            continue
        base = dict(scope=scope, entry=entry, industry=industry, names=len(g),
                    e007_high=g.e007_high.iloc[0], high_A=g.high_A.iloc[0])
        for mode, stat in [('quintile', first_quintile(g)), ('partial', partial_ic(g)), ('cells', comparable(g))]:
            out[mode].extend(dict(base, **x) for x in stat)
    return {key: pd.DataFrame(rows) for key, rows in out.items()}


def summarize(tables):
    result = []
    rng = np.random.default_rng(7007)
    variables = ['ic', 'loss_ic', 'excess', 'loss', 'tail', 'raw_gap', 'vol_gap']
    for mode, d in tables.items():
        d = d.copy()
        if mode == 'cells':
            detail = d.groupby(['scope', 'entry', 'industry', 'factor', 'e007_high', 'high_A', 'raw_bin'])
            top = detail[[m for m in variables if m in d]].mean().reset_index().query("raw_bin==3")
            d = d.groupby(['scope', 'entry', 'industry', 'factor', 'e007_high', 'high_A'])[
                [m for m in variables if m in d]].mean().reset_index()
        else:
            top = d.iloc[:0]
        samples = {'all': d, '2021-2023': d[d.entry.dt.year.le(2023)], '2024+': d[d.entry.dt.year.ge(2024)],
                   '2026-06+': d[d.entry.ge('2026-06-01')], 'E007_high': d[d.e007_high], 'top_raw_bin': top,
                   'strong_A_2024+': d[d.scope.eq('index') & d.high_A & d.entry.dt.year.ge(2024)]}
        for sample, z in samples.items():
            for scope, g in z.groupby('scope'):
                for metric in (m for m in variables if m in g):
                    y = g.groupby(['entry', 'factor'])[metric].mean().unstack('factor')
                    if 'two_halves' in y and 'raw_path' in y:
                        y['double_less_raw_path'] = y.two_halves-y.raw_path
                    for factor, series in y.items():
                        series = series.dropna()
                        if series.empty:
                            continue
                        blocks = list(series.groupby(series.index.year))
                        low = high = np.nan
                        if len(blocks) >= 2:
                            idx = rng.integers(len(blocks), size=(10000, len(blocks)))
                            sizes = np.array([len(v) for _, v in blocks])
                            sums = np.array([v.sum() for _, v in blocks])
                            low, high = np.quantile(sums[idx].sum(axis=1)/sizes[idx].sum(axis=1), [.025, .975])
                        result.append(dict(mode=mode, scope=scope, sample=sample, metric=metric, factor=factor,
                                           months=len(series), mean=series.mean(), positive=series.gt(0).sum(),
                                           low95=low, high95=high))
    return pd.DataFrame(result)


def main():
    stocks = pd.read_parquet(PRIOR/'个股因子面板.parquet')
    supplemental = diagnostics_input(stocks)
    exact, _ = exact_pool(stocks)
    fixed = pd.read_csv(STATE/'行业条件逐组.csv', parse_dates=['entry'])
    fixed['high_A'] = fixed.groupby(['scope', 'entry']).strength.rank(pct=True).gt(2/3)
    both = pd.concat([stocks.assign(scope='SW1'), exact.assign(scope='index')], ignore_index=True)
    both = both.merge(fixed[['scope', 'entry', 'industry', 'high_A']], on=['scope', 'entry', 'industry'],
                      validate='many_to_one').merge(supplemental, on=['signal', 'code'], validate='many_to_one')
    tables = gather(both.assign(low_vol=-both.vol))
    OUT.mkdir(exist_ok=True)
    for mode, d in tables.items():
        d.to_csv(OUT/f'{mode}_逐组诊断.csv', index=False, encoding='utf-8-sig')
    summarize(tables).to_csv(OUT/'独立信息汇总.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
