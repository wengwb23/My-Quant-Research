"""Audit exact-index weight coverage and year dependence for E007's two seats."""
import numpy as np
import pandas as pd

from research_e007_pair_overlap import OUT as PREVIOUS, REF, ROOT, overlap

OUT = ROOT / 'research/results/research_e007_pair_overlap_audit'
LAGS = (15, 31, 45)


def normalize(frame):
    frame = frame[['index_code', 'trade_date', 'con_code', 'weight']].copy()
    frame['trade_date'] = pd.to_datetime(frame.trade_date.astype(str), format='mixed')
    return frame


def snapshots(frame):
    result = {}
    for (index, stamp), values in frame.groupby(['index_code', 'trade_date']):
        weights = values[['con_code', 'weight']].drop_duplicates().set_index('con_code').weight
        if weights.index.is_unique and weights.gt(0).all() and 98 <= weights.sum() <= 102:
            result.setdefault(index, {})[stamp] = weights / weights.sum()
    return result


def measure(legs, months, weights, source, lag):
    seats, usable = [], {}
    for row in legs.itertuples(index=False):
        history = weights.get(row.index, {})
        stamp = max((date for date in history if lag <= (row.signal - date).days <= 150), default=pd.NaT)
        usable[row.signal, row.code] = history.get(stamp)
        seats.append(dict(source=source, lag=lag, signal=row.signal, rank=row.rank, code=row.code,
                          index=row.index, snapshot=stamp))
    rows = []
    for row in months.itertuples(index=False):
        a, b, c = (usable.get((row.signal, code)) for code in (row.first, row.second, row.third))
        w12, w13 = overlap(a, b), overlap(a, c)
        matched = np.isfinite(w12) and np.isfinite(w13)
        rows.append(dict(source=source, lag=lag, signal=row.signal, rho12=row.rho12, rho13=row.rho13,
                         overlap12=w12, overlap13=w13, price_trigger=row.residual, both_pairs_covered=matched,
                         improves_overlap=matched and w13 < w12 - 1e-10,
                         joint_trigger=matched and row.residual and w13 < w12 - 1e-10))
    return pd.DataFrame(rows), pd.DataFrame(seats)


def main():
    OUT.mkdir(exist_ok=True)
    legs = pd.read_csv(PREVIOUS / '成分权重覆盖.csv', parse_dates=['signal', 'snapshot'])
    months = pd.read_csv(PREVIOUS / '同月配对与原始相关对照.csv', parse_dates=['signal', 'entry'])
    indexes = set(legs['index'].dropna())
    base = normalize(pd.read_parquet(REF / 'historical_index_weights.parquet'))
    base = base.loc[base.index_code.isin(indexes)]
    source_paths = sorted((PREVIOUS / 'weights').glob('*.parquet'))
    replay = snapshots(pd.concat([base, *(normalize(pd.read_parquet(path)) for path in source_paths)]))
    extra_paths = [path for path in (REF / 'weight_requests').glob('*.parquet')
                   if path.name.split('_', 1)[0] in indexes]
    extra_paths += [path for path in (ROOT / 'data/etf_full_history_2010/components/index_weights').glob('*.parquet')
                    if path.name.split('_', 1)[0] in indexes]
    supplemental = pd.concat([base, *(normalize(pd.read_parquet(path)) for path in extra_paths)])
    expanded = {key: values.copy() for key, values in snapshots(supplemental).items()}
    for key, values in replay.items():
        expanded.setdefault(key, {}).update(values)
    all_months, all_seats = [], []
    for source, data in [('replay', replay), ('expanded', expanded)]:
        for lag in LAGS:
            pairs, seats = measure(legs, months, data, source, lag)
            all_months.append(pairs)
            all_seats.append(seats)
    pairs = pd.concat(all_months, ignore_index=True)
    seats = pd.concat(all_seats, ignore_index=True)
    original = pairs.query("source == 'replay' and lag == 31")
    assert np.allclose(original.overlap12, months.overlap12, equal_nan=True)
    assert np.allclose(original.overlap13, months.overlap13, equal_nan=True)
    assert original.joint_trigger.tolist() == months.residual_and_weights.tolist()
    summary = pairs.groupby(['source', 'lag']).agg(
        months=('signal', 'size'), two_original_weights=('overlap12', 'count'),
        fully_covered=('both_pairs_covered', 'sum'), overlap_reductions=('improves_overlap', 'sum'),
        joint_triggers=('joint_trigger', 'sum'),
    ).join(seats.assign(available=seats.snapshot.notna()).groupby(['source', 'lag']).available.sum())
    chosen = months.loc[months.residual].copy()
    chosen['entry_year'] = chosen.entry.dt.year
    chosen['dd_improvement'] = chosen.pair13_drawdown - chosen.pair12_drawdown
    chosen['worst_day_improvement'] = chosen.pair13_lowest_day - chosen.pair12_lowest_day
    subsets = [('all', chosen), *((f'exclude_{year}', chosen.loc[chosen.entry_year.ne(year)])
                                  for year in sorted(chosen.entry_year.unique()))]
    sensitivity = pd.DataFrame([dict(sample=label, months=len(part),
                                     return_delta=part.return_delta.mean(),
                                     drawdown_improvement=part.dd_improvement.mean(),
                                     worst_day_improvement=part.worst_day_improvement.mean(),
                                     return_up=part.return_delta.gt(0).sum(),
                                     drawdown_improved=part.dd_improvement.gt(0).sum())
                                for label, part in subsets])
    for name, table in [('coverage', summary.reset_index()), ('pair_months', pairs),
                        ('weight_seats', seats), ('exclude_year', sensitivity)]:
        table.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    print(f'Supplemental exact-index archive files: {len(extra_paths)}')
    print(summary.to_string())
    print(sensitivity.to_string(index=False))


if __name__ == '__main__':
    main()
