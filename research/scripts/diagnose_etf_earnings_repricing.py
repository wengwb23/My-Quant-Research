"""Point-in-time announcement diagnostics on historical ETF index weights."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_extended_etf_states import R, ROOT, history


OUT = R / 'research_etf_earnings_repricing'
REF = ROOT / 'data/etf_index_reference_20261120'


def finance(extra_files=()):
    data = ROOT / 'data'
    base = data / 'constituent_financial_history_2010_20261113/announced_by_20261113.parquet'
    extra = data / 'fullmarket_financial_evidence_20261118'
    cols = ['ts_code', 'ann_date', 'end_date', 'netprofit_yoy']
    files = [base, *sorted(extra.glob('*_per_code/*.parquet')), *extra_files]
    frames = [pd.read_parquet(path, columns=cols) for path in files]
    f = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    for date in ('ann_date', 'end_date'):
        f[date] = pd.to_datetime(f[date].astype('string'), format='%Y%m%d', errors='coerce')
    f = f.loc[(f.ann_date >= f.end_date) & f.ann_date.le('2026-11-13')]
    f = f.drop_duplicates()
    events = ['ts_code', 'ann_date', 'end_date']
    first = f.sort_values('ann_date').drop_duplicates(['ts_code', 'end_date'])
    conflicted = f[f.duplicated(events, keep=False)][events].drop_duplicates()
    first = first.merge(conflicted.assign(conflict=True), how='left', on=events)
    first.loc[first.conflict.eq(True), 'netprofit_yoy'] = np.nan
    return first


def snapshots():
    w = pd.read_parquet(REF/'historical_index_weights.parquet')
    w['day'] = pd.to_datetime(w.trade_date)
    result = {}
    for (idx, day), g in w.groupby(['index_code', 'day']):
        weights = g[['con_code', 'weight']].drop_duplicates().set_index('con_code').weight
        if weights.index.is_unique and weights.gt(0).all() and 98 <= weights.sum() <= 102:
            result.setdefault(idx, {})[day] = weights / weights.sum()
    return result


def observe():
    reps, _, _, _, quotes, dates = history()
    reps = reps.loc[reps.signal.between('2019-01-01', '2026-11-13')].copy()
    mapping = pd.read_csv(REF/'ETF_index_exact_name_mapping.csv')
    mapping = mapping.query("status=='unique_exact_match'").set_index('key').index_codes
    reps['index_code'] = (reps.benchmark_key.map(mapping)
                          .fillna(reps.benchmark_key.str.replace(r'100$', '', regex=True).map(mapping)))
    weights = snapshots()
    f = finance()
    px = quotes.pivot(index='date', columns='ts_code', values='adj_close').reindex(dates)
    rows = []
    for signal, group in reps.groupby('signal'):
        asof = f[f.ann_date.lt(signal)].sort_values(['end_date', 'ann_date']).drop_duplicates('ts_code', keep='last')
        recent = asof.loc[asof.ann_date.ge(signal-pd.Timedelta(days=45))].set_index('ts_code').netprofit_yoy
        for item in group.itertuples():
            row = dict(signal=signal, entry=item.entry, code=item.code, index=item.index_code,
                       category=item.category, momentum=item.return20, A=item.A20,
                       breadth=item.breadth, amount=item.amount20)
            portfolio = weights.get(item.index_code, {})
            snapshot = max((d for d in portfolio if 31 <= (signal-d).days <= 150), default=None)
            if snapshot is None:
                rows.append(dict(row, status='unmapped' if pd.isna(item.index_code) else 'no_snapshot'))
                continue
            w = portfolio[snapshot]
            yoy = recent.reindex(w.index)
            available = yoy.notna()
            covered = w[available].sum()
            row.update(status='has_snapshot', snapshot=snapshot, constituents=len(w),
                       reported=int(available.sum()), coverage=covered)
            if covered > 0:
                row['profit_growth_breadth'] = w[yoy.gt(0)].sum()/covered
            pos = dates.get_indexer([item.entry])[0]
            for h in (5, 20):
                if pos < 0 or pos+h >= len(dates):
                    continue
                marks = px[item.code].iloc[pos:pos+h+1]
                if marks.gt(0).all():
                    row[f'return{h}'] = marks.iloc[-1]/marks.iloc[0]-1
            rows.append(row)
    return pd.DataFrame(rows), f


def compare(rows):
    rows = rows.sort_values(['amount','code'], ascending=[False, True])
    rows = rows[rows.status.eq('has_snapshot')].drop_duplicates(['signal','index'])
    out = []
    for threshold in (.4, .6):
        for h in (5, 20):
            for signal, group in rows[rows.coverage.ge(threshold)&rows.reported.ge(5)].groupby('signal'):
                g = group.dropna(subset=[f'return{h}', 'A', 'momentum']).copy()
                if len(g) < 5 or g.profit_growth_breadth.nunique() < 3:
                    continue
                y = g[f'return{h}']
                ranks = g[['profit_growth_breadth','momentum','A']].rank(pct=True)
                # Remove contemporaneous A and price ranks before splitting the financial scores.
                x = np.column_stack([np.ones(len(g)), ranks[['momentum','A']]])
                f = ranks.profit_growth_breadth
                scores = {'raw':f, 'price_rank_adjusted':f-x@np.linalg.lstsq(x,f,rcond=None)[0]}
                for method, score in scores.items():
                    high, low = y[score.gt(score.median())], y[score.le(score.median())]
                    if high.empty or low.empty:
                        continue
                    out.append(dict(signal=signal, entry=g.entry.iloc[0], h=h, threshold=threshold,
                                    method=method, groups=len(g), high=high.mean(), low=low.mean(),
                                    diff=high.mean()-low.mean(), rank_ic=score.corr(y, method='spearman'),
                                    breadth=g.breadth.iloc[0]))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, f = observe()
    assert (rows.snapshot.dropna() <= rows.loc[rows.snapshot.notna(),'signal']-pd.Timedelta(days=31)).all()
    scores = compare(rows)
    nav = pd.read_parquet(ROOT/'etf_personal_backtest_results/20200101_e007_10000/daily_nav.parquet')
    nav = nav.set_index('date').sort_index()
    exposed = nav.cash.div(nav.value).lt(.95)
    for horizon in (5, 20):
        mask = scores.h.eq(horizon)
        ret = nav.value.shift(-horizon).div(nav.value).sub(1)
        scores.loc[mask, 'e007_same_window'] = scores.loc[mask, 'entry'].map(ret)
        scores.loc[mask, 'e007_exposed_at_entry'] = scores.loc[mask, 'entry'].map(exposed)
    for name, frame in [('成分与公告覆盖',rows), ('同月配对与E007同窗',scores)]:
        frame.to_csv(OUT/f'{name}.csv', index=False, encoding='utf-8-sig')
    print(len(f), f.ts_code.nunique(), rows.status.value_counts().to_dict())
    print(scores.groupby(['threshold','h','method']).agg(n=('diff','size'), high=('high','mean'),
              low=('low','mean'),diff=('diff','mean'),ic=('rank_ic','mean')).round(4))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
