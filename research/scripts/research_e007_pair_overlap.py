"""E007: test a same-pool replacement of the second sleeve on correlated months."""
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from etf_review_candidate import candidate_target
from research_current_gold_defense import ensure
from research_s003_dividend_diversification import load_data, performance_files
from track_s002_equal_gold_shadow import gold_schedule, weights

R = ROOT / 'research/results'
OUT = R / 'research_e007_pair_overlap'
PRIOR = R / 'research_s002_top2_risk_audit_results'
SOURCE = R / 'research_e007_selection_gold_holding_results'
REF = ROOT / 'data/etf_index_reference_20261120'
PROXIES = ['510300.SH', '510500.SH']
ARMS = ('residual', 'residual_and_weights')


def write(data, name):
    pd.DataFrame(data).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def constituent_snapshots(legs):
    mapping = pd.read_csv(REF / 'ETF_index_exact_name_mapping.csv')
    mapping = mapping[mapping.status.eq('unique_exact_match')].set_index('key').index_codes
    index_codes = legs.benchmark.str.replace(r'100$', '', regex=True).map(mapping)
    index_codes = legs.benchmark.map(mapping).fillna(index_codes)
    chunks = [pd.read_parquet(REF / 'historical_index_weights.parquet')]
    chunks += [pd.read_parquet(p) for p in sorted((OUT / 'weights').glob('*.parquet'))]
    all_weights = pd.concat(chunks, ignore_index=True)
    all_weights['trade_date'] = pd.to_datetime(all_weights.trade_date)
    weight_lists = {}
    for (code, date), data in all_weights[all_weights.index_code.isin(index_codes)].groupby(['index_code', 'trade_date']):
        q = data[['con_code', 'weight']].drop_duplicates()
        w = q.set_index('con_code').weight
        if w.index.is_unique and w.gt(0).all() and 98 <= w.sum() <= 102:
            weight_lists.setdefault(code, {})[date] = w / w.sum()
    rows, usable = [], {}
    for item, index in zip(legs.itertuples(), index_codes, strict=True):
        possible = weight_lists.get(index, {})
        cutoff = item.signal - pd.Timedelta(days=31)
        earliest = item.signal - pd.Timedelta(days=150)
        date = max((d for d in possible if earliest <= d <= cutoff), default=pd.NaT)
        status = 'missing_unique_index' if pd.isna(index) else 'missing_recent_valid_snapshot'
        stocks = None
        if pd.notna(date):
            w = possible[date]
            usable[item.signal, item.code] = w
            stocks, status = len(w), 'usable'
        rows.append(dict(signal=item.signal, rank=item.rank, code=item.code, index=index,
                         snapshot=date, stocks=stocks, status=status))
    write(rows, '成分权重覆盖.csv')
    return usable


def overlap(a, b):
    if a is None or b is None:
        return np.nan
    return np.minimum(a, b.reindex(a.index, fill_value=0)).sum()


def residuals(prices):
    ret = np.log(prices.where(prices.gt(0))).diff().iloc[1:]
    market = ret[PROXIES[0]]
    factors = pd.DataFrame({'market':market, 'size':ret[PROXIES[1]]-market})
    result = {}
    for code in ret.columns.difference(PROXIES):
        g = factors.assign(y=ret[code]).dropna()
        if len(g) < 50:
            continue
        design = np.column_stack([np.ones(len(g)), g[['market','size']]])
        beta = np.linalg.lstsq(design, g.y, rcond=None)[0]
        e = g.y-design@beta
        if e.std() > 1e-12:
            result[code] = e
    return pd.DataFrame(result)


def paired_outcome(px, two_legs, entry, stop):
    trajectory = []
    for item in two_legs:
        # Both allocations remain at their initial notional; after exit proceeds become cash.
        p = px.loc[entry:stop, item.code]
        v = p/p.at[entry]
        v = v.where(v.index <= item.exit, v.at[item.exit])
        trajectory.append(v)
    pair = sum(trajectory)/2
    if pair.isna().any():
        return np.nan, np.nan, np.nan
    return pair.iloc[-1]-1, (pair/pair.cummax()-1).min(), pair.pct_change().min()


def investigate(panel, calendar):
    sample = pd.read_csv(PRIOR / '高广度样本覆盖.csv',parse_dates=['signal','entry'])
    legs = pd.read_csv(PRIOR / '高广度逐月逐席位.csv',parse_dates=['signal'])
    legs = legs[legs['rank'].le(3)]
    realised = pd.read_csv(SOURCE / '行业同日全池逐席位.csv', parse_dates=['signal','exit','stop'])
    holdings = constituent_snapshots(legs)
    codes = set('|'.join(sample.codes).split('|')) | set(PROXIES)
    px = panel.loc[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    events, choices = [], {}
    for event in sample.itertuples():
        signal = event.signal
        reps = event.codes.split('|')
        top = legs.loc[legs.signal.eq(signal)].sort_values('rank')
        first, second, third = top.code
        raw = px.reindex(index=calendar[calendar<=signal][-61:],columns=[*reps,*PROXIES])
        e = residuals(raw)
        corr = e.corr(min_periods=50).get(first,pd.Series(dtype=float)).drop(index=first,errors='ignore').dropna()
        rho12,rho13 = corr.get(second,np.nan),corr.get(third,np.nan)
        quartile = corr.quantile(.75)
        w = [holdings.get((signal,c)) for c in (first,second,third)]
        w12,w13 = overlap(w[0],w[1]), overlap(w[0],w[2])
        price_flag = len(corr)>=8 and rho12>=quartile and rho13<rho12
        weight_flag = bool(price_flag and w13<w12)
        choices[str(signal.date())] = dict(residual=price_flag,residual_and_weights=weight_flag,
                                            rank1=first,rank2=second,rank3=third)
        entries = realised[realised.signal.eq(signal)].set_index('code',drop=False)
        observed = [next(entries.loc[[c]].itertuples()) for c in (first,second,third)]
        assert all(z.status=='ok' for z in observed)
        p12 = paired_outcome(px, observed[:2], event.entry,observed[0].stop)
        p13 = paired_outcome(px, observed[::2],event.entry,observed[0].stop)
        events.append(dict(signal=signal,entry=event.entry,pool_size=len(reps),valid_corr=len(corr),
                           first=first,second=second,third=third,rho12=rho12,rho13=rho13,
                           pool_p75=quartile,overlap12=w12,overlap13=w13,residual=price_flag,
                           residual_and_weights=weight_flag,pair12_return=p12[0],pair13_return=p13[0],
                           pair12_drawdown=p12[1],pair13_drawdown=p13[1],
                           pair12_lowest_day=p12[2],pair13_lowest_day=p13[2]))
    write(events,'同月双席逐期证据.csv')
    return choices


def backtest(panel, gold, calendar, latest, choices):
    source = R / 'research_e007_s002_s003_comparison/统一账户指标.csv'
    baseline = pd.read_csv(source,dtype={'window':str})
    baseline = baseline.query("strategy=='E007' and window in ['long','5y','3y','1y','june','3m']")
    assert baseline.end.eq(str(latest.date())).all()
    series = {code:g.set_index('date').sort_index() for code,g in
              panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    signals, cache = {}, {}

    def target(raw, prices, catalog, *, arm):
        stamp = raw['signal_date']
        if stamp not in cache:
            cache[stamp] = candidate_target(raw,prices,catalog)
        model = cache[stamp]
        if model['branch']=='industry' and stamp in choices:
            decision = choices[stamp]
            current = model['targets'][:3]
            assert [r['code'] for r in current] == [decision[k] for k in ('rank1','rank2','rank3')]
            if decision[arm]:
                return {**model,'targets':[dict(current[i],target_weight=.5) for i in (0,2)]}
        return weights(model)

    # Include feature decisions in the research cache identity whenever constituent data is refreshed.
    version = pd.util.hash_pandas_object(pd.DataFrame(choices).T).sum()
    rows = baseline.to_dict('records')
    for case in baseline.itertuples():
        start,end = pd.Timestamp(case.requested_start),pd.Timestamp(case.end)
        for arm in ARMS:
            path=OUT/'ledgers'/f'{case.window}_{arm}_{case.capital}_{case.bps}_{version}'
            addon=gold_schedule(series,calendar,end,start,None,[])
            stats=ensure(panel,end,gold=gold,calendar=calendar,capital=case.capital,start=start,
                         signals=signals,research_output=path,additional_plans=addon,
                         target_transform=partial(target,arm=arm),slippage_bps=case.bps)
            row,_ = performance_files(case.window,start,case.capital,arm,1,stats,path)
            assert (row['start'],row['end'],row['observations'])==(case.start,case.end,case.observations)
            rows.append(dict(row,bps=case.bps,source=str(path.relative_to(ROOT))))
        print(case.window,case.capital,case.bps,flush=True)
    write(rows,'双本金账户.csv')
    monthly=[]
    for item in pd.DataFrame(rows).query("window=='june' and bps==0").itertuples():
        nav=pd.read_parquet(ROOT/item.source/'daily_nav.parquet').set_index('date').value
        monthly.extend(dict(strategy=item.strategy,capital=item.capital,month=str(m),balance=v)
                       for m,v in nav.groupby(nav.index.to_period('M')).last().items())
    write(monthly,'六月起逐月余额.csv')


def main():
    OUT.mkdir(exist_ok=True)
    _,panel,gold,calendar,latest = load_data()
    calendar = pd.DatetimeIndex(panel.date.unique()).sort_values()
    decisions = investigate(panel,calendar)
    print({arm:sum(int(d[arm]) for d in decisions.values()) for arm in ARMS},flush=True)
    backtest(panel,gold,calendar,latest,decisions)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
