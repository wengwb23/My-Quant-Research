"""Fixed-parameter S002 defense and execution comparisons, with S003 month influence."""
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import project_paths
from etf_daily_review import apply_target_weights
from etf_frozen_tracking import rebalance
from etf_research_execution import rebalance_with_slippage
from etf_review_candidate import candidate_target
from research_current_gold_defense import ensure
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_top2_accounts import ARM

RESULTS = ROOT / 'research/results'
OUT = RESULTS / 'research_s002_four_improvements_results'
OLD = RESULTS / 'research_extended_price_history_results'
S003 = RESULTS / 'research_s003_top2_accounts_results'
MONEY = '511880.SH'
CAPITALS = (10000, 100000)


def save(table, filename):
    table.to_csv(OUT / filename, index=False, encoding='utf-8-sig')


def breadth_diagnostics():
    data = pd.read_csv(OLD / 'monthly_coverage.csv', parse_dates=['signal'])
    pool = data[data.scope.eq('全目录分类纠正版') & data.breadth.notna()].copy()
    if pool.empty:
        raise ValueError(f'Unknown corrected scope: {data.scope.unique()}')
    pool = pool.sort_values('signal')
    days = pool.signal.reset_index(drop=True)
    value = pool.breadth.reset_index(drop=True)
    n = pool.industries.reset_index(drop=True).astype(int)
    k = (n * value).round().astype(int)
    assert np.allclose(k / n, value)
    result = pd.DataFrame({'date': days, 'n': n, 'k': k, 'breadth': value})
    result['raw70'] = value.ge(.70)
    result['binomial90'] = binom.sf(k - 1, n, .5) <= .10
    ranks = []
    for i, day in enumerate(days):
        # Same trailing calendar span even when a month has no qualified pool.
        past = value[(days < day) & (days >= day - pd.DateOffset(months=36))]
        current = value.iloc[i]
        ranks.append((past.lt(current).sum() + .5 * past.eq(current).sum()) / len(past)
                     if len(past) >= 12 else np.nan)
    result['rolling_rank'] = ranks
    result['rank70'] = result.rolling_rank.ge(.70).where(result.rolling_rank.notna())
    result['era'] = np.where(days.dt.year < 2019, '2014–2018', '2019–2026')
    save(result, '广度逐月.csv')
    sampled = result.assign(five_sector_p_high=hypergeom.sf(3, n, k, 5))
    sampled['probability_vote_changes_if_n5'] = sampled.five_sector_p_high.where(
        ~sampled.raw70, 1 - sampled.five_sector_p_high)
    save(sampled, '同行情固定五票精确抽样.csv')
    rows = []
    for sample, frame in [('all', result), ('common', result.dropna(subset=['rank70']))]:
        for era, group in frame.groupby('era'):
            for rule in ('raw70', 'binomial90', 'rank70'):
                z = group.dropna(subset=[rule])
                rows.append(dict(sample=sample, era=era, rule=rule, months=len(z),
                                 high=int(z[rule].sum()), high_rate=z[rule].mean(),
                                 first=z.date.min(), last=z.date.max(), n_min=z.n.min(), n_max=z.n.max()))
    save(pd.DataFrame(rows), '广度频率.csv')


def breadth_live(target, panel, gold, high):
    if not high:
        return candidate_target({**target, 'branch': 'low_volatility'}, panel, gold)
    rows = target['research_representatives']
    leaders = sorted((r for r in rows if r['persistent']),
                     key=lambda r: (-r['adjusted20'], r['vol20'], r['code']))
    leftovers = sorted((r for r in rows if not r['persistent']),
                       key=lambda r: (r['vol20'], r['code']))
    ranked = [dict(row, target_weight=.2) for row in (leaders + leftovers)[:5]]
    adjusted = {**target, 'targets': ranked, 'branch': 'persistent_strength'}
    apply_target_weights(adjusted)
    return candidate_target(adjusted, panel, gold)


def mapped(target, panel, gold, weights):
    base = candidate_target(target, panel, gold)
    if base['branch'] != 'industry':
        return base
    return {**base, 'targets': [dict(row, target_weight=weight)
                                for row, weight in zip(base['targets'], weights)]}


def gold_exit(model, panel, calendar, entry, latest, *, kind, series, events):
    if model['branch'] != 'gold':
        return
    code = model['targets'][0]['code']
    quote = series[code]
    for day in calendar[(calendar >= entry) & (calendar <= latest) &
                        (calendar.to_period('M') == entry.to_period('M'))]:
        following = calendar[calendar > day]
        if not len(following):
            break
        due = following[0]
        if due.to_period('M') != entry.to_period('M'):
            break
        if due.to_period('W') == day.to_period('W'):
            continue
        close = quote.adj_close.reindex(calendar[calendar <= day][-21:])
        if len(close) != 21 or not close.gt(0).all():
            continue
        if kind == 'gold_ma20':
            broken = close.iloc[-1] < close.iloc[-20:].mean()
        else:
            diff = np.log(close).diff().dropna()
            broken = diff.iloc[:15].sum() < 0 and diff.iloc[-5:].sum() < 0
        if broken:
            events.add((kind, entry, day, due, code))
            yield day, due, []
            break


def buffer_or_merge(day, cash, positions, prices, target, fees, bps, *, kind, events):
    target = dict(target)
    if len(target) >= 2:
        equity = cash + sum(n * prices[c] for c, n in positions.items())
        if kind == 'merge2500':
            ranked = sorted(target, key=target.get, reverse=True)
            for idx in range(len(ranked) - 1, 0, -1):
                code = ranked[idx]
                if equity * target[code] < 2500:
                    target[ranked[idx-1]] += target.pop(code)
                    events.add((kind, day, code))
        else:
            for code in positions.keys() & target.keys():
                price = prices[code]
                current_value = positions[code] * price
                target_lots = int(equity * target[code] / price / 100 + 1e-10) * 100
                difference = abs(target_lots - positions[code]) * price
                if target_lots > 0 and difference > 0 and (
                    abs(target[code] - current_value / equity) < .05 or difference < 1500
                ):
                    target[code] = current_value / equity
                    events.add((kind, day, code))
    return (rebalance_with_slippage(cash,positions,prices,target,fees,bps) if bps
            else rebalance(cash,positions,prices,target,fees))


def money_execution(day, cash, positions, prices, targets, fees, bps):
    # Same share sizing and buy priority as the baseline, with only 511880's commission set to zero.
    return rebalance_with_slippage(cash,positions,prices,targets,fees,bps,free_codes={MONEY})


def monthly_attribution():
    data = pd.read_csv(S003/'账户指标.csv')
    rows, influence = [], []
    for cap in CAPITALS:
        for window in ('2020起', '2026六月起'):
            sample = data.query('window==@window and capital==@cap and slippage_bps==0')
            navs = {}
            for rule in ARM[:3]:
                source = sample.loc[sample.strategy.eq(rule),'source'].item()
                nav = pd.read_parquet(ROOT / source / 'daily_nav.parquet')
                values = nav.groupby(nav.date.dt.to_period('M')).value.last()
                navs[rule] = values / values.shift(fill_value=cap)
            for control in ARM[:2]:
                diff = np.log(navs[ARM[2]] / navs[control])
                # Exclude the still-open December from closed-month sensitivity.
                diff = diff.iloc[:-1]
                for month, value in diff.items():
                    rows.append(dict(capital=cap, window=window, control=control, month=str(month),
                                     log_increment=value, growth_without_month=np.expm1(diff.sum()-value)))
                for key, month in [('best', diff.idxmax()), ('june', pd.Period('2026-06',freq='M'))]:
                    influence.append(dict(capital=cap, window=window, control=control, deletion=key,
                                          removed_month=str(month), full=np.expm1(diff.sum()),
                                          after=np.expm1(diff.drop(index=month).sum())))
    save(pd.DataFrame(rows), 'S003逐月剔除_路径归因.csv')
    save(pd.DataFrame(influence), 'S003剔除关键月_路径归因.csv')


def run(*, june_only=False):
    OUT.mkdir(exist_ok=True)
    breadth_diagnostics()
    monthly_attribution()
    print('breadth and attribution done', flush=True)
    store, panel, gold, calendar, latest = load_data()
    fields = ['date','ts_code','adj_close','adj_factor','close','vol','amount']
    old_money = pd.read_parquet(store / 'daily' / f'{MONEY}.parquet', columns=fields)
    updates = [pd.read_parquet(path,columns=fields).query('ts_code==@MONEY')
               for path in sorted((ROOT/'data/etf_daily_updates').glob('*_prices.parquet'))]
    panel = pd.concat([old_money, *updates, panel], ignore_index=True)
    panel = panel.drop_duplicates(['date','ts_code'],keep='last')
    series = {code:q.set_index('date').sort_index()
              for code,q in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    money_quotes = panel[panel.ts_code.eq(MONEY)].set_index('date').sort_index()
    available = calendar.intersection(pd.DatetimeIndex(panel.date.unique()))
    assert money_quotes.reindex(available[(available >= pd.Timestamp('2019-12-01')) &
                                         (available <= latest)]).close.gt(0).all()

    def park(target,p,g):
        base = candidate_target(target,p,g)
        d = pd.Timestamp(target['signal_date'])
        entry = calendar[calendar > d][0]
        rest = calendar[(calendar >= entry) & (calendar.to_period('M') == entry.to_period('M'))]
        if base['branch'] == 'cash' and len(rest) > 3:
            return {**base,'branch':'money_etf_research','targets':[dict(code=MONEY,target_weight=1.)]}
        return base

    def relative(target,p,g, kind):
        stamp = pd.Timestamp(target['signal_date'])
        if kind == 'binomial90':
            n = target['representatives']
            high = binom.sf(round(n*target['breadth'])-1,n,.5) <= .10
        else:
            # This early sample must match the live-account pool for a tradeable rank.
            past = {d:r['breadth'] for d,r in signals.items() if d < stamp and
                    d >= stamp - pd.DateOffset(months=36)}
            if len(past) < 12:
                return candidate_target(target,p,g)
            values = np.fromiter(past.values(),dtype=float)
            now = target['breadth']
            high = (np.mean(values < now) + .5*np.mean(values == now)) >= .70
        return breadth_live(target,p,g,high)

    events, exits, signals = set(), set(), {}
    versions = {'base':{}, 'top2':dict(target_transform=partial(mapped,weights=(.6,.4))),
                'top3':dict(target_transform=partial(mapped,weights=(.5,.3,.2))),
                'merge2500':dict(research_monthly_execution=partial(buffer_or_merge,kind='merge2500',events=events)),
                'buffer':dict(research_monthly_execution=partial(buffer_or_merge,kind='buffer',events=events)),
                'gold_ma20':dict(additional_plans=partial(gold_exit,kind='gold_ma20',series=series,events=exits)),
                'gold_double':dict(additional_plans=partial(gold_exit,kind='gold_double',series=series,events=exits)),
                'cash_money_fee':dict(target_transform=park),
                'cash_money_free':dict(target_transform=park,research_monthly_execution=money_execution),
                'binomial90':dict(target_transform=partial(relative,kind='binomial90')),
                'rank70':dict(target_transform=partial(relative,kind='rank70'))}
    windows = {'long':pd.Timestamp('2020-01-01'),
               **{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},
               'june':pd.Timestamp('2026-06-01')}
    if june_only:
        first = windows['june']
        ensure(panel,latest,gold=gold,calendar=calendar,capital=10000,
               start=first-pd.DateOffset(months=36),signals=signals,
               research_output=OUT/'ledgers'/'rank_warmup')
        windows = {'june':first}
    suffix = '_六月续跑' if june_only else ''
    # First warm the fixed calendar signals, then reuse them across variants and periods.
    records, balances = [], []
    for label,start in windows.items():
        for rule,options in versions.items():
            for bps in ((0,10) if label in ('long','june') else (0,)):
                for cap in CAPITALS:
                    directory = OUT/'ledgers'/f'{label}_{rule}_{cap}_{bps}'
                    stats = ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                   signals=signals,research_output=directory,slippage_bps=bps,**options)
                    row, nav = performance_files(label,start,cap,rule,1,stats,directory)
                    funds = nav.cash / nav.value
                    h = pd.read_parquet(directory/'holdings.parquet')
                    equity_days = h.loc[~h.code.isin(list(gold.index)+[MONEY]),'entry'].unique() if len(h) else []
                    trades = pd.read_parquet(directory/'trades.parquet')
                    money_trades = trades[trades.code.eq(MONEY)] if len(trades) else trades
                    records.append(dict(row,bps=bps,mean_cash_on_industry_entry=funds.reindex(equity_days).mean(),
                                        money_orders=len(money_trades),source=str(directory.relative_to(ROOT))))
                    if label=='june' and not bps:
                        balances.extend(dict(rule=rule,capital=cap,month=str(period),balance=value)
                            for period,value in nav.value.groupby(nav.index.to_period('M')).last().items())
            print(label,rule,flush=True)
            save(pd.DataFrame(records),f'双本金账户{suffix}.csv')
    save(pd.DataFrame(balances),'六月月末资金.csv')
    save(pd.DataFrame(sorted(events),columns=['rule','date','code']),f'执行过滤事件{suffix}.csv')
    save(pd.DataFrame(sorted(exits),columns=['rule','entry','signal','exit','code']),f'黄金退出事件{suffix}.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(june_only='--june-only' in sys.argv)
