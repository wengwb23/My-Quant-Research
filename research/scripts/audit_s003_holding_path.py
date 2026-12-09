"""Attribute existing S003 holding paths without simulating a new rule."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ROOT, plt
from research_s003_product_attribution import PROXIES, market_inputs, pools_and_calendar


RESULTS = ROOT / 'research/results'
OUT = RESULTS / 'research_s003_holding_path_results'


def path_components(adj, row, dates):
    marks = adj.loc[list(dates), [row['code'], *PROXIES]]
    if not marks.gt(0).all().all():
        raise ValueError(f"Missing attribution mark for {row['code']} on {dates}")
    log_returns = np.log(marks).diff().iloc[1:]
    market = row['beta_market'] * log_returns[PROXIES[0]]
    size = row['beta_size'] * (log_returns[PROXIES[1]] - log_returns[PROXIES[0]])
    return dict(zip(('entry_week', 'later', 'after_exit'), zip(
        log_returns[row['code']], market, size, log_returns[row['code']] - market - size, strict=True),
        strict=True))


def early_week_comparison(peers):
    valid = peers[peers.valid]
    medians = valid[~valid.leader].groupby('signal')[['early', 'later']].median()
    leader = valid[valid.leader].set_index('signal').join(medians, rsuffix='_peers', how='inner')
    groups = {
        '触发月龙头': (leader[leader.original], 'early', 'later'),
        '触发月同池代表中位数': (leader[leader.original], 'early_peers', 'later_peers'),
        '未触发现金月龙头': (leader[~leader.original], 'early', 'later'),
    }
    output = []
    for label, (periods, early, later) in groups.items():
        for window, sample in [('全部', periods), ('截至2025年', periods[periods.entry.dt.year < 2026]),
                               ('2026年', periods[periods.entry.dt.year == 2026])]:
            falling = sample[early] < 0
            left = sample.loc[falling, later]
            right = sample.loc[~falling, later]
            difference = right.mean() - left.mean()
            leave_one = [
                b.mean() - a.mean()
                for date in sample.index
                if len(a := left.drop(date, errors='ignore')) and len(b := right.drop(date, errors='ignore'))
            ]
            output.append(dict(group=label, window=window, negative_weeks=len(left), other_weeks=len(right),
                               negative_later_mean=left.mean(), other_later_mean=right.mean(),
                               difference=difference, omit_one_min=min(leave_one, default=np.nan),
                               omit_one_max=max(leave_one, default=np.nan)))
    return pd.DataFrame(output)


def main():
    OUT.mkdir(exist_ok=True)
    panel, gold, calendar, latest, adj, audit = market_inputs()
    pools, _ = pools_and_calendar()
    _, original = dividend_backtest_inputs(ROOT, panel, latest)
    full_calendar = adj.index.union(calendar).sort_values()
    episodes, peers, pending = [], [], []
    for signal, event in audit.iterrows():
        entry = full_calendar[full_calendar.searchsorted(signal, side='right')]
        stop = next((day for day in full_calendar[full_calendar > entry]
                     if day.to_period('M') != entry.to_period('M')), pd.Timestamp.max)
        checks = [day for day, following in zip(full_calendar[:-1], full_calendar[1:], strict=True)
                  if entry <= day < following < stop and following.to_period('W') != day.to_period('W')]
        if not checks:
            raise ValueError(f'{signal.date()} has no in-month weekly checkpoint')
        check = checks[0]
        target = original({'signal_date': signal, 'branch': 'low_volatility'}, panel, gold)
        if (target['branch'] == 'dividend_research') != event.original:
            raise ValueError(f'{signal.date()} inconsistent original signal')
        if stop <= latest:
            for code in pools[signal]:
                marks = adj.loc[[entry, check, stop], code]
                valid = marks.gt(0).all() and check > entry
                returns = np.log(marks).diff().iloc[1:] if valid else [np.nan, np.nan]
                early, later = returns
                peers.append(dict(signal=signal, original=event.original, code=code,
                                  leader=code == event.leader, entry=entry, check=check, stop=stop,
                                  valid=valid, early=early, later=later))
        if not event.original:
            continue
        row = target['targets'][0]
        assert row['code'] == event.leader
        exits = weekly_exits(target, adj, full_calendar, entry, stop, latest)
        end = min([stop, *exits])
        if end > latest:
            pending.append(dict(signal=signal, entry=entry, first_check=check,
                                scheduled_month_end=stop if stop != pd.Timestamp.max else pd.NaT,
                                code=row['code'], last_mark=latest,
                                gross_to_date=adj.at[latest, row['code']] / adj.at[entry, row['code']] - 1))
            continue
        assert entry <= check < end <= stop
        record = dict(signal=signal, code=row['code'], entry=entry, check=check, end=end,
                      stop=stop, weekly_exit=end < stop, full_followup=stop <= latest)
        dates = [entry, check, end, min(stop, latest)]
        parts = path_components(adj, row, dates)
        for stage, values in parts.items():
            for metric, value in zip(('etf', 'market', 'size', 'residual'), values, strict=True):
                record[f'{stage}_{metric}'] = value if stage != 'after_exit' or stop <= latest else np.nan
        record['hold_etf'] = record['entry_week_etf'] + record['later_etf']
        record['gross'] = np.expm1(record['hold_etf'])
        episodes.append(record)
    t = pd.DataFrame(episodes)
    p = pd.DataFrame(peers)
    open_positions = pd.DataFrame(pending)
    for file, data in [('原持有期拆解', t), ('现金月去重基准固定窗口', p), ('未完成持有期', open_positions)]:
        data.to_csv(OUT/f'{file}.csv', index=False, encoding='utf-8-sig')
    comparison = early_week_comparison(p)
    comparison.to_csv(OUT/'首周方向检验.csv', index=False, encoding='utf-8-sig')
    print(comparison.round(5).to_string(index=False))
    print(t[['signal', 'code', 'entry', 'check', 'end', 'stop', 'gross',
             'entry_week_etf', 'later_etf', 'after_exit_etf']].round(5).to_string(index=False))
    print('Matched pool:', p.groupby('original').agg(months=('signal', 'nunique'), products=('code', 'nunique'),
                                                    quotes=('valid', 'size'), valid=('valid', 'sum')))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout='constrained')
    pos = np.arange(len(t))
    axes[0].bar(pos-.18, 100*t.entry_week_etf, width=.36, label='Entry close to first weekly check')
    axes[0].bar(pos+.18, 100*t.later_etf, width=.36, label='First check to rule exit close')
    axes[0].set_xticks(pos, t.entry.dt.strftime('%Y-%m'), rotation=50)
    axes[0].set_ylabel('Log return (%)')
    axes[0].legend(frameon=False)
    stopped = t[t.weekly_exit & t.full_followup]
    axes[1].bar(stopped.end.dt.strftime('%Y-%m-%d'), 100*stopped.after_exit_etf, color='#497569')
    axes[1].tick_params(axis='x', labelrotation=35)
    axes[1].set_ylabel('Log return (%)')
    axes[1].set_title('Price change after weekly exit through next monthly rebalance')
    for ax in axes:
        ax.axhline(0, color='#555555', linewidth=.7)
        ax.grid(axis='y', alpha=.15)
    fig.savefig(OUT/'持有路径分解.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
