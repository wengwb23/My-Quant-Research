"""Build the frozen dividend extension for the two-strategy dashboard backtests."""
from pathlib import Path
import pandas as pd

from etf_dividend_shadow import exposure, read_snapshot
from etf_review_candidate import candidate_target


def dividend_backtest_inputs(root: Path, base, latest, *, fetch_day=None):
    source = (root/'research/results/research_s002_dividend_attribution_results'
              /'红利时机与选品.csv')
    history = pd.read_csv(source, parse_dates=['signal']).dropna(subset=['chosen'])
    selections = {row.signal: row.leader for row in history.itertuples() if row.signal < latest}
    frozen = {}
    for path in sorted((root/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snapshot = read_snapshot(path)
        date = pd.Timestamp(snapshot['signal_date'])
        if date >= latest or snapshot['regime'] != 'cash':
            continue
        track = snapshot['tracks']['V1']['B']
        if track != 'CASH':
            selections[date] = track['code']
            frozen[date] = track

    codes = set(selections.values())
    store = root/'data/etf_full_history_2010/daily'
    cache = root/'data/etf_daily_updates'
    fields = ['date','ts_code','close','adj_factor','adj_close','vol','amount']
    files = [store/f'{code}.parquet' for code in sorted(codes)]
    for folder in ('expanded_cash','dividend_shadow_quotes'):
        files.extend(sorted((cache/folder).glob('*.parquet')))
    red = pd.concat([pd.read_parquet(file,columns=fields).loc[lambda x:x.ts_code.isin(codes)]
                     for file in files],ignore_index=True)
    red = red[red.date.isin(base.date)].drop_duplicates(['date','ts_code'],keep='last')
    panel = pd.concat([red,base],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    if fetch_day is not None:
        sessions = pd.DatetimeIndex(base.date.unique()).sort_values()
        required = set()
        for signal, code in selections.items():
            after_signal = sessions[(sessions > signal) & (sessions <= latest)]
            if len(after_signal):
                entry_month = after_signal[0].to_period('M')
                following = after_signal[after_signal.to_period('M') > entry_month]
                stop = following[0] if len(following) else latest
                required.update((day, code) for day in after_signal[after_signal <= stop])
        valid = panel.loc[panel.ts_code.isin(codes) & panel.close.gt(0) &
                          panel.adj_close.gt(0), ['date', 'ts_code']]
        missing = pd.DataFrame(sorted(required - set(valid.itertuples(index=False, name=None))),
                               columns=['date', 'ts_code'])
        supplements = []
        for day, group in missing.groupby('date'):
            expected = set(group.ts_code)
            official = fetch_day(day)
            verified = official.loc[official.date.eq(day) & official.ts_code.isin(expected) &
                                    official.close.gt(0) & official.adj_close.gt(0), fields]
            if verified.ts_code.duplicated().any() or set(verified.ts_code) != expected:
                absent = expected - set(verified.ts_code)
                raise ValueError(f'{day.date()} 红利接力原始收盘价或复权行情未齐：{", ".join(sorted(absent or expected))}')
            supplements.append(verified)
        if supplements:
            panel = pd.concat([panel, *supplements], ignore_index=True).drop_duplicates(
                ['date', 'ts_code'], keep='last')
    pricing = panel[panel.ts_code.isin(codes|{'510300.SH','510500.SH'})].pivot(
        index='date',columns='ts_code',values='adj_close').sort_index()
    target_by_date = {}
    for date,code in selections.items():
        parameters = frozen[date] if date in frozen else exposure(pricing.loc[:date].tail(253),code)
        target_by_date[date] = {**parameters,'code':code,'target_weight':1.}

    def transform(original, prices, gold):
        target = candidate_target(original,prices,gold)
        date = pd.Timestamp(original['signal_date'])
        row = target_by_date.get(date)
        if row is None:
            return target
        if target['branch'] != 'cash':
            raise ValueError(f'{date.date()} 红利接力信号与现金状态不一致')
        return {**target,'branch':'dividend_research','targets':[row],
                'research_weekly_exit':row['weekly_exit_ready']}

    return panel, transform
