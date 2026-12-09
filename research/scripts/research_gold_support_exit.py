"""Measure gold holding paths and test one fixed pre-entry support exit."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_s003_dividend_diversification import load_data, performance_files
from research_current_gold_defense import ROOT, ensure, plt
from etf_review_candidate import candidate_target


OUT = ROOT / 'research/results/research_gold_support_exit_results'
BASE, EXIT = '月度黄金原版', '跌破事前低点退出'


def support_schedule(close, volume, dates):
    decisions = {}
    paths = []

    def schedule(target, data, calendar, entry, latest):
        if target['branch'] != 'gold':
            return []
        if entry in decisions:
            return decisions[entry]
        code = target['targets'][0]['code']
        signal = pd.Timestamp(target['signal_date'])
        price = close[code]
        history = price.loc[:signal].tail(20)
        month = dates[(dates >= entry) & (dates.to_period('M') == entry.to_period('M'))]
        path = price.reindex(month)
        if len(history) != 20 or not history.gt(0).all() or not path.gt(0).all():
            raise ValueError(f'{code} {entry.date()} 黄金支撑检验行情不完整')
        low = float(history.min())
        breaches = month[path.lt(low)]
        breach = breaches[0] if len(breaches) else pd.NaT
        execution = pd.NaT
        if len(breaches):
            # Stay with the original month-end allocation when the next session
            # already belongs to the following month's normal rebalance.
            after = month[month > breach]
            if len(after):
                execution = after[0]
                if not volume.at[execution, code] > 0:
                    raise ValueError(f'{code} {execution.date()} 黄金退出不可成交')
        end = dates[dates.searchsorted(month[-1], side='right'):]
        end = end[0] if len(end) else month[-1]
        drawdown = path / path.cummax() - 1
        finish = price.at[execution] if pd.notna(execution) else price.at[end]
        paths.append(dict(signal=signal, entry=entry, code=code, support=low, signal_close=history.iloc[-1],
                          entry_close=path.iloc[0], breach=breach, execution=execution, end=end,
                          reference_end_complete=end>month[-1],
                          intramonth_low_date=path.idxmin(), max_drawdown_date=drawdown.idxmin(),
                          max_hold_loss=path.min()/path.iloc[0]-1,
                          max_drawdown=drawdown.min(), fifth_close_return=path.iloc[4]/path.iloc[0]-1 if len(path)>=5 else np.nan,
                          base_gross=price.at[end]/path.iloc[0]-1, exit_gross=finish/path.iloc[0]-1))
        decisions[entry] = [(breach, execution, [])] if pd.notna(execution) else []
        return decisions[entry]

    return schedule, paths


def main():
    OUT.mkdir(exist_ok=True)
    _, panel, catalog, calendar, latest = load_data()
    gold_quotes = panel[panel.ts_code.isin(catalog.index)]
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    close = gold_quotes.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    volume = gold_quotes.pivot(index='date',columns='ts_code',values='vol').reindex(dates)
    schedule, paths = support_schedule(close, volume, dates)
    targets, signals = {}, {}

    def target_for_month(original, prices, gold):
        signal = original['signal_date']
        if signal not in targets:
            targets[signal] = candidate_target(original, prices, gold)
        return targets[signal]

    windows = {'2020起': pd.Timestamp('2020-01-01'),
               **{f'近{years}年': latest-pd.DateOffset(years=years) for years in (5,3,1)},
               '2026六月起': pd.Timestamp('2026-06-01')}
    results, paths_nav = [], {}
    for label, start in windows.items():
        for multiplier in ((1,2) if label=='2020起' else (1,)):
            for key, plan in ((BASE,None),(EXIT,schedule)):
                for capital in (10000,100000):
                    folder = OUT/f'{label}_{multiplier}_{key}_{capital}'
                    cached = ROOT/'research/results/research_s003_dividend_diversification_results'/f'{label}_{multiplier}_黄金防守_{capital}'
                    if key==BASE and cached.is_dir():
                        previous = json.loads((cached/'summary.json').read_text(encoding='utf8'))
                        if previous['end']==str(latest.date()) and previous['requested_start']==str(start.date()):
                            folder = cached
                    stats = (json.loads((folder/'summary.json').read_text(encoding='utf8')) if folder==cached else
                             ensure(panel,latest,gold=catalog,calendar=calendar,capital=capital,start=start,
                                    signals=signals,research_output=folder,target_transform=target_for_month,
                                    additional_plans=plan,commission_multiplier=multiplier))
                    row, nav = performance_files(label,start,capital,key,multiplier,stats,folder)
                    results.append(row)
                    if label=='2020起' and multiplier==1:
                        paths_nav[capital,key]=nav.value
                    print(label,multiplier,key,capital,f"{stats['net_return']:+.2%}",flush=True)

    stats = pd.DataFrame(results)
    stats.to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    path_file = OUT/'黄金持仓路径.csv'
    if paths:
        events = pd.DataFrame(paths).sort_values('entry')
        events['gross_change'] = events.exit_gross-events.base_gross
        events.to_csv(path_file,index=False,encoding='utf-8-sig')
    else:
        events = pd.read_csv(path_file,parse_dates=['entry','breach','execution'])
    daily_codes = gold_quotes.ts_code.nunique()
    eligible_counts = []
    for item in events.itertuples():
        alive_with_quotes = []
        for code, row in catalog.iterrows():
            listed = pd.to_datetime(str(row.list_date),errors='coerce')
            ended = pd.to_datetime(str(row.delist_date),errors='coerce')
            if code in close.columns and listed<=pd.Timestamp(item.signal) and (
                pd.isna(ended) or ended>pd.Timestamp(item.signal)
            ):
                window = close[code].loc[:item.signal].tail(61)
                recent_vol = volume[code].loc[:item.signal].tail(20)
                if len(window)==61 and window.iloc[[0,40,60]].gt(0).all() and recent_vol.gt(0).all():
                    alive_with_quotes.append(code)
        eligible_counts.append(dict(signal=item.signal,eligible=len(alive_with_quotes),codes='|'.join(alive_with_quotes)))
    pd.DataFrame(eligible_counts).to_csv(OUT/'黄金ETF逐期覆盖.csv',index=False,encoding='utf-8-sig')
    print('coverage',len(catalog),daily_codes,len(events),events.code.nunique(),flush=True)
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for col, capital in enumerate((10000,100000)):
        for key, title in ((BASE,'Monthly'),(EXIT,'Break of pre-entry low')):
            nav = paths_nav[capital,key]
            axes[0,col].plot(nav,label=title)
            axes[1,col].plot((nav/nav.cummax().clip(lower=capital)-1)*100,label=title)
        axes[0,col].set_title(f'CNY {capital:,} | Net value')
        axes[1,col].set_title('Drawdown (%)')
        axes[0,col].legend(frameon=False)
    fig.savefig(OUT/'净值和回撤.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
