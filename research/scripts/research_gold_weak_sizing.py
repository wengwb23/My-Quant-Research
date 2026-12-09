"""Compare fixed position responses to the first short-only gold trend failure."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import candidate_target


OUT = ROOT / 'research/results/research_gold_weak_sizing_results'
OLD = ROOT / 'research/results/research_s003_dividend_diversification_results'
MARCH = pd.Period('2026-03', freq='M')
FULL, HALF, ZERO = '原仓位', '降至半仓', '清仓'


def gold_events(panel, catalog, dates):
    quotes = panel[panel.ts_code.isin(catalog.index)]
    close = quotes.pivot(index='date', columns='ts_code', values='adj_close').reindex(dates)
    liquid = quotes.pivot(index='date', columns='ts_code', values='vol').reindex(dates).gt(0)
    short = close.pct_change(20, fill_method=None)
    long = close.pct_change(60, fill_method=None)
    events = {}

    def inspect(target, entry):
        if entry in events:
            return events[entry]
        code = target['targets'][0]['code']
        month = dates[(dates >= entry) & (dates.to_period('M') == entry.to_period('M'))]
        prices = close.loc[month, code]
        r20 = short.loc[month, code]
        r60 = long.loc[month, code]
        if not prices.gt(0).all() or r20.isna().any() or r60.isna().any():
            raise ValueError(f'{code} {entry.date()} 黄金信号或持有期价格不完整')
        status = '短趋势未转弱'
        check = execution = pd.NaT
        weakness = r20[r20.le(0)]
        if len(weakness):
            check = weakness.index[0]
            after = month[month > check]
            if r60.at[check] <= 0:
                status = '首次转弱时长窗亦非正'
            elif not len(after):
                status = '未有可用于月内成交的下一交易日'
            else:
                execution = after[0]
                if not liquid.at[execution, code]:
                    raise ValueError(f'{code} {execution.date()} 需要核对成交量')
                status = '触发'
        next_index = dates.searchsorted(month[-1], side='right')
        end = dates[next_index] if next_index < len(dates) else month[-1]
        buy = float(prices.iloc[0])
        full_gross = close.at[end, code]/buy-1
        zero_gross = close.at[execution, code]/buy-1 if pd.notna(execution) else full_gross
        row = dict(entry=entry, signal=target['signal_date'], code=code, check=check, execution=execution,
                   end=end, status=status, short_at_check=r20.at[check] if pd.notna(check) else np.nan,
                   long_at_check=r60.at[check] if pd.notna(check) else np.nan,
                   base_gross=full_gross, exit_gross=zero_gross, gross_delta=zero_gross-full_gross)
        events[entry] = row
        return row

    return inspect, events, quotes.ts_code.nunique()


def make_schedule(inspect, start, weight, skip_march):
    def schedule(target, data, calendar, entry, latest):
        # An independent window owns no gold until its first monthly entry.
        if target['branch'] != 'gold' or entry < start:
            return []
        event = inspect(target, entry)
        if pd.isna(event['execution']) or (skip_march and entry.to_period('M') == MARCH):
            return []
        rows = [{'code': event['code'], 'target_weight': weight}] if weight else []
        return [(event['check'], event['execution'], rows)]
    return schedule


def main():
    OUT.mkdir(exist_ok=True)
    _, base, catalog, calendar, latest = load_data()
    prices, s003 = dividend_backtest_inputs(ROOT, base, latest)
    dates = pd.DatetimeIndex(sorted(base.date.unique()))
    inspect, events, gold_count = gold_events(base, catalog, dates)
    common_signals, targets = {}, {}

    def model(name, rule):
        def transform(target, panel, gold):
            key = (name, target['signal_date'])
            if key not in targets:
                targets[key] = rule(target, panel, gold)
            return targets[key]
        return transform

    roles = [('黄金防守', model('黄金防守', candidate_target)),
             ('红利接力', model('红利接力', s003))]
    windows = {'2020起': pd.Timestamp('2020-01-01'),
               **{f'近{years}年': latest-pd.DateOffset(years=years) for years in (5,3,1)},
               '2026年初': pd.Timestamp('2026-01-01'), '2026六月起': pd.Timestamp('2026-06-01')}
    results, navs, years, june = [], {}, [], []
    for name, transform in roles:
        # Both strategies share this branch. The second strategy is a
        # portfolio-level cross-check over the long and 2026 account paths.
        periods = windows if name == '黄金防守' else ('2020起', '2026年初', '2026六月起')
        for window in periods:
            start = windows[window]
            specs = [(FULL, None, False, 1), (HALF, .5, False, 1), (ZERO, 0., False, 1)]
            if window in ('2020起', '2026年初'):
                specs.extend([(HALF, .5, True, 1), (ZERO, 0., True, 1)])
            if window == '2020起':
                specs.extend([(FULL, None, False, 2), (HALF, .5, False, 2), (ZERO, 0., False, 2)])
            for label, weight, skip, multiplier in specs:
                plan = make_schedule(inspect,start,weight,skip) if weight is not None else None
                for capital in (10000,100000):
                    suffix = '_保留三月' if skip else ''
                    folder = OUT/f'{name}_{window}_{multiplier}_{label}{suffix}_{capital}'
                    cached = OLD/f'{window}_{multiplier}_{name}_{capital}'
                    if window == '2026年初' and multiplier == 1:
                        key = 'candidate' if name=='黄金防守' else 'dividend'
                        cached = ROOT/'etf_personal_backtest_results'/f'20260101_{key}_{capital}'
                    if weight is None and (cached/'summary.json').is_file():
                        prior = json.loads((cached/'summary.json').read_text(encoding='utf8'))
                        if prior['requested_start']==str(start.date()) and prior['end']==str(latest.date()):
                            folder = cached
                    if folder == cached:
                        stats = json.loads((folder/'summary.json').read_text(encoding='utf8'))
                    else:
                        stats = ensure(prices,latest,gold=catalog,calendar=calendar,capital=capital,start=start,
                                       signals=common_signals,research_output=folder,target_transform=transform,
                                       additional_plans=plan,commission_multiplier=multiplier)
                    row, nav = performance_files(window,start,capital,label,multiplier,stats,folder)
                    results.append(dict(row,portfolio=name,keep_march=skip,source=str(folder.relative_to(ROOT))))
                    if window == '2020起' and multiplier == 1 and not skip:
                        years_end = nav.value.groupby(nav.index.year).last()
                        for year, net in (years_end/years_end.shift(fill_value=capital)-1).items():
                            years.append(dict(portfolio=name,capital=capital,rule=label,year=year,net=net))
                        navs[name,capital,label] = nav.value
                    if window == '2026六月起':
                        navs[name,capital,label,'六月'] = nav.value
                        for month, balance in nav.value.groupby(nav.index.to_period('M')).last().items():
                            june.append(dict(portfolio=name,capital=capital,rule=label,month=str(month),balance=balance))
                    print(name,window,label,suffix,multiplier,capital,f"{stats['net_return']:+.2%}",flush=True)
    pd.DataFrame(results).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(years).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(june).to_csv(OUT/'六月起资金.csv',index=False,encoding='utf-8-sig')
    event_path=OUT/'黄金短窗转弱事件.csv'
    if events:
        pd.DataFrame(events.values()).sort_values('entry').to_csv(event_path,index=False,encoding='utf-8-sig')
    print('coverage',base.ts_code.nunique(),prices.ts_code.nunique(),len(catalog),gold_count,latest.date(),flush=True)
    for name, title in (('黄金防守','Gold Defense'),('红利接力','Dividend Relay')):
        fig, axes = plt.subplots(3,2,figsize=(12,9),layout='constrained')
        for col, capital in enumerate((10000,100000)):
            for key, legend in ((FULL,'Hold'),(HALF,'Reduce to half'),(ZERO,'Exit')):
                nav = navs[name,capital,key]
                axes[0,col].plot(nav,label=legend)
                axes[1,col].plot((nav/nav.cummax().clip(lower=capital)-1)*100,label=legend)
                axes[2,col].plot(navs[name,capital,key,'六月'],label=legend)
            axes[0,col].set_title(f'{title} | CNY {capital:,}')
            axes[0,col].legend(frameon=False)
            axes[1,col].set_title('Drawdown (%)')
            axes[2,col].set_title('From June 2026, cash start')
        fig.savefig(OUT/f'{name}净值与回撤.png',dpi=140)
        plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
