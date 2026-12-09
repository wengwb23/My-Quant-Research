"""Matched actual early sales vs holding the same ETF until monthly rebalance."""
import numpy as np
import pandas as pd
from research_fast_slow_A import OUT, STORE, PREV, BASE, EXIT, END


def main():
    trades = pd.read_parquet(OUT/'trades.parquet')
    sales = trades[trades.rule.eq(EXIT)&trades.account.eq('可得起点连续')&
                   trades.fee_case.eq('标准费用')&trades.early_exit.eq(True)].copy()
    actions = pd.read_csv(OUT/'weekly_actions.csv', parse_dates=['monthly_entry','signal','entry'])
    actions = actions[actions.rule.eq(EXIT)]
    sales = sales.merge(actions.drop(columns=['rule','weight']), left_on=['pool','date','code'],
                        right_on=['pool','entry','code'], validate='many_to_one', how='left')
    assert sales.signal.notna().all() and sales.signal.lt(sales.date).all()
    targets = pd.read_parquet(PREV/'targets.parquet')
    targets = targets[targets.rule.eq(BASE)]
    price = {}
    records = []
    for row in sales.itertuples():
        later = targets.loc[targets.pool.eq(row.pool)&targets.entry.gt(row.monthly_entry),'entry']
        stop = later.min()
        rec = row._asdict()
        rec.update(next_month=stop,year=row.date.year,status='censored')
        if pd.notna(stop) and stop<=END:
            if row.code not in price:
                price[row.code]=pd.read_parquet(STORE/f'daily/{row.code}.parquet').set_index('date').sort_index().adj_close
            path=price[row.code].loc[row.date:stop]
            if row.date in path.index and stop in path.index and path.notna().all():
                path=path/path.loc[row.date]-1
                gross=float(path.loc[stop])
                # Fee-adjusted comparison if the counterfactual also sells at the next rebalance.
                # Dividend-adjusted equivalent sale value is a proxy, not a second cash ledger.
                hold_value=row.amount*(1+gross)
                gain=row.amount-row.fee-(hold_value-max(5.,hold_value*.0005))
                rec.update(status='complete',hold_return=gross,hold_best=float(path.max()),
                           hold_worst=float(path.min()),early_exit_advantage_cny=gain,
                           early_exit_advantage=gain/row.amount)
            else:
                rec['status']='missing_quote'
        records.append(rec)
    events=pd.DataFrame(records)
    events.to_csv(OUT/'matched_exit_events.csv',index=False)
    complete=events[events.status.eq('complete')]
    keys=['pool','capital','year']
    summary=complete.groupby(keys).agg(exits=('code','size'),
        successful_exits=('early_exit_advantage',lambda s:s.gt(0).sum()),
        mean_hold_return=('hold_return','mean'),
        isolated_cny=('early_exit_advantage_cny','sum'),
        median_hold_upside=('hold_best','median'),
        median_hold_downside=('hold_worst','median')).reset_index()
    summary.to_csv(OUT/'matched_exit_years.csv',index=False)
    print(events.groupby(['pool','capital','status']).size().to_string())


if __name__=='__main__':
    main()
