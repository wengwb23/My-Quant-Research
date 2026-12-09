"""Exit-only must not rebalance surviving shares or buy back before monthly instructions."""
import pandas as pd
from review_strategy_2026 import ledger

def main():
    days=pd.DatetimeIndex(['2026-01-05','2026-01-12','2026-01-19']);prices={'A':pd.DataFrame({'close':[1.,.9,1.]},index=days),'B':pd.DataFrame({'close':[1.,1.1,1.]},index=days)};div=pd.DataFrame(columns=['ts_code','ex_date','pay_date','div_cash']);targets=pd.DataFrame([dict(entry=days[0],code=c,weight=.5) for c in prices]);exits={days[1]:{'A'}}
    nav,trades,_,pos=ledger(prices,targets,days,div,early_exits=exits);initial=pos[pos.date.eq(days[0])].set_index('code').shares;middle=pos[pos.date.eq(days[1])].set_index('code').shares;last=pos[pos.date.eq(days[2])].set_index('code').shares
    assert 'A' not in middle and 'A' not in last and middle['B']==last['B']==initial['B'];assert trades[trades.date.eq(days[1])].side.eq('sell').all();assert nav.cash.iloc[1]==nav.cash.iloc[2] and nav.cash.iloc[1]>nav.cash.iloc[0]
    targets=pd.concat([targets,targets.assign(entry=days[2])],ignore_index=True);_,trades,_,pos=ledger(prices,targets,days,div,early_exits=exits);assert pos[pos.date.eq(days[2])&pos.code.eq('A')].shares.iloc[0]>0;assert trades[trades.early_exit].side.eq('sell').all()
    print('PASS: sell-only, surviving quantities unchanged, cash waits, monthly rebuy allowed')

if __name__=='__main__':main()
