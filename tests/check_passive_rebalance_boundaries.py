"""Execution safeguards on synthetic two-asset accounts, not forecast-fit tests."""
import pandas as pd
from review_strategy_2026 import ledger

def main():
    days=pd.DatetimeIndex(['2026-01-05','2026-02-02']);div=pd.DataFrame(columns=['ts_code','ex_date','pay_date','div_cash'])
    prices={'A':pd.DataFrame({'close':[1.,1.]},index=days),'B':pd.DataFrame({'close':[1.,.8]},index=days)}
    targets=pd.DataFrame([dict(entry=d,code=c,weight=.5) for d in days for c in prices]);skips=[]
    _,trades,_,_=ledger(prices,targets,days,div,passive_band=500,skips=skips)
    assert not skips and (trades.date.eq(days[1])&trades.code.eq('A')&trades.shares.eq(-500)).any(),'Exactly500must execute'
    prices['A']['close']=[1.,1.1];prices['B']['close']=[1.,1.];skips=[]
    ledger(prices,targets,days,div,passive_band=500,skips=skips);assert len(skips)==2,'Passive drift should be filtered'
    targets.loc[targets.entry.eq(days[1])&targets.code.eq('A'),'weight']=.6;targets.loc[targets.entry.eq(days[1])&targets.code.eq('B'),'weight']=.4;skips=[]
    ledger(prices,targets,days,div,passive_band=500,skips=skips);assert not skips,'Active weight changes must execute'
    targets.loc[targets.entry.eq(days[1])&targets.code.eq('A'),'weight']=1.;targets.loc[targets.entry.eq(days[1])&targets.code.eq('B'),'weight']=0.;skips=[]
    _,trades,_,_=ledger(prices,targets,days,div,passive_band=500,skips=skips);assert not skips and (trades.date.eq(days[1])&trades.code.eq('B')&trades.shares.eq(-4900)).any(),'Exit must execute'
    print('PASS: exact boundary, passive drift, active allocation changes, full exit')

if __name__=='__main__':main()
