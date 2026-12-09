"""Flat price, dividend receivable, split, fee and T+1 boundaries for new episode ledger."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'research/scripts'));sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from research_retention_cash_test import account,SPLITS

def main():
 days=pd.date_range('2021-01-04',periods=3,freq='B');codes=list('ABCDE')
 prices={c:pd.DataFrame({'open':1.,'close':1.,'mark':1.},index=days) for c in codes}
 t=pd.DataFrame([dict(entry=days[0],exit=days[1],codes=codes)])
 empty=pd.DataFrame(columns=['ts_code','ex_date','pay_date','div_cash'])
 n,tr,_=account(t,prices,days,empty,.0005,5,0);assert np.isclose(n.value.iloc[-1],9950) and tr.fee.sum()==50 and (tr.shares%100==0).all()
 z,_,_=account(t,prices,days,empty,0,0,0);assert np.isclose(z.value.iloc[-1],10000)
 prices['A'].loc[days[0],['open','close','mark']]=[2.,2.1,2.1];prices['A'].loc[days[1]:,['open','close','mark']]=2.2
 z,_,_=account(t,prices,days,empty,0,0,0);assert np.isclose(z.value.iloc[0],10100) and np.isclose(z.value.iloc[-1],10200)
 prices['A'].loc[:,['open','close','mark']]=1.
 prices['A'].loc[days[1]:,['open','close','mark']]=.9
 div=pd.DataFrame([dict(ts_code='A',ex_date=days[1],pay_date=days[2],div_cash=.1)])
 n,_,_=account(t,prices,days,div,.0005,5,0);assert np.isclose(n.value.iloc[-1],9950) and n.receivable.iloc[1]==200 and n.receivable.iloc[-1]==0
 prices['A'].loc[days[1]:,['open','close','mark']]=.5
 key=('A',days[1].strftime('%Y%m%d'));assert key not in SPLITS
 try:
  SPLITS[key]=2.;n,_,_=account(t,prices,days,empty,.0005,5,0);assert np.isclose(n.value.iloc[-1],9950)
 finally:SPLITS.pop(key)
 try:
  account(pd.DataFrame([dict(entry=days[0],exit=days[0],codes=codes)]),prices,days,empty,.0005,5,0)
 except AssertionError:pass
 else:raise AssertionError('T+1 boundary was not enforced')
 print('PASS cash fees/lots, zero-cost parity, dividend receivable, split neutrality, T+1 boundary')

if __name__=='__main__':main()
