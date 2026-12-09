"""Separate duration returns from unequal ETF lot sizes on common buy-and-hold windows."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_e007_treasury_companion import ROOT, STORE, inputs, plans
from research_e007_treasury_budget import OUT


def choose_lots(quotes,budget,slip):
    orders=[]
    for price in quotes:
        values=[n*100*price*(1+slip) for n in range(1,int(budget/(100*price))+1)]
        orders.append([(i+1,v) for i,v in enumerate(values) if v+max(5,.0005*v)<=budget])
    if any(not side for side in orders):
        return None
    pairs=[(i,j,a,b) for i,a in orders[0] for j,b in orders[1]]
    # Use the largest common deployment whose difference is at most 10% of the sleeve budget.
    admissible=[(i,j,a,b) for i,j,a,b in pairs if abs(a-b)<=.10*budget]
    if not admissible:
        return None
    return max(admissible,key=lambda p:(min(p[2:]),-abs(p[2]-p[3])))[:2]


def distributions():
    d=pd.read_parquet(STORE/'dividends.parquet')
    d=d[['ts_code','ex_date','div_cash']].dropna().drop_duplicates()
    d['ex_date']=pd.to_datetime(d.ex_date.astype(str).str.replace('-','',regex=False),format='%Y%m%d',errors='coerce')
    return d.dropna(subset=['ex_date'])


def execute(code,start,end,lots,budget,slip,raw,adj,div):
    price0,price1=raw.at[start,code],raw.at[end,code]
    if not (price0>0 and price1>0 and adj.at[start,code]>0 and adj.at[end,code]>0):
        return None
    actions=div[(div.ts_code.eq(code))&div.ex_date.gt(start)&div.ex_date.le(end)]
    if actions.ex_date.duplicated().any():
        return None
    quantity=100*lots
    paid=price0*quantity*(1+slip)
    sale=price1*quantity*(1-slip)
    fees=max(5,.0005*paid)+max(5,.0005*sale) if quantity else 0.
    if paid+max(5,.0005*paid)>budget and quantity:
        return None
    pnl=sale+quantity*actions.div_cash.sum()-paid-fees
    adjusted=adj.at[end,code]/adj.at[start,code]-1
    # Cash distribution and reinvested adjusted returns need not be identical.
    # A large disagreement flags unverified corporate action instead of inventing a fill.
    dividend_return=(price1+actions.div_cash.sum())/price0-1
    if abs(adjusted-dividend_return)>.0035:
        return None
    return paid/budget,pnl/budget,fees,dividend_return


def main():
    catalog,panel,calendar,latest=inputs()
    _,covers=plans(catalog,panel,calendar,latest)
    book=covers.pivot(index=['signal','entry'],columns='tenor',values='code')
    book=book.dropna(subset=['short','long10'])
    raw=panel.pivot(index='date',columns='ts_code',values='close')
    adj=panel.pivot(index='date',columns='ts_code',values='adj_close')
    div=distributions()
    rows=[]
    for (signal,entry),q in book.iterrows():
        if entry<pd.Timestamp('2023-08-01'):
            continue
        codes=[q.short,q.long10]
        ref=raw.loc[signal,codes].to_numpy()
        for tenor,end_date in [('12m',entry+pd.DateOffset(years=1)),('to_latest',latest)]:
            if end_date>latest or end_date<=entry:
                continue
            end=calendar[calendar.searchsorted(end_date,side='right')-1]
            if end<=entry:
                continue
            for capital in (10000,100000):
                budget=capital*.25
                for bps in (0,10):
                    slip=bps/10000
                    proposed=choose_lots(ref,budget,slip)
                    for mode,qty in [('aligned',proposed),('natural',[
                        max((n for n in range(1,int(budget/(100*p))+1)
                             if n*100*p*(1+slip)+max(5,n*100*p*(1+slip)*.0005)<=budget),default=0)
                        for p in ref])]:
                        feasible=qty is not None
                        qty=qty if feasible else (0,0)
                        values=[execute(code,entry,end,n,budget,slip,raw,adj,div) for code,n in zip(codes,qty)]
                        if any(v is None for v in values):
                            continue
                        for label,code,n,(use,net,fees,unit) in zip(('short','long10'),codes,qty,values,strict=True):
                            rows.append(dict(signal=signal,entry=entry,end=end,horizon=tenor,capital=capital,bps=bps,
                                             mode=mode,arm=label,code=code,lots=n,feasible=feasible,
                                             deployed=use,aux_return=net,fees=fees,
                                             # Hold precisely 80% of the sleeve in the ETF with no lot friction.
                                             unit_gross=unit,equal_deployment_gross=.8*unit))
    data=pd.DataFrame(rows)
    assert not data.duplicated(['entry','horizon','capital','bps','mode','arm']).any()
    data.to_csv(OUT/'整手对齐与等敞口逐窗.csv',index=False,encoding='utf-8-sig')
    print('rows',len(data),'latest',latest.date(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
