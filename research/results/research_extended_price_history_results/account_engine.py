"""Research copy of reference ledger; only caches dividend and target date lookups."""
import numpy as np
import pandas as pd
from research_etf_frozen_validation import SPLITS,ROUNDING

def ledger(prices,targets,days,dividends,terminal=False,passive_band=0.,skips=None,early_exits=None):
    divmap={(c,d):g for (c,d),g in dividends.groupby(["ts_code","ex_date"])}
    empty=dividends.iloc[:0]
    targetmap={d:g for d,g in targets.groupby("entry")}
    emptytargets=targets.iloc[:0]
    codes=list(prices);q={c:0 for c in codes};cash=10000.;pending={};receivable=0.;prev={c:None for c in codes};lastvalue=10000.;nav=[];pnl=[];trades=[];positions=[];previous_weights={}
    for date in days:
        daily={c:0. for c in codes}
        for c in codes:
            price=float(prices[c].at[date,'close']);old=q[c];ratio=SPLITS.get((c,date.strftime('%Y%m%d')),1.)
            if old:
                n=old*ratio;mode=ROUNDING.get((c,date.strftime('%Y%m%d')),0);q[c]=int(np.floor(n) if mode==1 else np.ceil(n) if mode==2 else round(n));assert price>0
                daily[c]+=q[c]*price-old*prev[c]
                action=divmap.get((c,date),empty)
                for a in action.itertuples():
                    amount=old*a.div_cash;receivable+=amount;pending[a.pay_date]=pending.get(a.pay_date,0)+amount;daily[c]+=amount
        cash+=pending.pop(date,0.)
        # Paid receivable is recovered from its due-date cumulative amount separately.
        paid=sum(v for k,v in list(pending.items()) if k<date)
        if paid:raise ValueError('Dividend payment date absent from calendar')
        # Recompute outstanding receivable directly from pending to avoid roundoff drift.
        receivable=sum(pending.values())
        selected=targetmap.get(date,emptytargets);entry=len(selected)>0;force=terminal and date==days[-1];early=early_exits is not None and date in early_exits
        if entry or force or early:
            equity=cash+sum(q[c]*float(prices[c].at[date,'close']) for c in codes);desired={c:0 for c in codes}
            if not force:
                if entry:
                    for row in selected.itertuples():desired[row.code]=int(equity*row.weight/float(prices[row.code].at[date,'close'])/100+1e-10)*100
                else:
                    desired=q.copy()
                    for c in early_exits[date]:
                        if c in desired:desired[c]=0
                current_weights=dict(zip(selected.code,selected.weight)) if entry else previous_weights
                for c in codes:
                    diff=desired[c]-q[c];amount=abs(diff)*float(prices[c].at[date,'close'])
                    same_weight=c in previous_weights and c in current_weights and abs(previous_weights[c]-current_weights[c])<1e-10
                    if q[c]>0 and desired[c]>0 and same_weight and 0<amount<passive_band:
                        if skips is not None:skips.append(dict(date=date,code=c,shares=diff,amount=amount,weight=current_weights[c]))
                        desired[c]=q[c]
                previous_weights=current_weights
            for side in ['sell','buy']:
                for c in sorted(codes):
                    diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])
                    if side=='sell' and diff<0:
                        amount=-diff*price;fee=max(5.,amount*.0005);cash+=amount-fee;q[c]+=diff
                    elif side=='buy' and diff>0:
                        diff=(diff//100)*100
                        while diff>0 and diff*price+max(5.,diff*price*.0005)>cash+1e-8:diff-=100
                        if diff<=0:continue
                        amount=diff*price;fee=max(5.,amount*.0005);cash-=amount+fee;q[c]+=diff
                    else:continue
                    daily[c]-=fee;trades.append(dict(date=date,code=c,shares=diff,price=price,amount=amount,fee=fee,side=side,terminal=force,early_exit=bool(early and not entry and not force)))
        value=cash+sum(q[c]*float(prices[c].at[date,'close']) for c in codes)+receivable
        assert cash>=-1e-7 and np.isclose(sum(daily.values()),value-lastvalue,atol=1e-6),(date,sum(daily.values()),value-lastvalue)
        nav.append(dict(date=date,value=value,cash=cash,receivable=receivable));lastvalue=value
        for c in codes:
            pnl.append(dict(date=date,code=c,pnl=daily[c]));prev[c]=float(prices[c].at[date,'close'])
            if q[c]:positions.append(dict(date=date,code=c,shares=q[c],value=q[c]*prev[c]))
    return pd.DataFrame(nav).set_index('date'),pd.DataFrame(trades),pd.DataFrame(pnl),pd.DataFrame(positions)
