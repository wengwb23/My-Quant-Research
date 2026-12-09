"""Audit when a Friday diffusion overlay can act on existing S002 positions."""
import sys
import numpy as np
import pandas as pd
from audit_low_breadth_a_paths import ROOT, RESULTS, STORE
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from etf_personal_backtest import HISTORICAL_SPLITS, SPLITS, ROUNDING


OUT=RESULTS/"research_diffusion_s002_overlay_results"


def main():
    events=pd.read_csv(RESULTS/"research_diffusion_entry_budget_results/逐周滚动阈值双本金.csv",
                       parse_dates=["date","entry","exit"])
    events=events[events.bps.eq(0)&events.allocation.eq(.2)]
    catalog=pd.read_parquet(STORE/"catalog.parquet").set_index("ts_code")
    gold=set(catalog.index[catalog.name.str.contains("黄金ETF|上海金ETF",na=False)])
    rows=[]
    for cap,group in events.groupby("c"):
        reference=ROOT/"etf_personal_backtest_results"/f"20200101_candidate_{cap}"
        nav=pd.read_parquet(reference/"daily_nav.parquet").set_index("date").sort_index()
        tr=pd.read_parquet(reference/"trades.parquet").sort_values("date")
        assert tr.event.eq("trade").all()
        held={}; daily_positions={}
        fills={date:q for date,q in tr.groupby("date")}
        for day in nav.index:
            for code,n in list(held.items()):
                key=(code,day.strftime("%Y%m%d"))
                ratio=SPLITS.get(key,HISTORICAL_SPLITS.get(key,1.))
                if ratio!=1:
                    rounding={1:np.floor,2:np.ceil}.get(ROUNDING.get(key),round)
                    held[code]=int(rounding(n*ratio))
            if day in fills:
                for x in fills[day].itertuples():
                    held[x.code]=held.get(x.code,0)+x.signed_shares
                    assert held[x.code]>=0
                    if not held[x.code]:del held[x.code]
            daily_positions[day]=set(held)
        for e in group.itertuples():
            if e.entry not in nav.index or e.exit not in nav.index:continue
            previous=nav.index[nav.index.get_loc(e.entry)-1]
            if previous.dayofweek!=0:continue
            codes=daily_positions[previous]
            in_window=tr[tr.date.between(e.entry,e.exit)]
            exits=in_window.loc[in_window.signed_shares.lt(0)&in_window.code.isin(codes-gold)]
            # Rebuying the exact same code in the observation window is a prerequisite
            # for a possible round-trip saving. A delayed sale alone still incurs a fee.
            buys=in_window[in_window.signed_shares.gt(0)]
            roundtrips=sum(bool((buys.code.eq(x.code)&buys.date.gt(x.date)).any()) for x in exits.itertuples())
            rows.append(dict(pool=e.pool,capital=cap,friday=e.date,entry=e.entry,exit=e.exit,
                             high=e.selected,score=e.score,regime="股票行业" if codes-gold else
                             "黄金" if codes else "现金",codes="|".join(sorted(codes)),
                             sells=len(exits),potential_same_code_roundtrips=roundtrips,
                             s002_net=nav.value.at[e.exit]/nav.value.at[previous]-1))
    data=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"逐周原账户持仓及减仓.csv",index=False,encoding="utf-8-sig")
    result=data.groupby(["pool","capital","high","regime"],as_index=False).agg(
        weeks=("friday","size"),sells=("sells","sum"),roundtrips=("potential_same_code_roundtrips","sum"),
        mean_account_return=("s002_net","mean"))
    result.to_csv(OUT/"可用场景汇总.csv",index=False,encoding="utf-8-sig")
    print(result.round(4).to_string(index=False))


if __name__=="__main__":
    main()
