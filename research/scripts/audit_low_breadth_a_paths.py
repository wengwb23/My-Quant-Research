"""Fixed-horizon monthly event accounts and same-month matched path diagnostics."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research/results"
EXT = RESULTS / "research_extended_price_history_results"
OUT = RESULTS / "research_low_breadth_a_paths_results"
STORE = ROOT / "data/etf_full_history_2010"
CACHE = ROOT / "data/etf_daily_updates"


def account(group, cap, horizon):
    # Equal budgets; a sleeve that cannot afford a lot remains cash.
    budget = cap / len(group)
    buy = group.buy.to_numpy()
    lots = np.floor(budget / (100*buy)).astype(int)
    principal = lots * 100 * buy
    lots -= ((lots > 0) & (principal + np.maximum(5,principal*.0005) > budget)).astype(int)
    shares = lots * 100
    paid = shares * buy
    received = shares * group[f"sell{horizon}"].to_numpy()
    fees = np.where(shares > 0, np.maximum(5,paid*.0005) + np.maximum(5,received*.0005), 0)
    return (received-paid+shares*group[f"div{horizon}"].to_numpy()-fees).sum()/cap


def main():
    reps = pd.read_parquet(EXT / "industry_representatives.parquet")
    reps = reps[reps.scope.isin(["全目录分类纠正版","原720重建遗留版"]) & reps.breadth.lt(.7)]
    codes = set(reps.code) | {"510300.SH","510500.SH"}
    fields = ["date","ts_code","close","adj_close","adj_factor"]
    files = [STORE/"daily"/f"{c}.parquet" for c in sorted(codes)]
    files += sorted(CACHE.glob("*_prices.parquet")) + sorted((CACHE/"dividend_shadow_quotes").glob("*.parquet"))
    data = pd.concat([pd.read_parquet(f,columns=fields).loc[lambda d:d.ts_code.isin(codes)]
                      for f in files if f.exists()]).drop_duplicates(["date","ts_code"],keep="last")
    prices = data.pivot(index="date",columns="ts_code",values="adj_close").sort_index()
    prices = prices.loc[prices["510300.SH"].gt(0)]
    raw = data.pivot(index="date",columns="ts_code",values="close").reindex(prices.index)
    changes = prices.pct_change(fill_method=None)
    div = pd.read_parquet(STORE/"dividends.parquet")
    div["ex"] = pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div = div[["ts_code","ex","div_cash"]].dropna().drop_duplicates()
    cash_dates = set(pd.read_csv(RESULTS/"research_s003_top2_accounts_results/逐月信号核对.csv",
                                 parse_dates=["signal"]).signal)
    details, accounts, matches, omitted = [], [], [], []
    for (scope, signal), month in reps.groupby(["scope","signal"]):
        entry = month.entry.iloc[0]
        pos = prices.index.get_loc(entry)
        group = month.sort_values(["amount20","code"],ascending=[False,True]).drop_duplicates("benchmark_key").copy()
        group["buy"] = raw.loc[entry,group.code].to_numpy()
        daily = changes.loc[:signal].tail(20)
        u = (daily[group.code].to_numpy() - daily[["510300.SH"]].to_numpy()*group.beta_market.to_numpy()
             - (daily["510500.SH"]-daily["510300.SH"]).to_numpy()[:,None]*group.beta_size.to_numpy())
        up = np.maximum(0,u)
        group["peak_share"] = up.max(axis=0)/np.where(up.sum(axis=0)>0,up.sum(axis=0),np.nan)
        for h in [5,20]:
            if pos+h >= len(prices): continue
            end = prices.index[pos+h]
            group[f"sell{h}"] = raw.loc[end,group.code].to_numpy()
            dividends = div.loc[div.ex.gt(entry)&div.ex.le(end)].groupby("ts_code").div_cash.sum()
            group[f"div{h}"] = group.code.map(dividends).fillna(0)
            net = (group[f"sell{h}"]+group[f"div{h}"])/group.buy-1
            adjusted = prices.loc[end,group.code].to_numpy()/prices.loc[entry,group.code].to_numpy()-1
            # Keep common months only; a missing price or unaccounted corporate action excludes the whole event.
            if not (np.isfinite(net)&np.isfinite(adjusted)&(abs(net-adjusted)<.005)).all():
                omitted.append(dict(scope=scope,signal=signal,horizon=h,reason="缺价或复权与现金流水差异超过50基点"))
                continue
            group[f"gross{h}"] = net
            base = dict(scope=scope,signal=signal,entry=entry,end=end,horizon=h,cash=signal in cash_dates,
                        pool=len(group))
            arms = {"A前五":group.nlargest(5,"A20"),"涨幅前五":group.nlargest(5,"return20"),"同池等权":group}
            for label, basket in arms.items():
                for cap in (10000,100000):
                    accounts.append(dict(base,rule=label,capital=cap,net=account(basket,cap,h),
                                         gross=basket[f"gross{h}"].mean()))
            # Pair within upper A half; use cross-sectional percentile distance on both A and volatility.
            strong = group[group.A20.ge(group.A20.median())].dropna(subset=["peak_share"]).copy()
            strong["ar"] = strong.A20.rank(pct=True)
            strong["vr"] = strong.vol20.rank(pct=True)
            mid = strong.peak_share.median()
            pairs = sorted((abs(a.ar-b.ar)+abs(a.vr-b.vr),a.code,b.code)
                           for a,b in itertools.product(strong[strong.peak_share<mid].itertuples(),
                                                        strong[strong.peak_share>mid].itertuples())
                           if abs(a.ar-b.ar)<=.25 and abs(a.vr-b.vr)<=.25)
            used=set()
            for distance, smooth, spike in pairs:
                if smooth in used or spike in used: continue
                used.update([smooth,spike])
                ret=group.set_index("code")[f"gross{h}"]
                matches.append(dict(base,smooth=smooth,spike=spike,distance=distance,delta=ret[smooth]-ret[spike]))
        details.append(group)
    OUT.mkdir(exist_ok=True)
    pd.concat(details).to_parquet(OUT/"逐月行业及窗口.parquet",index=False)
    pd.DataFrame(omitted).to_csv(OUT/"共同月份排除.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(accounts).to_csv(OUT/"固定持有双本金账本.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(matches).to_csv(OUT/"同月相近A与波动率配对.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
