"""Long-run price-index check of the frozen monthly signal, separate from ETF returns."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from research_context import hac

ROOT = PROJECT_ROOT
DATA = ROOT / "data/industry/extension_index"
OUT = ROOT / "research/results/research_etf_extended_history_results"
MARKET, SIZE = "000300.SH", "000905.SH"


def main(early_reconstruction=False):
    sectors = ["000928.SH", "399929.SZ", "399930.SZ", "399931.SZ", "000932.SH",
               "000933.SH", "000934.SH", "000935.SH", "399936.SZ", "399937.SZ"]
    if early_reconstruction:
        # Consumer discretionary has no usable pre-launch observations in this feed.
        sectors.remove("399931.SZ")
    codes = sectors + [MARKET, SIZE]
    files = [DATA / f"{code}_{year}.parquet" for code in codes for year in range(2005, 2027, 5)]
    if not all(path.exists() for path in files):
        raise RuntimeError("Some required CSI index history blocks have not been downloaded")
    quotes = pd.concat([frame for path in files if not (frame := pd.read_parquet(path)).empty])
    quotes["date"] = pd.to_datetime(quotes.trade_date)
    quotes["close"] = pd.to_numeric(quotes.close)
    px = quotes.pivot(index="date", columns="ts_code", values="close").sort_index()
    # The first ten CSI 800 sector indices were published on 2009-07-03.
    # Use only the common data interval and retain any internal gaps.
    publication = pd.Timestamp("2009-07-03")
    first = max(px[code].first_valid_index() for code in codes)
    if not early_reconstruction:
        first = max(first, publication)
    last = min(px[code].last_valid_index() for code in codes)
    px = px.loc[first:last, codes].dropna(subset=[MARKET])
    daily = px.pct_change(fill_method=None)
    factors = pd.DataFrame({"market": daily[MARKET], "size": daily[SIZE]-daily[MARKET]})
    periods = px.index.to_series().groupby(px.index.to_period("M")).agg(["first", "last"])
    rows = []
    for month in periods.index[:-2]:
        signal = periods.at[month, "last"]
        entry, end = periods.loc[[month+1, month+2], "first"]
        history = px.loc[:signal].tail(252)
        if len(history) < 252:
            continue
        ret = history.iloc[-1] / history.iloc[-21] - 1
        prior = history.iloc[-21] / history.iloc[-41] - 1
        vol = np.log(history).diff().tail(20).std(skipna=False)
        indicators = []
        for code in px.columns.difference([MARKET, SIZE]):
            if history[code].count() < 240 or not np.isfinite([vol[code], ret[code], prior[code]]).all():
                continue
            sample = factors.loc[history.index].assign(y=daily.loc[history.index, code]).dropna()
            short = sample.loc[history.index[-60]:]
            if len(sample) < 200 or len(short) < 50:
                continue

            def fit(frame):
                design = np.column_stack([np.ones(len(frame)), frame[["market", "size"]]])
                return np.linalg.lstsq(design, frame.y, rcond=None)[0][1:]

            beta_m, beta_s = (fit(sample) + fit(short)) / 2
            adj = ret[code] - beta_m * ret[MARKET] - beta_s * (ret[SIZE]-ret[MARKET])
            older = prior[code] - beta_m * prior[MARKET] - beta_s * (prior[SIZE]-prior[MARKET])
            indicators.append((code, vol[code], ret[code], adj, older))
        if len(indicators) != len(sectors):
            continue
        tab = pd.DataFrame(indicators, columns=["code", "vol", "ret", "adj", "prior"]).set_index("code")
        breadth = tab.ret.gt(0).mean()
        persist = tab.adj.gt(tab.adj.median()) & tab.prior.gt(tab.prior.median())
        low_score = (-tab.vol).rank(pct=True)
        switch_score = persist.astype(float) + tab.adj.rank(pct=True).where(persist, low_score)
        returns = px.loc[end] / px.loc[entry] - 1
        row = dict(signal=signal, entry=entry, exit=end, categories=len(tab), breadth=breadth, market=returns[MARKET])
        if early_reconstruction:
            row["eligible_leaders"] = ",".join(tab.index[persist]) if breadth >= .7 else ""
        for name, score in {"lowvol": low_score, "adjusted_switch": switch_score if breadth >= .7 else low_score}.items():
            names = tab.assign(score=score).reset_index().sort_values(
                ["score", "vol", "code"], ascending=[False, True, True]
            ).head(5).code
            row[name] = returns[names].mean(skipna=False)
            if early_reconstruction:
                row[name + "_codes"] = ",".join(names)
                if name == "adjusted_switch":
                    row["rank_weight"] = returns[names].dot([.25,.225,.20,.175,.15]) if breadth >= .7 else row[name]
        rows.append(row)
    monthly = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    prefix = "early_proxy" if early_reconstruction else "proxy"
    monthly.to_parquet(OUT / f"{prefix}_monthly.parquet", index=False)
    results = []
    samples = {"all": monthly}
    if early_reconstruction:
        samples.update(prepublication=monthly[monthly.exit.lt(publication)],
                       postpublication=monthly[monthly.signal.ge(publication)])
        samples.update({str(year): frame for year, frame in monthly.groupby(monthly.entry.dt.year)})
    for label, frame in samples.items():
        paired = frame.dropna(subset=["adjusted_switch", "lowvol", "market"])
        delta = paired.adjusted_switch - paired.lowvol
        wide = paired.breadth.ge(.7)
        metrics = {}
        for name in ["adjusted_switch", "lowvol", "market"]:
            nav = np.r_[1, (1+paired[name]).cumprod()]
            metrics[name + "_return"] = nav[-1] - 1
            metrics[name + "_monthly_drawdown"] = min(nav / np.maximum.accumulate(nav) - 1)
        results.append(dict(sample=label, start=paired.entry.min(), end=paired.exit.max(),
                            months=len(paired), missing=len(frame)-len(paired),
                            wide=int(wide.sum()), vs_lowvol=delta.mean(), vs_lowvol_when_wide=delta[wide].mean(),
                            hac_t_lowvol=hac(delta, 3), vs_market=(paired.adjusted_switch-paired.market).mean(),
                            **metrics))
    result = pd.DataFrame(results)
    result.to_parquet(OUT / f"{prefix}_summary.parquet", index=False)
    print(f"{len(quotes)} index quotes")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-reconstruction", action="store_true",
                        help="Use nine sector price histories including retrospectively reconstructed data.")
    main(early_reconstruction=parser.parse_args().early_reconstruction)
