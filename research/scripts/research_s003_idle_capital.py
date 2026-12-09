"""Compare weekly red re-entry and cash substitutes on common S003 accounts."""
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]

from research_s003_product_attribution import BASE, CACHE, FIELDS, ROOT, STORE, market_inputs
from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure, shadow_catalog
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ensure
from research_s003_cash_bonds import RATES, bond_catalog, make_schedule
from research_s003_dividend_diversification import performance_files


OUT = ROOT / "research/results/research_s003_idle_capital_results"
WEEKLY, EARLY, ALWAYS = "月中前两名触发", "首个可补入周直接买", "现金月月初买龙头"
PRICE_TURN = "多数红利月中转正"


def weekly_schedule(panel, calendar, latest, audit, *, include_price_turn=False):
    catalog = shadow_catalog(pd.read_parquet(STORE / "catalog.parquet"))
    bars = panel.loc[panel.ts_code.isin(catalog.index.union(["510300.SH", "510500.SH"]))]
    adjusted = bars.pivot(index="date", columns="ts_code", values="adj_close").reindex(calendar)
    amounts = bars.pivot(index="date", columns="ts_code", values="amount").reindex(calendar)
    listed = pd.to_datetime(catalog.list_date, errors="coerce")
    ended = pd.to_datetime(catalog.delist_date, errors="coerce")
    choices, rows = {WEEKLY: {}, EARLY: {}}, []
    if include_price_turn:
        price_returns = adjusted.pct_change(20, fill_method=None)
        choices[PRICE_TURN] = {}
    for signal in audit.index[~audit.original]:
        month = signal.to_period("M") + 1
        dates = calendar[(calendar.to_period("M") == month) & (calendar <= latest)]
        stop = calendar[calendar.to_period("M") > month][0]
        for check in dates:
            loc = calendar.get_loc(check)
            due = calendar[loc + 1]
            if due.to_period("W") == check.to_period("W") or due > latest or due >= stop:
                continue
            valid_price = adjusted.iloc[loc-60:loc+1].gt(0).sum().reindex(catalog.index).eq(61)
            value = amounts.iloc[loc-59:loc+1].reindex(columns=catalog.index)
            mean20 = value.tail(20).mean().where(value.tail(20).notna().all())
            liquid = mean20.ge(5000)
            alive = listed.le(check) & (ended.isna() | ended.gt(check))
            ranked = mean20.loc[alive & valid_price & liquid].sort_index().sort_values(
                ascending=False, kind="stable")
            unique = ranked.loc[~catalog.loc[ranked.index, "benchmark_key"].duplicated().to_numpy()]
            top = unique.head(2)
            ratio = (value[top.index].tail(5).mean() / value[top.index].mean()).where(
                value[top.index].notna().all())
            trigger = bool(ratio.between(1.2, 2.0).any())
            code = top.index[0] if len(top) else None
            findings = {}
            triggers = {WEEKLY: trigger, EARLY: code is not None}
            if include_price_turn:
                previous = price_returns.iloc[loc-5].reindex(unique.index)
                current = price_returns.iloc[loc].reindex(unique.index)
                comparable = previous.notna() & current.notna()
                before = previous[comparable].gt(0).mean()
                after = current[comparable].gt(0).mean()
                new_move = (adjusted.iloc[loc] / adjusted.iloc[loc-5]).reindex(unique.index)
                old_move = (adjusted.iloc[loc-20] / adjusted.iloc[loc-25]).reindex(unique.index)
                previous_ratio = 1 + previous[comparable]
                new_breadth = (previous_ratio * new_move[comparable]).gt(1).mean()
                roll_breadth = (previous_ratio / old_move[comparable]).gt(1).mean()
                # Use the same current representatives for both observations.
                turn = comparable.sum() >= 3 and before <= .5 < after
                findings = dict(price_indexes=int(comparable.sum()), previous_breadth=before,
                                current_breadth=after, price_turn=bool(turn),
                                new_only_breadth=new_breadth, roll_only_breadth=roll_breadth,
                                positive_week_breadth=new_move[comparable].gt(1).mean(),
                                leader_week_return=new_move.get(code, float("nan"))-1)
                triggers[PRICE_TURN] = turn
            rows.append(dict(signal=signal, check=check, entry=due, code=code, products=len(ranked),
                             indexes=len(unique), top2="|".join(top.index),
                             ratios="|".join(str(x) for x in ratio), trigger=trigger, **findings))
            entering = [rule for rule, active in triggers.items()
                        if active and signal not in choices[rule]]
            if code is None or not entering:
                continue
            row = dict(code=code, target_weight=1., **exposure(adjusted.loc[:check].tail(253), code))
            model = dict(branch="dividend_research", targets=[row],
                         research_weekly_exit=row["weekly_exit_ready"])
            exits = weekly_exits(model, adjusted, calendar, due, stop, latest)
            plan = [(check, due, [row])]
            plan.extend((calendar[calendar.get_loc(execution)-1], execution, [])
                        for execution in exits if execution <= latest)
            for rule in entering:
                choices[rule][signal] = plan
    return choices, pd.DataFrame(rows), adjusted


def main():
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,_,audit = market_inputs()
    bonds = bond_catalog()
    codes = bonds.index[bonds.group.eq(RATES)]
    quotes = pd.concat([pd.read_parquet(STORE / "daily" / f"{code}.parquet", columns=FIELDS)
                        for code in codes])
    quotes = pd.concat([quotes, *[pd.read_parquet(path, columns=FIELDS).loc[
        lambda frame: frame.ts_code.isin(codes)] for path in
        sorted((CACHE / "dividend_shadow_quotes").glob("*.parquet"))]], ignore_index=True)
    quotes = quotes.drop_duplicates(["date", "ts_code"], keep="last")
    bond_table, bond_picks, gaps = make_schedule(bonds.loc[codes], quotes, calendar, latest, audit)
    assert set(zip(gaps.code, gaps.date)) <= {("159816.SZ", pd.Timestamp("2021-04-28"))}
    bond_table.to_csv(OUT / "债券历史覆盖.csv", index=False, encoding="utf-8-sig")
    bond_map = bond_picks.set_index("signal").code.to_dict()
    panel = pd.concat([quotes.loc[quotes.date.isin(panel.date)], panel], ignore_index=True
                      ).drop_duplicates(["date", "ts_code"], keep="last")
    panel, original = dividend_backtest_inputs(ROOT, panel, latest)
    weekly, checks, adjusted = weekly_schedule(panel, calendar, latest, audit)
    checks.to_csv(OUT / "周度复核.csv", index=False, encoding="utf-8-sig")
    monthly_rows = {}
    for signal, rec in audit.loc[~audit.original].iterrows():
        monthly_rows[signal] = dict(code=rec.leader, target_weight=1.,
                                    **exposure(adjusted.loc[:signal].tail(253), rec.leader))

    def model_for(rule):
        def model(target, prices, catalog):
            base = original(target, prices, catalog)
            signal = pd.Timestamp(target["signal_date"])
            if base["branch"] != "cash":
                return base
            if rule == ALWAYS and signal in monthly_rows:
                row = monthly_rows[signal]
                return {**base, "branch": "dividend_research", "targets": [row],
                        "research_weekly_exit": row["weekly_exit_ready"]}
            if rule == RATES and signal in bond_map:
                return {**base, "branch": "bond_research",
                        "targets": [dict(code=bond_map[signal], target_weight=1.)]}
            return base
        return model

    def extra_for(rule):
        def extra(target, prices, dates, entry, end):
            if target["branch"] == "cash":
                return weekly[rule].get(pd.Timestamp(target["signal_date"]), [])
            return []
        return extra

    windows = {"2020起": pd.Timestamp("2020-01-01"),
               **{f"近{n}年": latest-pd.DateOffset(years=n) for n in (5, 3, 1)},
               "2026六月起": pd.Timestamp("2026-06-01"), "近三个月": latest-pd.DateOffset(months=3)}
    rows, june, signals = [], [], {}
    for rule in [BASE, WEEKLY, EARLY, ALWAYS, RATES]:
        for window, start in windows.items():
            pressures = (0, 10) if window in ("2020起", "2026六月起", "近三个月") else (0,)
            for bps in pressures:
                for cap in (10000, 100000):
                    folder = OUT / f"{window}_{rule}_{cap}_{bps}bp"
                    stats = ensure(panel, latest, gold=gold, calendar=calendar, capital=cap, start=start,
                                   signals=signals, research_output=folder, target_transform=model_for(rule),
                                   additional_plans=extra_for(rule) if rule in weekly else None,
                                   slippage_bps=bps)
                    record, nav = performance_files(window, start, cap, rule, 1, stats, folder)
                    rows.append(dict(record, bps=bps))
                    if window == "2026六月起" and bps == 0:
                        june.extend(dict(rule=rule, capital=cap, month=str(month), balance=value)
                                    for month,value in nav.value.groupby(nav.index.to_period("M")).last().items())
                    pd.DataFrame(rows).to_csv(OUT / "账户指标.csv", index=False, encoding="utf-8-sig")
                    print(window,rule,cap,bps,round(stats["net_return"],5),flush=True)
    pd.DataFrame(june).to_csv(OUT / "六月起月末资金.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
