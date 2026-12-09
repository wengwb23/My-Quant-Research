"""Read the E007 factorial accounts and test two fixed, isolated changes."""
from pathlib import Path
import sys
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import candidate_target
from research_current_gold_defense import ensure
from research_s003_dividend_diversification import load_data, performance_files
from track_s002_equal_gold_shadow import gold_schedule, weights

R = ROOT / 'research/results'
OUT = R / 'research_e007_attribution_improvements'
RECENT_DIVIDEND_SIGNALS = {'2026-06-30', '2026-07-31'}


def attribution():
    fact = pd.read_csv(R / 'research_s002_top2_risk_audit_results/双本金压力回测.csv')
    hold = pd.read_csv(R / 'research_e007_selection_gold_holding_results/双本金账户对照.csv')
    a = fact[fact.strategy.isin(('base', 'gold')) & fact.window.eq('long')]
    b = hold[hold.strategy.isin(('monthly_gold', 'weekly')) & hold.window.eq('long')]
    t = pd.concat([a, b], ignore_index=True)
    t = t[t.bps.isin([0, 15, 30])]
    t['arm'] = t.strategy.map(dict(base='five_monthly',gold='five_weekly',
                                  monthly_gold='two_monthly',weekly='two_weekly'))
    assert t.groupby(['capital','bps']).arm.nunique().eq(4).all()
    assert t[['start','end','observations']].nunique().eq(1).all()
    t.to_csv(OUT / '四格机制账户.csv', index=False, encoding='utf-8-sig')
    out = []
    for (capital,bps), group in t.groupby(['capital','bps']):
        for col in ('net_return','cagr','max_drawdown','sharpe','volatility','fees','orders'):
            q = group.set_index('arm')[col]
            equity_monthly = q.two_monthly-q.five_monthly
            equity_weekly = q.two_weekly-q.five_weekly
            gold_five = q.five_weekly-q.five_monthly
            gold_two = q.two_weekly-q.two_monthly
            out.append(dict(capital=capital,bps=bps,metric=col,
                            two_vs_five_monthly_gold=equity_monthly,
                            two_vs_five_weekly_gold=equity_weekly,
                            weekly_vs_monthly_five=gold_five,
                            weekly_vs_monthly_two=gold_two,
                            interaction=equity_weekly-equity_monthly,
                            combined=q.two_weekly-q.five_monthly))
    pd.DataFrame(out).to_csv(OUT / '四格差分.csv', index=False, encoding='utf-8-sig')


def compare():
    _, base, gold, calendar, latest = load_data()
    panel, red = dividend_backtest_inputs(ROOT, base, latest)
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    calendar = calendar.union(dates)
    series = {c:z.set_index('date').sort_index() for c,z in
              panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    base_results = pd.read_csv(R / 'research_e007_s002_s003_comparison/统一账户指标.csv',dtype={'window':str})
    base_results = base_results[base_results.strategy.eq('E007') & base_results.end.le(str(latest.date()))]
    signals, model_cache = {}, {}

    def model(raw, prices, catalog, rule):
        key = (raw['signal_date'],rule)
        if key not in model_cache:
            use_dividend = rule=='cash_dividend' or (
                rule=='cash_dividend_ex_jul_aug' and raw['signal_date'] not in RECENT_DIVIDEND_SIGNALS)
            current = red(raw,prices,catalog) if use_dividend else candidate_target(raw,prices,catalog)
            if current['branch']=='industry' and rule=='split_second':
                if len(current['targets'])<3:
                    raise ValueError('Missing next eligible original S002 holding')
                current = {**current, 'targets':[dict(z,target_weight=w) for z,w in
                           zip(current['targets'][:3],(.5,.25,.25),strict=True)]}
            else:
                current = weights(current)
            model_cache[key] = current
        return model_cache[key]

    rows=[]
    checkpoints=base_results[base_results.window.isin(['long','5y','3y','1y','june','3m'])]
    for item in checkpoints.itertuples():
        start, end = pd.Timestamp(item.requested_start), pd.Timestamp(item.end)
        rules = ['split_second','cash_dividend']
        if item.window in ('long','june'):
            rules.append('cash_dividend_ex_jul_aug')
        for rule in rules:
            path = OUT/'ledgers'/f'{item.window}_{rule}_{item.capital}_{item.bps}'
            addon = gold_schedule(series,calendar,end,start,None,[])
            def transform(raw, prices, catalog):
                return model(raw,prices,catalog,rule)
            stats = ensure(panel,end,gold=gold,calendar=calendar,capital=item.capital,start=start,signals=signals,
                           research_output=path,target_transform=transform,additional_plans=addon,slippage_bps=item.bps)
            row,_ = performance_files(item.window,start,item.capital,rule,1,stats,path)
            assert row['start']==item.start and row['end']==item.end and row['observations']==item.observations
            rows.append(dict(row,bps=item.bps,source=str(path.relative_to(ROOT))))
        print(item.window,item.capital,item.bps,flush=True)
    data = pd.concat([checkpoints,pd.DataFrame(rows)],ignore_index=True)
    data.to_csv(OUT/'改善双本金账户.csv',index=False,encoding='utf-8-sig')
    months=[]
    for item in data.query("window=='june' and bps==0").itertuples():
        nav=pd.read_parquet(ROOT/item.source/'daily_nav.parquet').set_index('date').value
        months.extend(dict(strategy=item.strategy,capital=item.capital,month=str(m),balance=v)
                      for m,v in nav.groupby(nav.index.to_period('M')).last().items())
    pd.DataFrame(months).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')
    annual=[]
    for item in data.query("window=='long' and bps==0").itertuples():
        nav=pd.read_parquet(ROOT/item.source/'daily_nav.parquet').set_index('date').value
        balances=nav.groupby(nav.index.year).last()
        returns=balances/balances.shift(fill_value=item.capital)-1
        annual.extend(dict(strategy=item.strategy,capital=item.capital,year=year,ret=ret)
                      for year,ret in returns.items())
    pd.DataFrame(annual).to_csv(OUT/'连续账户年度表现.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    attribution()
    with threadpool_limits(limits=1):
        compare()
