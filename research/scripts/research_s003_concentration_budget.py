"""Separate S003 product replacement, dividend capital, and red-sleeve diversification."""
from functools import partial
import json
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research_s003_dividend_diversification import build_pair,load_data,performance_files
from etf_personal_backtest import ensure


RESULTS=ROOT/'research/results'
OUT=RESULTS/'research_s003_concentration_budget_results'
S003=RESULTS/'research_s003_weekly_price_turn_results'
OLD=RESULTS/'research_s003_product_attribution_results'


def write(rows,name):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def sleeve(target,p,g,*,rule,single,paired):
    if rule=='pair':
        return paired(target,p,g)
    base=single(target,p,g)
    if rule=='original' or base['branch']!='dividend_research':
        return base
    return {**base,'targets':[dict(row,target_weight=.5) for row in base['targets']]}


def concentration(audit,pool_audit):
    data=audit[audit.original].copy()
    counts=data.groupby(['leader','benchmark']).size().rename('signal_months').reset_index()
    counts['share']=counts.signal_months/counts.signal_months.sum()
    write(counts,'原策略持有集中度.csv')
    output=dict(same_products=int(data.same.notna().sum()),all_entries=len(data),
                product_hhi=float((counts.share**2).sum()),
                median_candidate_indexes=float(pool_audit.indexes.median()),
                pair_candidates=int(pool_audit.second.notna().sum()),
                median_pair_return_correlation=float(pool_audit.correlation_60.median()))
    (OUT/'集中度.json').write_text(json.dumps(output,indent=2),encoding='utf-8')


def run():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest=load_data()
    panel,single,paired,pool_audit,coverage=build_pair(store,base,latest)
    audit=pd.read_csv(OLD/'时点替代品.csv',parse_dates=['signal'])
    benchmark=pd.read_csv(S003/'共同账户指标.csv')
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01'),
             '近三个月':latest-pd.DateOffset(months=3)}
    rows,measures,signals=[],[],{}
    for window,start in windows.items():
        for rule in ('original','half_cash','pair'):
            for bps in ((0,15) if window in ('2020起','2026六月起') else (0,)):
                for cap in (10000,100000):
                    prev=benchmark[(benchmark.window.eq(window))&benchmark.strategy.eq('原红利接力')&
                                   benchmark.end.eq(str(latest.date()))&benchmark.capital.eq(cap)&
                                   benchmark.bps.eq(bps)&benchmark.requested_start.eq(str(start.date()))]
                    if rule=='original' and len(prev)==1:
                        path=S003/f'{window}_原红利接力_{cap}_{bps}bp'
                        stats=json.loads((path/'summary.json').read_text(encoding='utf-8'))
                    else:
                        path=OUT/'ledgers'/f'{window}_{rule}_{cap}_{bps}'
                        model=partial(sleeve,rule=rule,single=single,paired=paired)
                        stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                     signals=signals,research_output=path,target_transform=model,
                                     slippage_bps=bps)
                    metrics,nav=performance_files(window,start,cap,rule,1,stats,path)
                    rows.append(dict(metrics,bps=bps,source=str(path.relative_to(ROOT))))
                    if window=='2026六月起' and bps==0:
                        measures.extend(dict(capital=cap,rule=rule,month=str(m),balance=v)
                                        for m,v in nav.value.groupby(nav.index.to_period('M')).last().items())
            write(rows,'账户指标.csv')
            print(window,rule,flush=True)
    audited=pd.DataFrame(pool_audit).sort_values('signal')
    write(audited,'逐月第二指数.csv')
    concentration(audit,audited)
    write(measures,'六月以来月末余额.csv')
    (OUT/'覆盖.json').write_text(json.dumps(dict(coverage,latest=str(latest.date()),
                    panel_codes=panel.ts_code.nunique()),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
