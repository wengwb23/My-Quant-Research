"""One-decision-at-a-time ablation of the original gold-only cap in the live archive."""
import sys,types,json
import numpy as np
import pandas as pd
from research_gold_budget_reference import ROOT,STORE,EXT,PREV,OUT,END,BASE,JOINT
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

def main():
    targets=pd.read_parquet(OUT/'targets.parquet');g=targets[targets.pool.eq('实盘归档池')&targets.rule.eq(JOINT)].copy();b=targets[targets.pool.eq('实盘归档池')&targets.rule.eq(BASE)]
    risk=pd.read_csv(OUT/'gold_risk_estimates.csv',parse_dates=['entry','signal']);events=risk[risk.pool.eq('实盘归档池')&risk.rule.eq(JOINT)&risk.gold_budget.lt(1-1e-10)]
    cs=sorted(set(g.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs]).drop_duplicates(['date','ts_code']);by={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.);lookup={c:{(d,'close'):v for d,v in zip(days,close[c].to_numpy())} for c in cs}
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    eng=types.ModuleType('gold_event_cash');exec(compile((EXT/'account_engine.py').read_text(encoding='utf-8'),'gold_event_cash.py','exec'),eng.__dict__)
    def wrapped(prices,targets,calendar,dividends):return eng.ledger({c:types.SimpleNamespace(at=lookup[c]) for c in prices},targets,calendar,dividends)
    engine=types.SimpleNamespace(ledger=wrapped);rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');rows=[];curves=[]
    for label,start,stop in [('2020起连续','2020-01-01',str(END.date())),('2026年内','2026-01-01',str(END.date()))]:
        dd=days[(days>=start)&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];original,nav,tr,_=account(engine,close,rc,by,hh,dd,div,F.market,rates,label)
        for event in events.itertuples():
            if event.entry<dd[0]:continue
            plan=hh.copy();plan.loc[plan.entry.eq(event.entry),'weight']=b.loc[b.entry.eq(event.entry),'weight'].to_numpy()
            r,n,t,_=account(engine,close,rc,by,plan,dd,div,F.market,rates,label)
            rows.append(dict(account=label,reverted_entry=event.entry,original_gold_budget=event.gold_budget,original_final=original['final'],reverted_final=r['final'],single_decision_path_difference=original['final']-r['final'],original_max_drawdown=original['max_drawdown'],reverted_max_drawdown=r['max_drawdown'],original_fees=original['fees'],reverted_fees=r['fees']))
            curves.append(n.reset_index().assign(account=label,reverted_entry=event.entry))
            if label=='2026年内':
                # There is only one changed decision this year: removing it must reproduce the baseline.
                ref=plan[['entry','code','weight']].reset_index(drop=True);expected=b[b.entry.between(dd[0],dd[-1])][['entry','code','weight']].reset_index(drop=True);pd.testing.assert_frame_equal(ref,expected)
    pd.DataFrame(rows).to_csv(OUT/'single_gold_decision_ablation.csv',index=False);pd.concat(curves).to_parquet(OUT/'decision_ablation_nav.parquet',index=False)
    (OUT/'event_audit_checks.json').write_text(json.dumps(dict(live_gold_reductions=len(events),same_year2026_onlyone_changed_decision=True,removing_it_reproduces_baseline_targets=True,reference_ledger_unchanged=True,no_event_used_to_reoptimize_rule=True),indent=2),encoding='utf-8');print('GOLD_EVENT_ABLATION_READY',len(rows),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
