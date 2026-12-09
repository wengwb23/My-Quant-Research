"""Adverse execution of all three rules in each actual/shared pool."""
import sys,types
import numpy as np
import pandas as pd
from compare_live_rule_gold_defense import ROOT,STORE,EXT,OUT,LIVE,FULL,END
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

def main():
    t=pd.read_parquet(OUT/'targets.parquet');t=t[t.pool.isin([LIVE,FULL])];cs=sorted(set(t.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs]).drop_duplicates(['date','ts_code']);by={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    source=(EXT/'account_engine.py').read_text(encoding='utf-8');s=source.replace('max(5.,','max(10.,').replace('*.0005','*.001');anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])";assert s.count(anchor)==1
    s=s.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace("daily[c]-=fee;trades.append","daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append");eng=types.ModuleType('live_gold_stress');exec(compile(s,'live_gold_stress.py','exec'),eng.__dict__)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');results=[];curves=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        for label,start,stop in [('2020至2025','2020-01-01','2025-12-31'),('2026年内','2026-01-01',str(END.date()))]:
            dd=days[(days>=pd.Timestamp(start))&(days<=pd.Timestamp(stop))];hh=g[g.entry.between(dd[0],dd[-1])].copy();hh['entry']=hh.entry.map(dict(zip(days[:-1],days[1:])));hh=hh[hh.entry.le(dd[-1])]
            r,nav,tr,missing=account(eng,close,rc,by,hh,dd,div,F.market,rates,label)
            if len(tr):
                expected=np.array([rc.at[d,c] for d,c in zip(tr.date,tr.code)])*np.where(tr.side.eq('buy'),1.0015,.9985);assert np.allclose(tr.price,expected);assert np.allclose(tr.fee,np.maximum(10,tr.amount*.001))
            tag=dict(pool=pool,rule=rule,account=label,fee_case='双费_延迟一日_双边15bp');r.update(tag,requested_start=start,requested_end=stop,held_quote_gaps=len(missing));results.append(r);curves.append(nav.reset_index().assign(**tag))
        print('LIVE_GOLD_EXECUTION_STRESS',pool,rule,len(results),flush=True)
    pd.DataFrame(results).to_csv(OUT/'adverse_execution_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'adverse_execution_nav.parquet',index=False);print('LIVE_GOLD_STRESS_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
