"""Targeted 2021 missing-pair sensitivity; no tuning and no replacement of primary rule."""
from pathlib import Path
import sys,importlib.util
import pandas as pd
import numpy as np
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_two_layer_stock_recovery_results';STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results'

def main():
    s=pd.read_csv(OUT/'observable_recovery_signals.csv',parse_dates=['month_entry','signal','execution']);base=pd.read_parquet(ROOT/'research/results/research_gold_cash_robustness_results/targets.parquet');plans=[]
    for pool in base.pool.unique():
        entries=base.loc[base.pool.eq(pool)&base.rule.eq('原低波'),'entry'].unique()
        for month in entries:
            z=s[s.month_entry.eq(month)].sort_values('signal');high=z.breadth.iloc[0]>=.7;state=False
            for row in z.itertuples():
                if row.execution>pd.Timestamp('2026-11-13') or (high and not row.monthly_signal):continue
                before=state;state=bool(high or (row.price_positive and (state or row.diffusion5>0)))
                if not row.monthly_signal and state==before:continue
                chosen=base[base.pool.eq(pool)&base.entry.eq(month)&base.rule.eq('原低波' if state else '黄金趋势20_60')][['entry','signal','code','weight']].copy();chosen['entry']=row.execution;chosen['signal']=row.signal;plans.append(chosen.assign(pool=pool,rule='可用配对敏感性',monthly_entry=month))
    t=pd.concat(plans);t.to_parquet(OUT/'missing_pair_sensitivity_targets.parquet',index=False)
    primary=pd.read_parquet(OUT/'targets.parquet');p=primary[primary.rule.eq('周频价格扩散双向')];a=t[t.entry.ge('2021-11-13')].sort_values(['pool','entry','code'])[['pool','entry','code','weight']].reset_index(drop=True);b=p[p.entry.ge('2021-11-13')].sort_values(['pool','entry','code'])[['pool','entry','code','weight']].reset_index(drop=True);assert a.equals(b)
    cs=sorted(t.code.unique());raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs]);bycode={c:z.set_index('date') for c,z in raw.groupby('ts_code')};F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    spec=importlib.util.spec_from_file_location('missing_pair_cash',EXT/'account_engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');rows=[]
    for pool,g in t.groupby('pool'):
        jobs=[('连续2020起','2020-01-01','2026-11-13'),('2021','2021-01-01','2021-12-31')]+([('连续2019起','2019-01-01','2026-11-13')] if pool=='动态全行业' else [])
        for label,start,stop in jobs:
            dd=days[(days>=start)&(days<=stop)];r,nav,tr,gaps=account(eng,close,rawclose,bycode,g,dd,div,F.market,rates,label)
            v=np.r_[10000,nav.value.to_numpy()];d=v/np.maximum.accumulate(v)-1;bottom=int(d.argmin());peak=int(np.flatnonzero(v[:bottom+1]==v[:bottom+1].max())[-1]);r['peak_to_trough_trading_days']=bottom-peak
            r.update(pool=pool,rule='可用配对敏感性',fee_case='标准费用',requested_start=start,coverage='complete');rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'missing_pair_sensitivity_metrics.csv',index=False);print('MISSING_PAIR_AUDIT',len(rows),'accounts;all post2021Nov targets identical',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
