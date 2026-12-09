"""Transparent gold allocation controls after exit-timing exploration; no new signal thresholds."""
from pathlib import Path
import sys,json,importlib.util
import pandas as pd
import numpy as np
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';GOLD=ROOT/'research/results/research_gold_cash_robustness_results';OUT=ROOT/'research/results/research_gold_exit_optimization_results';MODELS={'低广度黄金常持':1.,'低广度半仓黄金':.5}

def main():
    base=pd.read_parquet(GOLD/'targets.parquet');base=base[base.rule.eq('原低波')];gs=pd.read_csv(GOLD/'gold_grid_signals.csv',parse_dates=['entry','signal']);gs=gs[gs.short.eq(20)&gs.long.eq(60)].set_index('entry');plans=[]
    for (pool,entry),g in base.groupby(['pool','entry']):
        s=gs.loc[entry]
        for rule,budget in MODELS.items():
            z=g[['code','weight']].copy() if s.breadth>=.7 else pd.DataFrame([dict(code=s.code,weight=budget)]);plans.extend(z.assign(entry=entry,signal=g.signal.iloc[0],monthly_entry=entry,pool=pool,rule=rule).to_dict('records'))
    t=pd.DataFrame(plans);t.to_parquet(OUT/'simple_gold_control_targets.parquet',index=False);cs=sorted(set(t.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True);bycode={c:z.set_index('date') for c,z in raw.groupby('ts_code')};F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('simple_gold_controls',path);eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);s=path.read_text(encoding='utf-8');assert s.count('max(5.,')==3 and s.count('*.0005')==3;s=s.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('simple_gold_stress');exec(compile(s,'simple_gold_stress.py','exec'),stress.__dict__);rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');old=pd.read_csv(ROOT/'research/results/research_historical_scope_audit_results/account_metrics.csv');results=[];curves=[];cache={};count=0
    for (pool,rule),g in t.groupby(['pool','rule']):
        for job in old[old.pool.eq(pool)&old.rule.eq('黄金趋势20_60')].itertuples():
            if job.coverage!='complete':results.append(dict(pool=pool,rule=rule,account=job.account,requested_start=job.requested_start,requested_end=job.requested_end,fee_case=job.fee_case,coverage=job.coverage,kind=job.kind));continue
            dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))];first=g.loc[g.monthly_entry.ge(dd[0]),'monthly_entry'].min();hh=g[g.monthly_entry.ge(first)];key=(pool,rule,str(dd[0]),str(dd[-1]),job.fee_case)
            if key not in cache:
                r,nav,tr,gaps=account(eng if job.fee_case=='标准费用' else stress,close,rawclose,bycode,hh,dd,div,F.market,rates,job.account);v=np.r_[10000,nav.value];d=v/np.maximum.accumulate(v)-1;bt=int(d.argmin());pk=int(np.flatnonzero(v[:bt+1]==v[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk;cache[key]=(r,nav);count+=1
            r,nav=cache[key];a=dict(r);a.update(pool=pool,rule=rule,account=job.account,kind=job.kind,requested_start=job.requested_start,requested_end=job.requested_end,fee_case=job.fee_case,coverage='complete');results.append(a)
            if not job.kind.startswith('季度'):curves.append(nav.reset_index()[['date','value','cash','receivable']].assign(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case))
        print('SIMPLE_GOLD',pool,rule,'new',count,flush=True)
    pd.DataFrame(results).to_csv(OUT/'simple_gold_control_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'simple_gold_control_nav.parquet',index=False);(OUT/'simple_gold_control_protocol.json').write_text(json.dumps(dict(stage='postfailure asset-allocation controls,exploratory notOOS',models=MODELS,new_cash_runs=count,highA_unchanged=True,cutoff='2026-11-13',no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
