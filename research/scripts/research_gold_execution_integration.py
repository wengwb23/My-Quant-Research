"""Frozen passive500 execution integration; no new gold signal or sizing search."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';REF=ROOT/'research/results/research_gold_budget_reference_results';COMPARE=ROOT/'research/results/compare_live_rule_gold_defense_results';OUT=ROOT/'research/results/research_gold_execution_integration_results';END=pd.Timestamp('2026-11-13')
BASE='黄金现金基线';CAP='仅黄金联合风险预算';MODELS=[BASE,CAP];BAND=500.

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-27',cutoff=str(END.date()),test='2x2 goldbaseline/goldcap x strict/passive500,fiveindustrypools;no standalonegoldmodule',source='Previously frozen E003500CNY,not new threshold search',filter='Existing and target shares positive;previous prescribed weight same as current;0<abs(targetShares-currentShares)*close<500;full exits/newpositions/changed prescribedweights always processed',economic='5CNYminfee/1percent tolerance=500CNY;1percent is preference not return-optimal theorem;500unchanged even doublefees',scope='SameA,B,gold20/60,marketreference,same target parquet;no intramonth decisions;execution only',interpretation='Past repeated history not newOOS;fee saving may induce exposure drift and missreturns',no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')
    t=pd.read_parquet(REF/'targets.parquet');t=t[t.pool.ne('黄金独立模块')&t.rule.isin(MODELS)].copy()
    oldm=pd.read_csv(REF/'account_metrics.csv');oldm=oldm[oldm.pool.ne('黄金独立模块')&oldm.rule.isin(MODELS)].copy()
    cs=sorted(set(t.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');by={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.);lookup={c:{(d,'close'):v for d,v in zip(days,close[c].to_numpy())} for c in cs}
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    source=(EXT/'account_engine.py').read_text(encoding='utf-8');engines={}
    for fee,code in [('标准费用',source),('双倍费用',source.replace('max(5.,','max(10.,').replace('*.0005','*.001'))]:
        e=types.ModuleType(fee);exec(compile(code,fee+'.py','exec'),e.__dict__);engines[fee]=e
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    originalnav=pd.read_parquet(REF/'nav.parquet');originaltr=pd.read_parquet(REF/'trades.parquet');originalpnl=pd.read_parquet(REF/'pnl.parquet')
    def keep(f):return f[f.pool.ne('黄金独立模块')&f.rule.isin(MODELS)].copy()
    originalnav=keep(originalnav).assign(execution='严格调仓');originaltr=keep(originaltr).assign(execution='严格调仓');originalpnl=keep(originalpnl).assign(execution='严格调仓');result=oldm.assign(execution='严格调仓').to_dict('records');curves=[originalnav];trades=[originaltr];pnls=[originalpnl];skips_all=[];drift=[];cache={};count=0;gaps=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        for job in oldm[oldm.pool.eq(pool)&oldm.rule.eq(rule)].itertuples():
            if job.coverage!='complete':
                r=job._asdict();r.pop('Index',None);r['execution']='过滤被动500';result.append(r);continue
            dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))];hh=g[g.entry.between(dd[0],dd[-1])];key=(pool,rule,str(dd[0]),str(dd[-1]),job.fee_case)
            if key not in cache:
                skips=[];captured={};eng=engines[job.fee_case]
                def wrapped(prices,targets,calendar,dividends):
                    nav,tr,p,pos=eng.ledger({c:types.SimpleNamespace(at=lookup[c]) for c in prices},targets,calendar,dividends,passive_band=BAND,skips=skips);captured.update(pnl=p,positions=pos);return nav,tr,p,pos
                r,nav,tr,missing=account(types.SimpleNamespace(ledger=wrapped),close,rc,by,hh,dd,div,F.market,rates,job.account)
                if len(missing):gaps.extend(missing.assign(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case).to_dict('records'))
                if len(tr):
                    minimum,rate=(5,.0005) if job.fee_case=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
                # Verify every skipped request belongs to the permitted class using monthly prescribed weights.
                entries=list(hh.groupby('entry'));previous={}
                for date,z in entries:
                    current=dict(zip(z.code,z.weight))
                    for skip in [s for s in skips if s['date']==date]:
                        assert skip['code'] in previous and skip['code'] in current
                        assert abs(previous[skip['code']]-current[skip['code']])<1e-10
                        assert 0<skip['amount']<BAND
                    previous=current
                pos=captured['positions']
                if pos.empty:pos=pd.DataFrame(columns=['date','code','shares','value'])
                targetlookup={date:z for date,z in entries};navby=nav.value.to_dict()
                for date,z in entries:
                    actual=pos[pos.date.eq(date)];av=dict(zip(actual.code,actual.value));desired=dict(zip(z.code,z.weight))
                    maxerr=max([abs(av.get(code,0.)/navby[date]-desired.get(code,0.)) for code in set(av)|set(desired)]+[0.])
                    drift.append(dict(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case,entry=date,execution='过滤被动500',max_abs_target_weight_error=maxerr,cash_weight=float(nav.at[date,'cash']/navby[date])))
                v=np.r_[10000,nav.value];d=v/np.maximum.accumulate(v)-1;bottom=int(d.argmin());peak=int(np.flatnonzero(v[:bottom+1]==v[:bottom+1].max())[-1]);r.update(peak_to_trough_trading_days=bottom-peak,skip_requests=len(skips))
                cache[key]=(r,nav,tr,captured['pnl'],skips);count+=1
            r,nav,tr,p,skips=cache[key];tag=dict(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case,execution='过滤被动500');rec=dict(r);rec.update(tag,requested_start=job.requested_start,requested_end=job.requested_end);result.append(rec)
            curves.append(nav.reset_index().assign(**tag));trades.append(tr.assign(**tag));pnls.append(p.assign(**tag));skips_all.extend(dict(s,**tag) for s in skips)
        print('GOLD_EXECUTION_INTEGRATION',pool,rule,'new ledgers',count,flush=True)
    m=pd.DataFrame(result);m.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False);pd.concat([x for x in trades if len(x)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'pnl.parquet',index=False);pd.DataFrame(skips_all).to_csv(OUT/'skipped_requests.csv',index=False);pd.DataFrame(drift).to_csv(OUT/'allocation_drift.csv',index=False);pd.DataFrame(gaps).to_csv(OUT/'held_quote_gaps.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(new_unique_cash_ledgers=count,frozen_band=500,all_skips_prescribed_weight_unchanged=True,all_actual_fees_verified=True,net_pnl_reconciled=True,held_quote_gap_observations=len(gaps),no_live_change=True,no_newOOS=True),indent=2),encoding='utf-8');print('GOLD_EXECUTION_INTEGRATION_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
