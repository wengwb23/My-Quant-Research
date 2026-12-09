"""After cash-recovery failures, test only gold defense timing; standalone gold history starts2013."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
import pandas as pd
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';GOLD=ROOT/'research/results/research_gold_cash_robustness_results';FIRST=ROOT/'research/results/research_cash_only_risk_budget_results';OUT=ROOT/'research/results/research_gold_exit_optimization_results'
CORE=['黄金月买周退','黄金周度双向'];PURE=['黄金常持对照','月频黄金趋势',*CORE]

def main():
    OUT.mkdir(exist_ok=True);base=pd.read_parquet(GOLD/'targets.parquet');base=base[base.rule.eq('原低波')];gs=pd.read_csv(GOLD/'gold_grid_signals.csv',parse_dates=['entry','signal']);gs=gs[gs.short.eq(20)&gs.long.eq(60)];B=gs.set_index('entry').breadth;catalog=pd.read_parquet(STORE/'catalog.parquet');gold=catalog[catalog.name.str.contains('黄金ETF|上海金ETF',na=False)];cs=sorted(set(base.code)|set(gold.ts_code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')};F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.);end=days[-1];weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last());nextday=dict(zip(days[:-1],days[1:]));plans=[];signals=[]
    def make_plan(pool,rule,months,buyhold_code=None):
        rows=[]
        for k,(entry,signal,code,high,stockrows) in enumerate(months):
            stop=months[k+1][0] if k+1<len(months) else end+pd.Timedelta(days=1);holding=False;checkpoints=[signal]+[d for d in days[(days>=entry)&(days<stop)] if d in weekends and d in nextday and nextday[d]<stop]
            for d in checkpoints:
                if nextday[d]>end:continue
                monthly=d==signal
                if not monthly and (high or rule in ['月频黄金趋势','黄金常持对照']):continue
                i=days.get_loc(d);R20=px.at[d,code]/px.iloc[i-20][code]-1;R60=px.at[d,code]/px.iloc[i-60][code]-1;known=bool(np.isfinite([R20,R60]).all());positive=known and R20>0 and R60>0
                before=holding
                if high:
                    chosen=stockrows[['code','weight']].copy();holding=False
                else:
                    if rule=='黄金常持对照':holding=True;active_code=buyhold_code
                    else:
                        active_code=code
                        if monthly:holding=bool(positive)
                        elif known:holding=bool(positive) if rule=='黄金周度双向' else bool(holding and positive)
                    if not monthly and holding==before:continue
                    chosen=pd.DataFrame([dict(code=active_code if holding else '510300.SH',weight=1. if holding else 0.)])
                chosen=chosen.assign(entry=nextday[d],signal=d,monthly_entry=entry,is_monthly=monthly,pool=pool,rule=rule);rows.extend(chosen.to_dict('records'));signals.append(dict(pool=pool,rule=rule,monthly_entry=entry,signal=d,entry=nextday[d],gold_code=code,high=high,known=known,return20=R20,return60=R60,hold_gold=holding,is_monthly=monthly))
        return rows
    for pool,z in base.groupby('pool'):
        months=[]
        for entry,g in z.groupby('entry'):
            s=gs[gs.entry.eq(entry)].iloc[0];months.append((entry,g.signal.iloc[0],s.code,bool(s.breadth>=.7),g))
        for rule in CORE:plans.extend(make_plan(pool,rule,months))
    # Independent gold-module comparison: all historical spot-gold ETFs, no market breadth or stock A branch.
    monthcal=pd.Series(days,index=days).groupby(days.to_period('M')).agg(['first','last']);puremonths=[]
    for period in monthcal.index:
        if period<pd.Period('2013-07') or period+1 not in monthcal.index:continue
        signal=monthcal.at[period,'last'];entry=monthcal.at[period+1,'first'];i=days.get_loc(signal);eligible=[]
        for row in gold.itertuples():
            listed=pd.to_datetime(row.list_date,errors='coerce');ended=pd.to_datetime(row.delist_date,errors='coerce');d=bycode[row.ts_code].reindex(days[i-60:i+1])
            if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal) or d.close.notna().sum()!=61 or not d.tail(20).vol.gt(0).all():continue
            eligible.append((float(d.tail(20).amount.mean()),row.ts_code))
        if eligible:
            code=sorted(eligible,key=lambda x:(-x[0],x[1]))[0][1];puremonths.append((entry,signal,code,False,None))
    assert puremonths;firstgold=puremonths[0][0];buyhold=puremonths[0][2]
    for rule in PURE:plans.extend(make_plan('黄金模块独立',rule,puremonths,buyhold))
    t=pd.DataFrame(plans);t.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(signals).to_csv(OUT/'gold_weekly_signal_audit.csv',index=False);assert t.signal.lt(t.entry).all()
    for (pool,rule),g in t[t.pool.ne('黄金模块独立')].groupby(['pool','rule']):
        high=set(B[B.ge(.7)].index);a=g[g.monthly_entry.isin(high)][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);b=base[base.pool.eq(pool)&base.entry.isin(high)][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);assert a.equals(b)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    actions=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());stopmap=dict(zip(ee,ee[1:]+[end]))
        for row in g[g.weight.gt(0)].itertuples():
            d=bycode[row.code];dd=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stopmap[row.entry])]
            for date in dd:actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=(row.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(row.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(actions).to_csv(OUT/'corporate_action_audit.csv',index=False);assert all(x['known'] for x in actions),[x for x in actions if not x['known']]
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('gold_exit_cash',path);eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);s=path.read_text(encoding='utf-8');assert s.count('max(5.,')==3 and s.count('*.0005')==3;s=s.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('gold_exit_stress');exec(compile(s,'gold_exit_stress.py','exec'),stress.__dict__);rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    oldm=pd.read_csv(FIRST/'account_metrics.csv');oldn=pd.read_parquet(FIRST/'named_period_nav.parquet');result=oldm.to_dict('records');curves=[oldn];trades=[];cache={};count=0;gaps=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        if pool!='黄金模块独立':jobs=oldm[oldm.pool.eq(pool)&oldm.rule.eq('黄金趋势20_60')].to_dict('records')
        else:
            ranges=[('黄金2013起至2025',str(firstgold.date()),'2025-12-31'),('黄金2013至2018',str(firstgold.date()),'2018-12-31'),('黄金2019至2025','2019-01-01','2025-12-31'),('黄金2020至2025','2020-01-01','2025-12-31'),('2026前五月','2026-01-01','2026-05-31'),('2026六月后','2026-06-01','2026-11-13'),('2026全年截至冻结日','2026-01-01','2026-11-13')]+[(f'{y}独立',f'{y}-01-01',f'{y}-12-31') for y in range(2014,2026)];jobs=[dict(account=a,requested_start=b,requested_end=c,kind='黄金独立模块',fee_case='标准费用',coverage='complete') for a,b,c in ranges]
        for job in jobs:
            if job['coverage']!='complete':result.append(dict(job,pool=pool,rule=rule));continue
            dd=days[(days>=pd.Timestamp(job['requested_start']))&(days<=pd.Timestamp(job['requested_end']))];first=g.loc[g.monthly_entry.ge(dd[0]),'monthly_entry'].min();hh=g[g.monthly_entry.ge(first)];key=(pool,rule,str(dd[0]),str(dd[-1]),job['fee_case'])
            if key not in cache:
                engine=eng if job['fee_case']=='标准费用' else stress;r,nav,tr,missing=account(engine,close,rawclose,bycode,hh,dd,div,F.market,rates,job['account']);v=np.r_[10000,nav.value];draw=v/np.maximum.accumulate(v)-1;bt=int(draw.argmin());pk=int(np.flatnonzero(v[:bt+1]==v[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk;cache[key]=(r,nav,tr);count+=1;gaps.extend(missing.assign(pool=pool,rule=rule,account=job['account']).to_dict('records'))
            r,nav,tr=cache[key];a=dict(r);a.update(pool=pool,rule=rule,account=job['account'],kind=job['kind'],requested_start=job['requested_start'],requested_end=job['requested_end'],fee_case=job['fee_case'],coverage='complete');result.append(a)
            if not job['kind'].startswith('季度'):
                curves.append(nav.reset_index()[['date','value','cash','receivable']].assign(pool=pool,rule=rule,account=job['account'],fee_case=job['fee_case']))
                if len(tr):trades.append(tr.assign(pool=pool,rule=rule,account=job['account'],fee_case=job['fee_case']))
        print('GOLD_EXIT_OPT',pool,rule,'new_accounts',count,flush=True)
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'named_period_nav.parquet',index=False);pd.concat(trades).to_parquet(OUT/'new_named_period_trades.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account']).to_csv(OUT/'held_price_gaps.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-26',quote_cutoff='2026-11-13 frozen',stage='Exploratory second stage after cashonlyriskbudget candidates fail;notpreregistered ornewOOS',core_rules=CORE,pure_rules=PURE,pure_start=str(firstgold.date()),initial_buyhold_gold=buyhold,meaning='Keep monthlyA;lowB onlygold/cash,no stockrecovery;monthlyentryweeklyexit versus weeklytwoway20/60;no threshold tuning',gold_universe=len(gold),cost='.0005min5;stress.001min10;10000CNY;100shares;ETFstamp0;cash0interest',new_unique_cash_runs=count,no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
