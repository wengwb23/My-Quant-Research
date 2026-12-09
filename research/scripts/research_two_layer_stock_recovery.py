"""Separate monthly gold defense from observable stock recovery; retain failed re-entry controls."""
from pathlib import Path
import sys,json,importlib.util,hashlib
import numpy as np
import pandas as pd
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010'
EXT=ROOT/'research/results/research_extended_price_history_results'
PREV=ROOT/'research/results/research_gold_cash_robustness_results'
OUT=ROOT/'research/results/research_two_layer_stock_recovery_results'
RULES=['月频价格恢复','周频价格恢复','周频价格扩散双向','周频价格扩散单向']

def main():
    OUT.mkdir(exist_ok=True);end=pd.Timestamp('2026-11-13')
    oldt=pd.read_parquet(PREV/'targets.parquet');base=oldt[oldt.rule.eq('原低波')].copy();defense=oldt[oldt.rule.eq('黄金趋势20_60')].copy()
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2019-01-01')].copy();B=reps.groupby('entry').breadth.first();gs=pd.read_csv(PREV/'gold_grid_signals.csv',parse_dates=['entry','signal']);gs=gs[gs.short.eq(20)&gs.long.eq(60)]
    codes=sorted(set(reps.code)|set(oldt.code)|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);vol=raw.pivot(index='date',columns='ts_code',values='vol').reindex(days);close=rawclose.ffill().fillna(0.)
    # Completed exchange weeks, next trading close only; no same-close signal fill.
    weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last());nextday=dict(zip(days[:-1],days[1:]));signal_rows=[];cache={}
    for entry,z in reps.groupby('entry'):
        signal=z.signal.iloc[0];following=B.index[B.index>entry];stop=following.min() if len(following) else end+pd.Timedelta(days=1);cs=z.code.to_list()
        checkpoints=[signal]+[d for d in days[(days>=entry)&(days<stop)] if d in weekends and d in nextday and nextday[d]<stop]
        for d in checkpoints:
            i=days.get_loc(d);R=adj.loc[d,['510300.SH','510500.SH']]/adj.iloc[i-20][['510300.SH','510500.SH']]-1;assert R.notna().all();price=bool(R.gt(0).all())
            now=adj.loc[d,cs]/adj.iloc[i-20][cs]-1;before=adj.iloc[i-5][cs]/adj.iloc[i-25][cs]-1;valid=now.notna()&before.notna();known=bool(valid.all());diff=float((now[valid].gt(0).astype(int)-before[valid].gt(0).astype(int)).mean()) if valid.any() else np.nan
            row=dict(month_entry=entry,signal=d,execution=nextday[d],monthly_signal=d==signal,breadth=B.at[entry],R300_20=R.iloc[0],R500_20=R.iloc[1],price_positive=price,diffusion5=diff,diffusion_known=known,diffusion_positive=bool(known and diff>0),representatives=len(cs),paired_valid=int(valid.sum()))
            cache[entry,d]=row;signal_rows.append(row)
    signals=pd.DataFrame(signal_rows);signals.to_csv(OUT/'observable_recovery_signals.csv',index=False)
    plans=[];events=[];deferred=[]
    for pool,g in base.groupby('pool'):
        entries=sorted(g.entry.unique());desired={r:[] for r in RULES}
        for entry in entries:
            entry=pd.Timestamp(entry);stock=g[g.entry.eq(entry)][['entry','signal','code','weight']];defend=defense[defense.pool.eq(pool)&defense.entry.eq(entry)][['entry','signal','code','weight']];monthly_signal=stock.signal.iloc[0];high=B.at[entry]>=.7;state={r:False for r in RULES}
            checkpoints=signals[signals.month_entry.eq(entry)].sort_values('signal')
            for row in checkpoints.itertuples():
                if row.execution>end:continue
                if high and not row.monthly_signal:continue
                for rule in RULES:
                    if rule=='月频价格恢复' and not row.monthly_signal:continue
                    before_state=state[rule]
                    if high:use_stock=True
                    elif rule in ['月频价格恢复','周频价格恢复']:use_stock=row.price_positive
                    elif before_state:use_stock=True if rule=='周频价格扩散单向' else row.price_positive
                    else:use_stock=bool(row.price_positive and row.diffusion_positive)
                    state[rule]=use_stock
                    if not row.monthly_signal and use_stock==before_state:continue
                    chosen=(stock if use_stock else defend).copy();chosen['entry']=row.execution;chosen['signal']=row.signal;chosen['monthly_entry']=entry;chosen['is_monthly']=row.monthly_signal;chosen['stock_recovery']=bool(use_stock and not high)
                    desired[rule].extend(chosen.to_dict('records'));events.append(dict(pool=pool,rule=rule,monthly_entry=entry,signal=row.signal,planned_execution=row.execution,is_monthly=row.monthly_signal,high_breadth=high,stock_recovery=bool(use_stock and not high),price_positive=row.price_positive,diffusion_positive=row.diffusion_positive,diffusion_known=row.diffusion_known))
        # Execution-only deferrals: attempt each day; a new scheduled target supersedes an unfilled old target.
        for rule,rows in desired.items():
            d=pd.DataFrame(rows);schedule={day:z for day,z in d.groupby('entry')};pending=None;last_codes=set()
            for day in days[(days>=min(entries))&(days<=end)]:
                if day in schedule:pending=schedule[day].copy()
                if pending is None:continue
                needed=last_codes|set(pending.loc[pending.weight.gt(0),'code']);ok=all(pd.notna(rawclose.at[day,c]) and vol.at[day,c]>0 for c in needed)
                if not ok:
                    deferred.append(dict(pool=pool,rule=rule,attempt_date=day,signal=pending.signal.iloc[0],codes=','.join(sorted(needed))));continue
                pending['entry']=day;plans.extend(pending.assign(pool=pool,rule=rule).to_dict('records'));last_codes=set(pending.loc[pending.weight.gt(0),'code']);pending=None
    targets=pd.DataFrame(plans);targets.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(events).to_csv(OUT/'intended_allocation_events.csv',index=False);pd.DataFrame(deferred,columns=['pool','rule','attempt_date','signal','codes']).to_csv(OUT/'execution_deferrals.csv',index=False)
    assert targets.signal.lt(targets.entry).all();assert targets.groupby(['pool','rule','entry']).weight.sum().le(1+1e-10).all()
    protocol=dict(cutoff='2026-11-13 frozen',rules=RULES,price='CSI300 and CSI500 ETFs trailing20session total adjusted returns both strictly positive',diffusion='Same current month frozen full-industry representative set: fraction R20>0 today minus fraction R20>0 five sessions ago; all paired endpoints required; unknown blocks new entry but not used as zero',monthly='stock five lowvol ETFs frozen at original month signal; equal20%, no new ranking; highB unchanged original A',weekly='completed week checkpoint, next tradingclose; monthly reset always; no passive rebalance when state unchanged',confirmation='diffusion positive required only for entry; two-way exit if joint-price confirmation fails, not merely because diffusion slows; one-way control holds stock until monthly reset',defense='same goldETF and20/60 trend fixed at original monthly signal;weekly exit returns to that month gold/cash defense, not newly optimised gold',execution='all old/new intended active assets need actual quotes and positive volume; otherwise defer entire transition and retry nextsession; new plan supersedes older pending plan',independent_account_start='start cash; do not adopt intra-month recovery events until first monthly allocation on/after account requested start',cost='10000CNY,100shares,eachside.0005min5;stress.001min10;ETFstamp0;cash0interest;no terminal sale',no_live_change=True,no_new_OOS=True,source_hash=hashlib.sha256((PREV/'targets.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    # Include every intramonth target interval, not just monthly action dates.
    actions=[]
    for (pool,rule),z in targets.groupby(['pool','rule']):
        ee=sorted(z.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in z[z.weight.gt(0)].itertuples():
            d=bycode[row.code];dates=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dates:actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=(row.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(row.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(actions).to_csv(OUT/'corporate_actions.csv',index=False);assert all(x['known'] for x in actions),[x for x in actions if not x['known']]
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('recovery_cash',path);engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine);source=path.read_text(encoding='utf-8');assert source.count('max(5.,')==3 and source.count('*.0005')==3;source=source.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('recovery_double_fee');exec(compile(source,'recovery_double_fee.py','exec'),stress.__dict__)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    oldm=pd.read_csv(PREV/'account_metrics.csv');oldn=pd.read_parquet(PREV/'account_nav.parquet');oldtr=pd.read_parquet(PREV/'account_trades.parquet');controls=['原低波','低广度空仓','黄金趋势20_60'];result=oldm[oldm.rule.isin(controls)].to_dict('records');curves=[oldn[oldn.rule.isin(controls)]];tapes=[oldtr[oldtr.rule.isin(controls)]];gaps=[];new_count=0
    windows=[('连续2020起','2020-01-01'),('近五年','2021-11-13'),('近三年','2023-11-13'),('近一年','2025-11-13'),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    for (pool,rule),z in targets.groupby(['pool','rule']):
        jobs=[(a,b,'标准费用',engine) for a,b in windows];result.append(dict(pool=pool,rule=rule,account='2010请求',requested_start='2010-01-01',coverage='insufficient_common_history',fee_case='标准费用'))
        if pool=='动态全行业':jobs.extend([('连续2019起','2019-01-01','标准费用',engine),('2019','2019-01-01','标准费用',engine)])
        else:result.append(dict(pool=pool,rule=rule,account='连续2019起',requested_start='2019-01-01',coverage='cohort_not_defined_until2020',fee_case='标准费用'))
        if rule!='月频价格恢复':jobs.extend([(a,b,'双倍费用',stress) for a,b in windows if a in ['近五年','近三年','近一年','六月起']])
        for label,start,fee_case,eng in jobs:
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)];monthly=base.loc[base.pool.eq(pool)&base.entry.ge(dd[0]),'entry'];first=monthly.min();zz=z[z.monthly_entry.ge(first)]
            r,nav,tr,missing=account(eng,close,rawclose,bycode,zz,dd,div,F.market,rates,label);r.update(pool=pool,rule=rule,fee_case=fee_case,requested_start=start);result.append(r);curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label,fee_case=fee_case));gaps.extend(missing.assign(pool=pool,rule=rule,account=label,fee_case=fee_case).to_dict('records'))
            if len(tr):tapes.append(tr.assign(pool=pool,rule=rule,account=label,fee_case=fee_case))
            new_count+=1
        print('TWO_LAYER_ACCOUNT',pool,rule,'new',new_count,flush=True)
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat(tapes).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account','fee_case']).to_csv(OUT/'held_price_gaps.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(new_accounts=new_count,signal_before_execution=True,stock_selection_frozen_monthly=True,all_cash_ledgers_reconciled=True,all_executions_real_quotes=True,deferred_attempts=len(deferred),no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
