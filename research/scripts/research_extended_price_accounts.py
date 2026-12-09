"""Frozen longer-history mechanism controls; research only, no live changes."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
import pandas as pd
from review_strategy_2026 import ledger as reference_ledger,metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_extended_price_history_results'
STORE=ROOT/'data/etf_full_history_2010'

def main():
    spec=importlib.util.spec_from_file_location('extended_account_engine',OUT/'account_engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    targets=pd.read_parquet(OUT/'targets.parquet');targets=targets[targets.entry.ge('2019-01-01')].copy();reps=pd.read_parquet(OUT/'industry_representatives.parquet')
    catalog=pd.read_parquet(STORE/'catalog.parquet').drop_duplicates('ts_code').set_index('ts_code')
    gm=catalog[catalog.name.str.contains('黄金',na=False)&~catalog.name.str.contains('股票',na=False)]
    cal0=pd.read_parquet(STORE/'trade_calendar.parquet');all_days=pd.DatetimeIndex(pd.to_datetime(cal0.loc[cal0.is_open.astype(int).eq(1),'cal_date'])).sort_values()
    gp=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in gm.index if (STORE/f'daily/{c}.parquet').exists()])
    gx=gp.pivot(index='date',columns='ts_code',values='adj_close').reindex(all_days);ga=gp.pivot(index='date',columns='ts_code',values='amount').reindex(all_days).rolling(20).mean();goldrows=[]
    for signal in sorted(targets.signal.unique()):
        i=all_days.get_loc(signal);eligible=[]
        for c in gx:
            p=gx[c].iloc[i-60:i+1];a=ga.at[signal,c]
            if len(p)!=61 or not p.gt(0).all() or not a>=5000 or pd.to_datetime(gm.at[c,'list_date'])>signal:continue
            if pd.notna(gm.at[c,'delist_date']) and pd.to_datetime(gm.at[c,'delist_date'])<=signal:continue
            v=gx[c].pct_change(fill_method=None).iloc[i-19:i+1].std()
            if not np.isfinite(v) or v<=1e-12:continue
            r20=p.iloc[-1]/p.iloc[-21]-1;r60=p.iloc[-1]/p.iloc[0]-1
            eligible.append(dict(signal=signal,code=c,amount20=a,R20=r20,R60=r60,positive=bool(r20>0 and r60>0)))
        assert eligible,('Gold coverage',signal)
        goldrows.append(sorted(eligible,key=lambda z:(-z['amount20'],z['code']))[0])
    gold=pd.DataFrame(goldrows).set_index('signal');gold.to_csv(OUT/'extended_gold_signals.csv')
    plans=[]
    for scope in ['原720价格需求版','全目录价格需求版','全目录分类纠正版']:
        for entry,g in targets[targets.scope.eq(scope)].groupby('entry'):
            signal=g.signal.iloc[0];rr=reps[reps.scope.eq(scope)&reps.entry.eq(entry)].set_index('code');b=float(rr.breadth.iloc[0]);gg=gold.loc[signal]
            for rule in ['原配置','趋势留现金','趋势补黄金','趋势补黄金被动500','原篮子半仓黄金半仓']:
                z=g.copy()
                if rule in ['趋势留现金','趋势补黄金','趋势补黄金被动500'] and b<.7:
                    z['weight']=[w*(int(rr.at[c,'return20']>0)+int(rr.at[c,'return60']>0))/2 for c,w in zip(z.code,z.weight)]
                    complement=1-z.weight.sum()
                    if rule!='趋势留现金' and bool(gg.positive) and complement>1e-10:z=pd.concat([z,pd.DataFrame([dict(entry=entry,signal=signal,code=gg.code,weight=complement,scope=scope)])],ignore_index=True)
                if rule=='原篮子半仓黄金半仓':
                    z['weight']*=.5;z=pd.concat([z,pd.DataFrame([dict(entry=entry,signal=signal,code=gg.code,weight=.5,scope=scope)])],ignore_index=True)
                z['rule']=rule;plans.append(z)
    # Static simple control uses exactly the same execution dates as full catalog.
    for (scope,entry),g in targets[targets.scope.isin(['全目录价格需求版','全目录分类纠正版'])].groupby(['scope','entry']):
        signal=g.signal.iloc[0]
        for c in ['510300.SH',gold.loc[signal,'code']]:plans.append(pd.DataFrame([dict(entry=entry,signal=signal,code=c,weight=.5,scope=scope,rule='沪深300半仓黄金半仓')]))
    t=pd.concat(plans,ignore_index=True);t.to_parquet(OUT/'account_targets.parquet',index=False)
    codes=sorted(set(t.code)|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');raw.date=pd.to_datetime(raw.date)
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();end=pd.Timestamp('2026-11-13');days=days[(days>=pd.Timestamp('2014-01-01'))&(days<=end)]
    rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date)
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    SPLITS[('512040.SH','20231011')]=2.
    # Reconcile actions anywhere a positive target could remain held. No exclusion by outcomes.
    actions=[];unresolved=[];raw_by_code={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    for (scope,rule),g in t.groupby(['scope','rule']):
        ee=sorted(pd.Timestamp(x) for x in g.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in g[g.weight.gt(0)].itertuples():
            d=raw_by_code[row.code];changes=d.adj_factor.diff().abs().gt(1e-9);ds=d.index[changes&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in ds:
                known=(row.code,date.strftime('%Y%m%d')) in SPLITS or ((div.ts_code.eq(row.code))&div.ex_date.eq(date)).any();actions.append(dict(scope=scope,rule=rule,code=row.code,date=date,known=known))
                if not known:unresolved.append((row.code,str(date.date())))
    pd.DataFrame(actions).to_csv(OUT/'held_action_audit.csv',index=False)
    if unresolved:raise ValueError(('Reconcile official corporate actions first',sorted(set(unresolved))))
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    market=raw[raw.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    rows=[];paths=[];bridges=[];gaprows=[];traderows=[];coverage=pd.read_csv(OUT/'monthly_coverage.csv',parse_dates=['entry','signal']);check=[]
    windows=[('2010请求','2010-01-01'),('连续2019起','2019-01-01'),('近五年',str((end-pd.DateOffset(years=5)).date())),('近三年',str((end-pd.DateOffset(years=3)).date())),('近一年',str((end-pd.DateOffset(years=1)).date())),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2014,2027)]
    for (scope,rule),g in t.groupby(['scope','rule']):
        for label,start in windows:
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end
            cv=coverage[coverage.scope.eq(scope)&coverage.entry.between(start,stop)];bad=cv[cv.status.ne('ok')]
            if label=='2010请求' or len(bad):
                rows.append(dict(scope=scope,rule=rule,account=label,requested_start=start,end=str(stop.date()),coverage='insufficient_signal_history',missing_months=len(bad),net_return=np.nan));continue
            dd=days[(days>=pd.Timestamp(start))&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])].copy();cs=sorted(hh.code.unique())
            # Zero weights still signal a scheduled liquidation; their denominator must be observable.
            for x in hh.itertuples():
                if not pd.notna(rawclose.at[x.entry,x.code]) or rawclose.at[x.entry,x.code]<=0:raise ValueError(('Missing real execution price',scope,rule,x.entry,x.code))
            pp={c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs}
            nav,trades,pnl,pos=engine.ledger(pp,hh,dd,div,passive_band=500. if rule=='趋势补黄金被动500' else 0.)
            if trades.empty:raise ValueError(('No actual trade',scope,rule,label))
            r=metrics(nav,trades,market,rates,label);r.update(scope=scope,rule=rule,requested_start=start,coverage='complete',first_signal=str(hh.signal.min().date()),first_trade=str(trades.date.min().date()),target_etfs=hh.loc[hh.weight.gt(0),'code'].nunique(),actual_etfs=trades.code.nunique(),planned_rebalance_dates=hh.entry.nunique())
            r['rebalance_per_year']=r['rebalance_days']*365.25/(dd[-1]-dd[0]).days
            rows.append(r);traderows.append(trades.assign(scope=scope,rule=rule,account=label))
            paths.extend(dict(scope=scope,rule=rule,account=label,date=d,value=v) for d,v in nav.value.items())
            p=pnl.copy();p['asset']=np.where(p.code.isin(gold.code),'gold','stock');con=p.groupby('asset').pnl.sum();tf=trades.copy();tf['asset']=np.where(tf.code.isin(gold.code),'gold','stock');fees=tf.groupby('asset').fee.sum()
            assert np.isclose(p.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6)
            pos['asset']=np.where(pos.code.isin(gold.code),'gold','stock');exposures=pos.assign(weight=pos.value/pos.date.map(nav.value)).groupby('asset').weight.sum()/len(dd)
            for asset in ['stock','gold']:bridges.append(dict(scope=scope,rule=rule,account=label,asset=asset,net_pnl=con.get(asset,0.),fees=fees.get(asset,0.),gross_pnl=con.get(asset,0.)+fees.get(asset,0.),average_weight=exposures.get(asset,0.)))
            missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],dtype=bool)]
            gaprows.extend(dict(scope=scope,rule=rule,account=label,date=x.date,code=x.code) for x in missing.itertuples())
            # Full daily equality against independent unchanged reference for two key accounts.
            if scope=='全目录分类纠正版' and rule in ['原配置','趋势补黄金'] and label=='近一年':
                rn,rt,_,_=reference_ledger(pp,hh,dd,div);assert np.allclose(rn.value,nav.value,atol=1e-6);assert np.isclose(rt.fee.sum(),trades.fee.sum());check.append(dict(scope=scope,rule=rule,account=label,all_daily_values_equal=True))
            print('ACCOUNT',scope,rule,label,round(r['net_return'],5),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(paths).to_parquet(OUT/'account_nav.parquet',index=False);pd.DataFrame(bridges).to_csv(OUT/'account_asset_bridge.csv',index=False);pd.concat(traderows,ignore_index=True).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaprows,columns=['scope','rule','account','date','code']).to_csv(OUT/'held_price_gap_audit.csv',index=False)
    (OUT/'account_checks.json').write_text(json.dumps(dict(reference_checks=check,commission=.0005,min_fee=5,stamp=0,capital=10000,lot=100,terminal_sale=False,cash_interest=0,rf='lagged historical ChinaBond 1y',no_live_change=True,no_new_OOS=True,mark_gaps='Last observed close only for valuation, never manufactured scheduled execution prices',end=str(end.date())),ensure_ascii=False,indent=2))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
