"""Mandatory dual-capital assessment of S001, gold defense, gold cap and passive500."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';PREV=ROOT/'research/results/compare_live_rule_gold_defense_results';EXEC=ROOT/'research/results/research_gold_execution_integration_results';OUT=ROOT/'research/results/research_dual_capital_strategy_audit_results';END=pd.Timestamp('2026-11-13')
ORIG='原广度择势';GOLD='黄金现金基线';CAP='仅黄金风险限仓';LIVE='实盘归档池';FULL='全目录动态池';CAPITALS=[10000,100000]

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-27',capital=CAPITALS,policy='Each interval/year/stress separately executed from actual startingcapital;fixed500band unchanged;minimumcommissionnot scaled',cutoff=str(END.date()),reason='Frozen common data,not latest;new mandate comparison',models=[ORIG,GOLD,CAP],executions='Strict all;passive500 onlyGOLD/CAP,not alterliveS001',scope='Two primary actualarchive/fullpools plus three fixedcohorts;same archived target parquet',comparison='Legacycashrules actual brokerPnL not supplied;simulation only',cost='.0005min5;double.001min10;adverse addsone sessiondelay andbuy+15bp/sell-15bp;ETFstamp0;lot100;cash0interest',no_live_change=True,no_newOOS=True),ensure_ascii=False,indent=2),encoding='utf-8')
    targets=pd.read_parquet(PREV/'targets.parquet');codes=sorted(set(targets.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.);lookup={c:{(d,'close'):v for d,v in zip(days,close[c].to_numpy())} for c in codes}
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    source=(EXT/'account_engine.py').read_text(encoding='utf-8');assert source.count('cash=10000.')==1 and source.count('lastvalue=10000.')==1
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    engines={}
    for capital in CAPITALS:
        text=source.replace('cash=10000.',f'cash={capital}.').replace('lastvalue=10000.',f'lastvalue={capital}.')
        doubled=text.replace('max(5.,','max(10.,').replace('*.0005','*.001');anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])";assert doubled.count(anchor)==1
        adverse=doubled.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace("daily[c]-=fee;trades.append","daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
        for fee,s in [('标准费用',text),('双倍费用',doubled),('双费_延迟一日_双边15bp',adverse)]:
            eng=types.ModuleType(f'capital_{capital}_{fee}');exec(compile(s,fee+'.py','exec'),eng.__dict__);engines[capital,fee]=eng
    def run(g,dd,capital,execution,fee,label):
        hh=g[g.entry.between(dd[0],dd[-1])].copy()
        if fee.startswith('双费_'):
            hh['entry']=hh.entry.map(dict(zip(days[:-1],days[1:])));hh=hh[hh.entry.le(dd[-1])]
        cs=sorted(hh.code.unique());eng=engines[capital,fee];skips=[]
        assert hh.signal.lt(hh.entry).all()
        nav,tr,p,pos=eng.ledger({c:types.SimpleNamespace(at=lookup[c]) for c in cs},hh,dd,div,passive_band=500 if execution=='过滤被动500' else 0,skips=skips)
        assert np.isclose(p.pnl.sum(),nav.value.iloc[-1]-capital,atol=1e-6)
        if tr.empty:tr=pd.DataFrame(columns=['date','code','shares','price','amount','fee','side','terminal']);tr.date=pd.to_datetime(tr.date);tr.terminal=tr.terminal.astype(bool)
        if pos.empty:pos=pd.DataFrame(columns=['date','code','shares','value'])
        if len(tr):
            minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
            actual=np.array([rc.at[d,c] for d,c in zip(tr.date,tr.code)]);assert np.isfinite(actual).all() and all(by[c].at[d,'vol']>0 for d,c in zip(tr.date,tr.code))
            if fee.startswith('双费_'):actual*=np.where(tr.side.eq('buy'),1.0015,.9985)
            assert np.allclose(tr.price,actual)
        if len(pos):assert all(pd.notna(rc.at[d,c]) for d,c in zip(pos.date,pos.code))
        scale=10000/capital;v=nav.copy();v.value*=scale;tt=tr.copy()
        for c in ['amount','fee']:tt[c]=pd.to_numeric(tt[c])*scale
        r=metrics(v,tt,F.market,rates,label);r.update(capital=capital,final=float(nav.value.iloc[-1]),fees=float(tr.fee.sum()),first_signal=str(hh.signal.min().date()),first_trade=str(tr.date.min().date()) if len(tr) else None,actual_etfs=tr.code.nunique(),planned_rebalance_dates=hh.entry.nunique(),skip_requests=len(skips),initial_build_days=1 if len(tr) else 0)
        if nav.value.pct_change().std()<1e-12:r['sharpe']=np.nan;r['sharpe_status']='zero_portfolio_volatility'
        curve=np.r_[capital,nav.value];draw=curve/np.maximum.accumulate(curve)-1;bt=int(draw.argmin());pk=int(np.flatnonzero(curve[:bt+1]==curve[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk
        if np.isclose(r['max_drawdown'],0):
            for c in ['peak','trough','recovery','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']:r[c]=None
        drift=[]
        for date,z in hh.groupby('entry'):
            pp=pos[pos.date.eq(date)];av=dict(zip(pp.code,pp.value));w=dict(zip(z.code,z.weight));err=max([abs(av.get(c,0)/nav.at[date,'value']-w.get(c,0)) for c in set(av)|set(w)]+[0])
            drift.append(dict(entry=date,max_abs_target_weight_error=err,cash_weight=nav.at[date,'cash']/nav.at[date,'value']))
        return r,nav,tr,p,drift
    results=[];curves=[];trades=[];pnls=[];drifts=[];cache={};count=0
    for (pool,rule),g in targets.groupby(['pool','rule']):
        origin=g.entry.min();jobs=[('可得起点连续',origin,END),('历史截至2025',origin,pd.Timestamp('2025-12-31')),('共同2022至2025',pd.Timestamp('2022-01-01'),pd.Timestamp('2025-12-31')),('2026年内',pd.Timestamp('2026-01-01'),END),('2026前五月',pd.Timestamp('2026-01-01'),pd.Timestamp('2026-05-31')),('2026六月起',pd.Timestamp('2026-06-01'),END)]
        if pool in [LIVE,FULL] or origin.year==2020:jobs += [('2020至2025',pd.Timestamp('2020-01-01'),pd.Timestamp('2025-12-31')),('共同2020起连续',pd.Timestamp('2020-01-01'),END)]
        jobs += [(f'近{n}年',END-pd.DateOffset(years=n),END) for n in [5,3,1]]
        jobs += [(f'{y}独立',max(origin,pd.Timestamp(f'{y}-01-01')),min(END,pd.Timestamp(f'{y}-12-31'))) for y in range(origin.year,2027)]
        for execution in (['严格调仓'] if rule==ORIG else ['严格调仓','过滤被动500']):
            for capital in CAPITALS:
                results.append(dict(pool=pool,rule=rule,execution=execution,capital=capital,account='2010请求',requested_start='2010-01-01',requested_end=str(END.date()),fee_case='标准费用',coverage='真实同定义ETF历史不足'))
                for label,start,stop in jobs:
                    dd=days[(days>=start)&(days<=stop)]
                    if dd[0]<origin:
                        results.append(dict(pool=pool,rule=rule,execution=execution,capital=capital,account=label,requested_start=str(start.date()),requested_end=str(stop.date()),fee_case='标准费用',coverage='池或原规则当时不足'));continue
                    for fee in ['标准费用','双倍费用','双费_延迟一日_双边15bp']:
                        if fee!='标准费用' and not (pool in [LIVE,FULL] and label in ['2020至2025','2026年内']):continue
                        key=(pool,rule,execution,capital,str(dd[0]),str(dd[-1]),fee)
                        if key not in cache:cache[key]=run(g,dd,capital,execution,fee,label);count+=1
                        r,nav,tr,p,drift=cache[key];tag=dict(pool=pool,rule=rule,execution=execution,capital=capital,account=label,fee_case=fee);rec=dict(r);rec.update(tag,requested_start=str(start.date()),requested_end=str(stop.date()),coverage='complete');results.append(rec);curves.append(nav.reset_index().assign(**tag));trades.append(tr.assign(**tag));drifts.extend(dict(d,**tag) for d in drift)
                        if pool in [LIVE,FULL] and label in ['2020至2025','2026年内']:pnls.append(p.assign(**tag))
            print('DUAL_CAPITAL',pool,rule,execution,'unique ledgers',count,flush=True)
    m=pd.DataFrame(results);m.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False);pd.concat([x for x in trades if len(x)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'detail_pnl.parquet',index=False);pd.DataFrame(drifts).to_csv(OUT/'allocation_drift.csv',index=False)
    # Existing one-capital quarterly checks are reused; execute the other capital, not a rescaled NAV.
    oldquarter=pd.read_csv(EXEC/'quarterly_old_start_accounts.csv');oldquarter.rule=oldquarter.rule.replace({'仅黄金联合风险预算':CAP});oldquarter['fee_case']='标准费用';roll=oldquarter.to_dict('records');rollcount=0
    for (pool,rule),g in targets[targets.pool.isin([LIVE,FULL])&targets.rule.isin([GOLD,CAP])].groupby(['pool','rule']):
        for start in pd.date_range('2020-01-01','2024-01-01',freq='QS'):
            for years in [1,2]:
                stop=start+pd.DateOffset(years=years)-pd.Timedelta(days=1);dd=days[(days>=start)&(days<=stop)]
                for execution in ['严格调仓','过滤被动500']:
                    r,_,_,_,_=run(g,dd,100000,execution,'标准费用',f'{years}年_{start:%Y%m%d}');r.update(pool=pool,rule=rule,execution=execution,years=years,requested_start=str(start.date()),requested_end=str(stop.date()),fee_case='标准费用');roll.append(r);rollcount+=1
        print('DUAL_QUARTER',pool,rule,rollcount,flush=True)
    pd.DataFrame(roll).to_csv(OUT/'quarterly_accounts.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(main_unique_cash_runs=count,new_quarter_cash_runs=rollcount,old_10000_quarter_accounts_reused=len(oldquarter),capitals=CAPITALS,actual_shares_cash_recomputed=True,minimum_fee_and_band_not_scaled=True,all_order_quotes_and_costs_verified=True,all_net_profit_reconciled=True,no_live_change=True,no_newOOS=True),indent=2),encoding='utf-8');print('DUAL_CAPITAL_RESEARCH_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
