"""Freeze strong-market A; compare seven weak-market allocations including silver LOF."""
from pathlib import Path
import sys,json,importlib.util,hashlib
import numpy as np
import pandas as pd
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010'
OUT=ROOT/'research/results/research_low_breadth_metals_cash_results'
SILVER=ROOT/'data/silver_defense_20261113'
RULES=['原低波','低广度空仓','低广度黄金','低广度白银','黄金趋势否则现金','白银趋势否则现金','低波黄金各半']

def main():
    OUT.mkdir(exist_ok=True)
    src=ROOT/'research/results/research_A_style_controlled_selection_results'
    base=pd.read_parquet(src/'targets.parquet');base=base[base.rule.eq('原A')].copy()
    f=pd.read_parquet(src/'features.parquet');catalog=pd.read_parquet(STORE/'catalog.parquet')
    gc=catalog[catalog.name.str.contains('黄金ETF|上海金ETF',na=False)].copy()
    goldcodes=set(gc.ts_code);codes=sorted(set(base.code)|goldcodes|{'510300.SH','161226.SZ'})
    silver=pd.read_parquet(SILVER/'fund_daily.parquet').merge(pd.read_parquet(SILVER/'fund_adj.parquet')[['date','adj_factor']],on='date',how='left',validate='one_to_one');assert silver.adj_factor.notna().all();silver['adj_close']=silver.close*silver.adj_factor
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes if c!='161226.SZ']+[silver],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;end=pd.Timestamp('2026-11-13')
    adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.);bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    asset_signals=[];gold_inventory=[];gold_history={}
    for r in gc.itertuples():
        d=bycode[r.ts_code];gold_inventory.append(dict(code=r.ts_code,name=r.name,list_date=r.list_date,delist_date=r.delist_date,rows=len(d),first=str(d.index.min().date()),last=str(d.index.max().date()),benchmark=r.benchmark))
    for entry,group in f[f.pool.eq('动态全行业')].groupby('entry'):
        signal=group.signal.iloc[0];i=days.get_loc(signal);eligible=[]
        for r in gc.itertuples():
            listed=pd.to_datetime(r.list_date,errors='coerce');ended=pd.to_datetime(r.delist_date,errors='coerce');d=bycode[r.ts_code]
            if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal):continue
            window=d.reindex(days[i-19:i+1]);valid=window.close.notna()&window.vol.gt(0)
            if valid.sum()<20:continue
            eligible.append((float(window.amount.mean()),r.ts_code))
        assert eligible
        gold=sorted(eligible,key=lambda x:(-x[0],x[1]))[0][1];gold_history[entry]=gold
        for asset,code in [('gold',gold),('silver','161226.SZ')]:
            R20=adj.at[signal,code]/adj.iloc[i-20][code]-1;R60=adj.at[signal,code]/adj.iloc[i-60][code]-1
            known=bool(np.isfinite([R20,R60]).all())
            if asset=='gold':assert known
            asset_signals.append(dict(entry=entry,signal=signal,asset=asset,code=code,return20=R20,return60=R60,trend_known=known,trend=bool(known and R20>0 and R60>0),vol60=ret[code].iloc[i-59:i+1].std()*np.sqrt(252),eligible_gold_products=len(eligible),breadth=group.breadth.iloc[0]))
    signals=pd.DataFrame(asset_signals);signals.to_csv(OUT/'asset_signals.csv',index=False);pd.DataFrame(gold_inventory).to_csv(OUT/'gold_universe_inventory.csv',index=False)
    plans=[]
    for (pool,entry),g in base.groupby(['pool','entry']):
        z=f[f.pool.eq(pool)&f.entry.eq(entry)];signal=g.signal.iloc[0];high=z.breadth.iloc[0]>=.7;ss=signals[signals.entry.eq(entry)].set_index('asset')
        for rule in RULES:
            if high or rule=='原低波':chosen=g[['entry','signal','code','weight']].copy()
            else:
                rows=[]
                if rule=='低波黄金各半':rows.extend(g[['entry','signal','code','weight']].assign(weight=g.weight*.5).to_dict('records'))
                if rule in ['低广度黄金','黄金趋势否则现金','低波黄金各半']:
                    if rule!='黄金趋势否则现金' or bool(ss.at['gold','trend']):rows.append(dict(entry=entry,signal=signal,code=ss.at['gold','code'],weight=.5 if rule=='低波黄金各半' else 1.))
                if rule in ['低广度白银','白银趋势否则现金']:
                    if rule!='白银趋势否则现金' or bool(ss.at['silver','trend']):rows.append(dict(entry=entry,signal=signal,code='161226.SZ',weight=1.))
                # A zero-weight, always-quoted marker executes monthly liquidation even for cash-only targets.
                if not rows:rows=[dict(entry=entry,signal=signal,code='510300.SH',weight=0.)]
                chosen=pd.DataFrame(rows)
            plans.extend(chosen.assign(pool=pool,rule=rule).to_dict('records'))
    target=pd.DataFrame(plans);assert target.signal.lt(target.entry).all();assert target.groupby(['pool','rule','entry']).weight.sum().le(1+1e-10).all()
    high_entries=set(signals.loc[signals.breadth.ge(.7),'entry'])
    for (pool,entry),g in target[target.entry.isin(high_entries)].groupby(['pool','entry']):assert g.groupby('rule').apply(lambda z:tuple(zip(z.code,z.weight)),include_groups=False).nunique()==1
    target.to_parquet(OUT/'targets.parquet',index=False)
    # Silver premiums are diagnosed ex post; no same-day unannounced NAV is used in trade signals.
    nv=pd.read_parquet(SILVER/'fund_nav.parquet').dropna(subset=['unit_nav','date','ann_date']);nv=nv.sort_values(['date','ann_date']).drop_duplicates('date',keep='last')
    prem=silver[['date','close']].merge(nv[['date','ann_date','unit_nav']],on='date',how='left',validate='one_to_one');prem['same_date_premium']=prem.close/prem.unit_nav-1;prem.to_parquet(OUT/'silver_price_and_NAV_diagnostic.parquet',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    assert pd.read_parquet(SILVER/'fund_div.parquet').empty
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    actions=[]
    for (pool,rule),g in target.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in g[g.weight.gt(0)].itertuples():
            d=bycode[row.code];dates=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dates:
                known=(row.code,date.strftime('%Y%m%d')) in SPLITS or ((div.ts_code.eq(row.code))&div.ex_date.eq(date)).any();actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=known))
    pd.DataFrame(actions).to_csv(OUT/'corporate_actions.csv',index=False);assert all(a['known'] for a in actions),[a for a in actions if not a['known']]
    spec=importlib.util.spec_from_file_location('metals_cash_ledger',ROOT/'research/results/research_extended_price_history_results/account_engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');result=[];curves=[];tr=[];holdpnl=[];gaps=[]
    windows=[('2010请求','2010-01-01'),('连续2020起','2020-01-01'),('近五年','2021-11-13'),('近三年','2023-11-13'),('近一年','2025-11-13'),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    for (pool,rule),g in target.groupby(['pool','rule']):
        for label,start in windows:
            if label=='2010请求':result.append(dict(pool=pool,rule=rule,account=label,requested_start=start,coverage='insufficient_common_history'));continue
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];cs=sorted(hh.code.unique())
            assert all(pd.notna(rawclose.at[r.entry,r.code]) and bycode[r.code].at[r.entry,'vol']>0 for r in hh.itertuples()),'Unexecutable planned close; do not trade stale marks'
            nav,trades,pnl,pos=engine.ledger({c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs},hh,dd,div)
            if trades.empty:
                trades=pd.DataFrame(columns=['date','code','shares','price','amount','fee','side','terminal','early_exit']);trades['date']=pd.to_datetime(trades.date);trades['terminal']=trades.terminal.astype(bool)
            if pos.empty:pos=pd.DataFrame(columns=['date','code','shares','value'])
            assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6)
            assert all(bycode[r.code].at[r.date,'vol']>0 for r in trades.itertuples())
            missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],bool)];gaps.extend(missing.assign(pool=pool,rule=rule,account=label).to_dict('records'))
            r=metrics(nav,trades,F.market,rates,label)
            if nav.value.pct_change().std()<1e-12:r['sharpe']=np.nan;r['sharpe_status']='not_defined_zero_portfolio_volatility'
            if np.isclose(r['max_drawdown'],0):
                for key in ['peak','trough','recovery','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']:r[key]=None
            r.update(pool=pool,rule=rule,requested_start=start,coverage='complete',first_signal=str(hh.signal.min().date()),first_trade=str(trades.date.min().date()) if len(trades) else None,actual_etfs=trades.code.nunique(),planned_rebalance_dates=hh.entry.nunique());result.append(r)
            curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label));tr.append(trades.assign(pool=pool,rule=rule,account=label))
            if label=='连续2020起':holdpnl.append(pnl.assign(pool=pool,rule=rule,account=label))
        print('ACCOUNTS_READY',pool,rule,flush=True)
    result=pd.DataFrame(result);result.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat([x for x in tr if len(x)]).to_parquet(OUT/'account_trades.parquet',index=False);pd.concat(holdpnl).to_parquet(OUT/'continuous_holding_PnL.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account']).to_csv(OUT/'held_price_gaps.csv',index=False)
    oldnav=pd.read_parquet(src/'account_nav.parquet');newnav=pd.concat(curves)
    for (pool,label),g in newnav[newnav.rule.eq('原低波')].groupby(['pool','account']):
        old=oldnav[oldnav.pool.eq(pool)&oldnav.rule.eq('原A')&oldnav.account.eq(label)].sort_values('date');assert np.allclose(g.sort_values('date').value,old.value,atol=1e-6)
    protocol=dict(cutoff='2026-11-13 frozen comparison',rules=RULES,threshold='unchanged original B20<.7; this is low market breadth, NOT necessarily low realised volatility',gold_selection='All16physical/Shanghai-gold ETF products; historical listing +20positive-volume quoted days; maximum prior20meanamount, code tie-break; industry gold-miner stocks excluded',silver='161226.SZ silver-futures LOF listed2015-08-17, not silver spot ETF; secondarymarket rawprice ledger, no NAV-priced execution',trend='R20>0 and R60>0 at previous monthend, inherited windows, zero is absolute return boundary not fitted optimum',accounts='10000CNY each;100shares;commission.0005min5 eachside;stamp0;monthly firstsession close;cash0interest;no terminal sale',new_OOS=False,live_unchanged=True,catalog_ETF=len(catalog),gold_products=len(gc),silver_products=1,baseline_source_sha256=hashlib.sha256((src/'targets.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'checks.json').write_text(json.dumps(dict(high_breadth_targets_identical=True,all_baseline_daily_NAV_identical=True,signal_before_entry=True,all_trades_real_quotes=True,cash_reconciled=True,all_corporate_actions_classified=True,held_price_gap_records=len(gaps),accounts=int(result.coverage.eq('complete').sum()),no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
