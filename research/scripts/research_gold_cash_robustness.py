"""Frozen gold/cash rule: local window perturbations, rebound costs, older 2019 and doubled costs."""
from pathlib import Path
import sys,json,importlib.util,hashlib
import numpy as np
import pandas as pd
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010'
PREV=ROOT/'research/results/research_low_breadth_metals_cash_results'
EXT=ROOT/'research/results/research_extended_price_history_results'
OUT=ROOT/'research/results/research_gold_cash_robustness_results'
GRID=[(a,b) for a in [15,20,25] for b in [40,60,80]]
CONTROLS=['原低波','低广度空仓','低广度黄金']
def name(a,b):return f'黄金趋势{a}_{b}'

def account(engine,close,rawclose,bycode,g,dd,div,market,rates,label):
    hh=g[g.entry.between(dd[0],dd[-1])];cs=sorted(hh.code.unique())
    assert len(hh) and hh.signal.lt(hh.entry).all()
    assert all(pd.notna(rawclose.at[r.entry,r.code]) and bycode[r.code].at[r.entry,'vol']>0 for r in hh.itertuples())
    nav,tr,pnl,pos=engine.ledger({c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs},hh,dd,div)
    if tr.empty:
        tr=pd.DataFrame(columns=['date','code','shares','price','amount','fee','side','terminal']);tr['date']=pd.to_datetime(tr.date);tr['terminal']=tr.terminal.astype(bool)
    if pos.empty:pos=pd.DataFrame(columns=['date','code','shares','value'])
    assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6)
    assert all(pd.notna(rawclose.at[r.date,r.code]) and bycode[r.code].at[r.date,'vol']>0 for r in tr.itertuples())
    missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],bool)]
    r=metrics(nav,tr,market,rates,label)
    if nav.value.pct_change().std()<1e-12:r['sharpe']=np.nan;r['sharpe_status']='zero_portfolio_volatility'
    if np.isclose(r['max_drawdown'],0):
        for k in ['peak','trough','recovery','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']:r[k]=None
    r.update(coverage='complete',first_signal=str(hh.signal.min().date()),first_trade=str(tr.date.min().date()) if len(tr) else None,actual_etfs=tr.code.nunique(),planned_rebalance_dates=hh.entry.nunique())
    return r,nav,tr,missing

def main():
    OUT.mkdir(exist_ok=True);end=pd.Timestamp('2026-11-13')
    oldt=pd.read_parquet(PREV/'targets.parquet');base=oldt[oldt.rule.eq('原低波')].copy()
    ext=pd.read_parquet(EXT/'account_targets.parquet');early=ext[ext.scope.eq('全目录分类纠正版')&ext.rule.eq('原配置')&ext.entry.between('2019-01-01','2019-12-31')][['entry','signal','code','weight']].assign(pool='动态全行业',rule='原低波');assert early.entry.nunique()==12
    base=pd.concat([early,base],ignore_index=True)
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');dyn=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2019-01-01')].copy();breadth=dyn.groupby('entry').breadth.first()
    cat=pd.read_parquet(STORE/'catalog.parquet');gc=cat[cat.name.str.contains('黄金ETF|上海金ETF',na=False)];codes=sorted(set(base.code)|set(gc.ts_code)|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    signals=[];gold_by_entry={}
    for entry,z in base[base.pool.eq('动态全行业')].groupby('entry'):
        signal=z.signal.iloc[0];i=days.get_loc(signal);eligible=[]
        for r in gc.itertuples():
            listed=pd.to_datetime(r.list_date,errors='coerce');ended=pd.to_datetime(r.delist_date,errors='coerce');d=bycode[r.ts_code].reindex(days[i-19:i+1])
            if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal) or (d.close.notna()&d.vol.gt(0)).sum()<20:continue
            eligible.append((float(d.amount.mean()),r.ts_code))
        assert eligible;gold=sorted(eligible,key=lambda x:(-x[0],x[1]))[0][1];gold_by_entry[entry]=gold
        for a,b in GRID:
            ra=adj.at[signal,gold]/adj.iloc[i-a][gold]-1;rb=adj.at[signal,gold]/adj.iloc[i-b][gold]-1;assert np.isfinite([ra,rb]).all();signals.append(dict(entry=entry,signal=signal,code=gold,short=a,long=b,short_return=ra,long_return=rb,positive=bool(ra>0 and rb>0),breadth=breadth.at[entry],eligible_gold=len(eligible)))
    signals=pd.DataFrame(signals);signals.to_csv(OUT/'gold_grid_signals.csv',index=False)
    plans=[]
    for (pool,entry),z in base.groupby(['pool','entry']):
        signal=z.signal.iloc[0];high=breadth.at[entry]>=.7
        for rule in CONTROLS+[name(a,b) for a,b in GRID]:
            if high or rule=='原低波':chosen=z[['entry','signal','code','weight']]
            else:
                invest=rule=='低广度黄金'
                if rule not in CONTROLS:
                    _,a,b=rule.replace('黄金趋势','grid_').split('_');v=signals[signals.entry.eq(entry)&signals.short.eq(int(a))&signals.long.eq(int(b))];assert len(v)==1;invest=bool(v.positive.iloc[0])
                chosen=pd.DataFrame([dict(entry=entry,signal=signal,code=gold_by_entry[entry] if invest else '510300.SH',weight=1. if invest else 0.)])
            plans.extend(chosen.assign(pool=pool,rule=rule).to_dict('records'))
    targets=pd.DataFrame(plans);targets.to_parquet(OUT/'targets.parquet',index=False)
    for pool in base.pool.unique():
        expected=oldt[oldt.pool.eq(pool)&oldt.rule.eq('黄金趋势否则现金')][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True)
        actual=targets[targets.pool.eq(pool)&targets.rule.eq(name(20,60))&targets.entry.ge('2020-01-01')][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);assert actual.equals(expected)
    for (pool,entry),z in targets[targets.entry.isin(breadth[breadth.ge(.7)].index)].groupby(['pool','entry']):assert z.groupby('rule').apply(lambda g:tuple(zip(g.code,g.weight)),include_groups=False).nunique()==1
    protocol=dict(cutoff=str(end.date()),rule='same B20 threshold .7 and high-B original A, monthly nextfirstsessionclose;lowB gold if Rshort>0 and Rlong>0 else cash',grid=GRID,interpretation='Local predeclared sensitivity grid, not choosing a winner or inferring optimal windows',longer_history='Add complete2019dynamic historical pool; fixed11category cohort only defined2020 onward, not backfilled',fee_stress='double eachside commission .001 and min10; cash/lot sizes recomputed, not subtracting hypothetical fees afterward',capital=10000,lot=100,stamp=0,cash_interest=0,no_live_change=True,no_new_OOS=True,source_hash=hashlib.sha256((PREV/'targets.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    actions=[]
    for (pool,rule),z in targets.groupby(['pool','rule']):
        ee=sorted(z.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in z[z.weight.gt(0)].itertuples():
            d=bycode[row.code];dd=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dd:actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=(row.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(row.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(actions).to_csv(OUT/'corporate_actions.csv',index=False);assert all(x['known'] for x in actions),[x for x in actions if not x['known']]
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('gold_grid_cash',path);engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    stress_source=path.read_text(encoding='utf-8');assert stress_source.count('max(5.,')==3 and stress_source.count('*.0005')==3
    stress_source=stress_source.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('gold_grid_double_cost');exec(compile(stress_source,str(OUT/'double_fee_engine_runtime.py'),'exec'),stress.__dict__)
    (OUT/'fee_engine_audit.json').write_text(json.dumps(dict(original_engine_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),doubled_engine_sha256=hashlib.sha256(stress_source.encode()).hexdigest(),fee_expressions_replaced=3,live_source_modified=False),indent=2),encoding='utf-8')
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    oldm=pd.read_csv(PREV/'account_metrics.csv');oldn=pd.read_parquet(PREV/'account_nav.parquet');oldtape=pd.read_parquet(PREV/'account_trades.parquet');mapping={**{x:x for x in CONTROLS},'黄金趋势否则现金':name(20,60)}
    def remap(frame):
        z=frame[frame.rule.isin(mapping)].copy();z['rule']=z.rule.map(mapping);z['fee_case']='标准费用';return z
    result=remap(oldm).to_dict('records');curves=[remap(oldn)];tapes=[remap(oldtape)];gaps=[];new_count=0
    windows=[('连续2020起','2020-01-01'),('近五年','2021-11-13'),('近三年','2023-11-13'),('近一年','2025-11-13'),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    for (pool,rule),z in targets.groupby(['pool','rule']):
        jobs=[] if rule in mapping.values() else [(a,b,'标准费用',engine) for a,b in windows]
        if rule not in mapping.values():result.append(dict(pool=pool,rule=rule,account='2010请求',requested_start='2010-01-01',coverage='insufficient_common_history',fee_case='标准费用'))
        if pool=='动态全行业':jobs.extend([('连续2019起','2019-01-01','标准费用',engine),('2019','2019-01-01','标准费用',engine)])
        else:result.append(dict(pool=pool,rule=rule,account='连续2019起',requested_start='2019-01-01',coverage='cohort_not_defined_until2020',fee_case='标准费用'))
        if rule in ['原低波','低广度空仓',name(20,60)]:jobs.extend([(a,b,'双倍费用',stress) for a,b in windows if a in ['连续2020起','近五年','近三年','近一年','六月起']])
        for label,start,fee_case,eng in jobs:
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)]
            r,nav,tr,missing=account(eng,close,rawclose,bycode,z,dd,div,F.market,rates,label)
            r.update(pool=pool,rule=rule,fee_case=fee_case,requested_start=start);result.append(r);curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label,fee_case=fee_case));gaps.extend(missing.assign(pool=pool,rule=rule,account=label,fee_case=fee_case).to_dict('records'))
            if len(tr):
                minimum=5 if fee_case=='标准费用' else 10;rate=.0005 if fee_case=='标准费用' else .001;assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate));tapes.append(tr.assign(pool=pool,rule=rule,account=label,fee_case=fee_case))
            new_count+=1
        print('GOLD_GRID',pool,rule,'new_accounts',new_count,flush=True)
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat(tapes).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account','fee_case']).to_csv(OUT/'held_price_gaps.csv',index=False)
    dyn.groupby('entry').agg(ETF=('code','nunique'),index_keys=('canonical_index','nunique'),industries=('category','nunique'),breadth=('breadth','first')).to_csv(OUT/'dynamic_monthly_candidate_coverage.csv')
    (OUT/'checks.json').write_text(json.dumps(dict(original20_60_targets_identical=True,all_high_breadth_targets_identical=True,new_accounts=new_count,copied_standard_accounts=int(remap(oldm).coverage.eq('complete').sum()),all_cash_ledgers_reconcile=True,all_trades_actual_quotes=True,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
