"""Separate pre2026 history from 2026June; cold-start rolling cash accounts and exact risk bridges."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
import pandas as pd
from review_strategy_2026 import metrics
from research_H_external_risks import estimate
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';SOURCE=ROOT/'research/results/research_recovery_profit_sources_results';GOLD=ROOT/'research/results/research_gold_cash_robustness_results';REC=ROOT/'research/results/research_two_layer_stock_recovery_results';OUT=ROOT/'research/results/research_historical_scope_audit_results'
RULES=['原低波','黄金趋势20_60','周频价格扩散双向','同择时双宽基Beta缩放']

def main():
    OUT.mkdir(exist_ok=True);end=pd.Timestamp('2026-11-13')
    parts=[]
    for path,rule in [(GOLD/'targets.parquet','原低波'),(GOLD/'targets.parquet','黄金趋势20_60'),(REC/'targets.parquet','周频价格扩散双向'),(SOURCE/'targets.parquet','同择时双宽基Beta缩放')]:
        z=pd.read_parquet(path);z=z[z.rule.eq(rule)].copy()
        if 'monthly_entry' not in z:z['monthly_entry']=z.entry
        parts.append(z)
    targets=pd.concat(parts,ignore_index=True);targets.to_parquet(OUT/'frozen_targets.parquet',index=False)
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2019-01-01')];B=reps.groupby('entry').breadth.first();month_signals=targets[targets.rule.eq('原低波')][['pool','monthly_entry','signal']].drop_duplicates()
    codes=sorted(set(targets.code)|{'510300.SH','510500.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')};F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    cat=pd.read_parquet(STORE/'catalog.parquet');goldcodes=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code'])
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('historical_scope_cash',path);eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);source=path.read_text(encoding='utf-8');assert source.count('max(5.,')==3 and source.count('*.0005')==3;source=source.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('historical_scope_double_fee');exec(compile(source,'historical_scope_double_fee.py','exec'),stress.__dict__)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');results=[];curves=[];cache={};heldgaps=[];riskrows=[];fitcache={};new_runs=0
    for (pool,rule),g in targets.groupby(['pool','rule']):
        firstyear=2019 if pool=='动态全行业' else 2020
        jobs=[('历史2020至2025','2020-01-01','2025-12-31','历史总段'),('历史2020至2022','2020-01-01','2022-12-31','不重叠三年'),('历史2023至2025','2023-01-01','2025-12-31','不重叠三年'),('2026前五月','2026-01-01','2026-05-31','2026前段'),('2026六月后','2026-06-01','2026-11-13','特殊阶段'),('2026全年截至冻结日','2026-01-01','2026-11-13','2026全段')]
        if firstyear==2019:jobs.append(('历史2019至2025','2019-01-01','2025-12-31','历史总段'))
        for y in range(firstyear,2026):jobs.append((f'{y}独立',f'{y}-01-01',f'{y}-12-31','逐年独立'))
        for start in pd.date_range(f'{firstyear}-01-01','2025-01-01',freq='QS'):
            for years in [1,2]:
                stop=start+pd.DateOffset(years=years)-pd.Timedelta(days=1)
                if stop<=pd.Timestamp('2025-12-31'):jobs.append((f'滚动{years}年_{start:%Y%m%d}',str(start.date()),str(stop.date()),f'季度起点{years}年'))
        results.append(dict(pool=pool,rule=rule,account='2010请求',requested_start='2010-01-01',requested_end='2025-12-31',fee_case='标准费用',coverage='ETF_same_rule_history_insufficient',kind='历史不足'))
        augmented=[(*job,'标准费用') for job in jobs]+[(*job,'双倍费用') for job in jobs if job[0] in ['历史2020至2025','历史2020至2022','历史2023至2025','2026六月后']]
        for label,start,stop,kind,fee_case in augmented:
            dd=days[(days>=pd.Timestamp(start))&(days<=pd.Timestamp(stop))];first=g.loc[g.monthly_entry.ge(dd[0]),'monthly_entry'].min();hh=g[g.monthly_entry.ge(first)&g.entry.between(dd[0],dd[-1])];key=(pool,rule,str(dd[0]),str(dd[-1]),fee_case);detail=fee_case=='标准费用' and label in ['历史2020至2025','2026六月后']
            if key not in cache:
                cs=sorted(hh.code.unique());assert hh.signal.lt(hh.entry).all();assert all(pd.notna(rawclose.at[r.entry,r.code]) and bycode[r.code].at[r.entry,'vol']>0 for r in hh.itertuples())
                engine=eng if fee_case=='标准费用' else stress;nav,tr,pnl,pos=engine.ledger({c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs},hh,dd,div)
                if tr.empty:
                    tr=pd.DataFrame(columns=['date','code','shares','price','amount','fee','side','terminal']);tr['date']=pd.to_datetime(tr.date);tr['terminal']=tr.terminal.astype(bool)
                if pos.empty:pos=pd.DataFrame(columns=['date','code','shares','value'])
                assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6);assert all(pd.notna(rawclose.at[r.date,r.code]) and bycode[r.code].at[r.date,'vol']>0 for r in tr.itertuples())
                missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],bool)];heldgaps.extend(missing.assign(pool=pool,rule=rule,account=label,fee_case=fee_case).to_dict('records'))
                r=metrics(nav,tr,F.market,rates,label);v=np.r_[10000,nav.value];draw=v/np.maximum.accumulate(v)-1;t=int(draw.argmin());peak=int(np.flatnonzero(v[:t+1]==v[:t+1].max())[-1]);r['peak_to_trough_trading_days']=t-peak
                if nav.value.pct_change().std()<1e-12:r['sharpe']=np.nan;r['sharpe_status']='zero_portfolio_volatility'
                if np.isclose(r['max_drawdown'],0):
                    for k in ['peak','trough','recovery','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']:r[k]=None
                r.update(first_signal=str(hh.signal.min().date()),first_trade=str(tr.date.min().date()) if len(tr) else None,planned_rebalance_dates=hh.entry.nunique(),first_monthly_allocation=str(first.date()))
                cache[key]=(r,nav)
                new_runs+=1
                if detail:
                    # Attribution coefficients are frozen at the month's original signal, including weekly recoveries.
                    shift=dict(zip(dd[:-1],dd[1:]));prev=pos[pos.date.isin(shift)&~pos.code.isin(goldcodes)].copy();prev['previous_date']=pd.to_datetime(prev.date);prev['date']=pd.to_datetime(prev.date.map(shift))
                    meta=hh[['entry','monthly_entry']].drop_duplicates().sort_values('entry');prev=pd.merge_asof(prev.sort_values('previous_date'),meta,left_on='previous_date',right_on='entry')
                    load=[]
                    for (month,code),z in prev.groupby(['monthly_entry','code']):
                        sig=month_signals.loc[month_signals.pool.eq(pool)&month_signals.monthly_entry.eq(month),'signal'].iloc[0];fk=(month,code)
                        if fk not in fitcache:
                            fit=estimate(ret[code].to_numpy(),F,days.get_loc(sig),['market','spread','growth_value']);assert fit is not None;b=np.mean([v['ext'] for v in fit],axis=0);fitcache[fk]=b
                        b=fitcache[fk];load.append(dict(monthly_entry=month,code=code,beta_market=b[1],beta_spread=b[2],beta_growth=b[3]))
                    loads=pd.DataFrame(load,columns=['monthly_entry','code','beta_market','beta_spread','beta_growth']);loads['monthly_entry']=pd.to_datetime(loads.monthly_entry)
                    for c in ['beta_market','beta_spread','beta_growth']:loads[c]=pd.to_numeric(loads[c])
                    prev=prev.merge(loads,on=['monthly_entry','code'],validate='many_to_one')
                    for f,c in [('market','beta_market'),('spread','beta_spread'),('growth_value','beta_growth')]:prev[f+'_pnl']=prev.value*prev[c]*prev.date.map(F[f])
                    fees=tr.groupby(['date','code']).fee.sum();p=pnl.copy();p['fee']=pd.Series(pd.MultiIndex.from_frame(p[['date','code']]).map(fees),index=p.index,dtype='float64').fillna(0.).to_numpy();p['gross']=p.pnl+p.fee;p=p.merge(prev[['date','code','market_pnl','spread_pnl','growth_value_pnl']],on=['date','code'],how='left',validate='one_to_one');risk=['market_pnl','spread_pnl','growth_value_pnl'];p[risk]=p[risk].apply(pd.to_numeric).fillna(0.);p['gold_pnl']=np.where(p.code.isin(goldcodes),p.gross,0.);p['residual_pnl']=np.where(p.code.isin(goldcodes),0.,p.gross-p[risk].sum(axis=1));p['fees_pnl']=-p.fee;cols=risk+['gold_pnl','residual_pnl','fees_pnl'];d=p.groupby('date')[cols].sum().reindex(dd,fill_value=0.);assert np.allclose(d.sum(axis=1),nav.value.diff().fillna(nav.value.iloc[0]-10000),atol=1e-6)
                    riskrows.append(dict(pool=pool,rule=rule,account=label,net_pnl=nav.value.iloc[-1]-10000,**d.sum().to_dict()))
            r,nav=cache[key];record=dict(r);record.update(pool=pool,rule=rule,account=label,kind=kind,requested_start=start,requested_end=stop,fee_case=fee_case,coverage='complete',market_return=float(adj.at[dd[-1],'510300.SH']/adj.at[dd[0],'510300.SH']-1));results.append(record)
            if kind not in ['季度起点1年','季度起点2年']:curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label,fee_case=fee_case))
        print('HISTORICAL_SCOPE',pool,rule,'unique_cash_runs',new_runs,flush=True)
    pd.DataFrame(results).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'named_period_nav.parquet',index=False);pd.DataFrame(riskrows).to_csv(OUT/'pre2026_and_special_risk_bridge.csv',index=False);pd.DataFrame(heldgaps,columns=['date','code','shares','value','pool','rule','account','fee_case']).to_csv(OUT/'held_price_gaps.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-26',quote_cutoff='2026-11-13 frozen',rules=RULES,historical_primary_end='2025-12-31',special_period='2026-06-01..2026-11-13',rolling='quarterly cold starts12/24months, end<=2025-12-31;overlapping,not independent OOS',no_live_change=True,no_new_OOS=True,unique_cash_runs=new_runs,labels=len(results),risk='lagged252/60OLS market,500minus300,growthminusvalue, plusactualgold andexactfees; not causal alpha',catalog_ETF=len(cat),gold_products=len(goldcodes)),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
