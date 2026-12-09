"""Exact cash PnL bridge with lagged market/style loadings, not causal alpha."""
from pathlib import Path
import sys,importlib.util
import numpy as np
import pandas as pd
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_extended_price_history_results';OUT=ROOT/'research/results/research_A_economic_mechanism_results';STORE=ROOT/'data/etf_full_history_2010'

def main():
    OUT.mkdir(exist_ok=True)
    targets=pd.read_parquet(SOURCE/'account_targets.parquet');reps=pd.read_parquet(SOURCE/'industry_representatives.parquet');goldcodes=set(pd.read_csv(SOURCE/'extended_gold_signals.csv').code)
    jobs=[('原720价格需求版','原配置'),('全目录分类纠正版','原配置'),('全目录分类纠正版','趋势补黄金')]
    codes=sorted(set(targets.code)|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>=pd.Timestamp('2020-01-01'))&(days<=pd.Timestamp('2026-11-13'))]
    close=raw.pivot(index='date',columns='ts_code',values='close').reindex(days).ffill().fillna(0.);adj=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();market=adj['510300.SH'].pct_change(fill_method=None);spread=adj['510500.SH'].pct_change(fill_method=None)-market
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any();SPLITS[('512040.SH','20231011')]=2.
    spec=importlib.util.spec_from_file_location('risk_ledger',SOURCE/'account_engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    summaries=[];daily=[];industry=[];timing=[]
    for scope,rule in jobs:
        for account,start in [('连续2020起','2020-01-01'),('近五年','2021-11-13')]:
            dd=days[days>=pd.Timestamp(start)];t=targets[targets.scope.eq(scope)&targets.rule.eq(rule)&targets.entry.between(dd[0],dd[-1])];cs=sorted(t.code.unique());pp={c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs};nav,trades,pnl,pos=engine.ledger(pp,t,dd,div)
            # Loading used for each held return was fitted at that holding month's prior signal.
            shift=dict(zip(dd[:-1],dd[1:]));prev=pos[pos.date.isin(shift)&~pos.code.isin(goldcodes)].copy();prev['previous_date']=prev.date;prev['date']=prev.date.map(shift)
            ee=pd.DataFrame({'entry':sorted(t.entry.unique())});prev=pd.merge_asof(prev.sort_values('previous_date'),ee,left_on='previous_date',right_on='entry')
            betas=reps[reps.scope.eq(scope)][['entry','code','beta_market','beta_size','breadth','category']];prev=prev.merge(betas,on=['entry','code'],validate='many_to_one');assert prev[['beta_market','beta_size','breadth']].notna().all().all()
            prev['market_pnl']=prev.value*prev.beta_market*prev.date.map(market);prev['spread_pnl']=prev.value*prev.beta_size*prev.date.map(spread);assert prev[['market_pnl','spread_pnl']].notna().all().all()
            fees=trades.groupby(['date','code']).fee.sum();p=pnl.copy();p['fee']=pd.MultiIndex.from_frame(p[['date','code']]).map(fees).fillna(0.).to_numpy();p['gross']=p.pnl+p.fee;p['gold']=p.code.isin(goldcodes)
            # Code/day contributions preserve corporate actions/dividends exactly in actual gross PnL.
            p=p.merge(prev[['date','code','market_pnl','spread_pnl','category','breadth']],on=['date','code'],how='left',validate='one_to_one');p[['market_pnl','spread_pnl']]=p[['market_pnl','spread_pnl']].fillna(0.);p['residual_pnl']=np.where(p.gold,0.,p.gross-p.market_pnl-p.spread_pnl);p['gold_pnl']=np.where(p.gold,p.gross,0.)
            p['state']=np.where(p.breadth.ge(.7),'高广度旧仓',np.where(p.breadth.notna(),'低广度旧仓','无前日股票仓位'))
            sums=p[['market_pnl','spread_pnl','residual_pnl','gold_pnl','fee']].sum();net=sums.market_pnl+sums.spread_pnl+sums.residual_pnl+sums.gold_pnl-sums.fee
            assert np.isclose(net,nav.value.iloc[-1]-10000,atol=1e-6)
            summaries.append(dict(scope=scope,rule=rule,account=account,final=nav.value.iloc[-1],net_pnl=net,**sums.to_dict()))
            for state,g in p.groupby('state'):
                industry.append(dict(scope=scope,rule=rule,account=account,state=state,**g[['market_pnl','spread_pnl','residual_pnl','gold_pnl']].sum().to_dict()))
            for (category,code),g in p[~p.gold&p.category.notna()].groupby(['category','code']):industry.append(dict(scope=scope,rule=rule,account=account,category=category,code=code,**g[['market_pnl','spread_pnl','residual_pnl']].sum().to_dict()))
            d=p.groupby('date')[['market_pnl','spread_pnl','residual_pnl','gold_pnl','fee']].sum();d['value']=nav.value;d['net']=d.market_pnl+d.spread_pnl+d.residual_pnl+d.gold_pnl-d.fee;assert np.allclose(d.net,nav.value.diff().fillna(nav.value.iloc[0]-10000),atol=1e-6)
            for factor,coef,col in [('market','beta_market',market),('spread','beta_size',spread)]:
                ex=(prev.value*prev[coef]).groupby(prev.date).sum().reindex(dd).fillna(0.)/nav.value.shift().fillna(10000);r=col.reindex(dd);average=ex.mean();static=average*r.sum();dynamic=((ex-average)*r).sum();total=(ex*r).sum();assert np.isclose(static+dynamic,total)
                timing.append(dict(scope=scope,rule=rule,account=account,factor=factor,average_exposure=average,sum_daily_return_contribution=total,constant_mean_exposure_contribution=static,exposure_return_covariation=dynamic,annualized_arithmetic_contribution=total*365.25/(dd[-1]-dd[0]).days))
            daily.extend(d.reset_index().assign(scope=scope,rule=rule,account=account).to_dict('records'))
            # Check cash result against independently produced previous-account archive.
            if account=='近五年':
                old=pd.read_csv(SOURCE/'account_metrics.csv');old=old[old.scope.eq(scope)&old.rule.eq(rule)&old.account.eq(account)].iloc[0];assert np.isclose(old.final,nav.value.iloc[-1],atol=1e-6)
            print('RISK_BRIDGE',scope,rule,account,round(net,2),flush=True)
    pd.DataFrame(summaries).to_csv(OUT/'actual_risk_contributions.csv',index=False);pd.DataFrame(daily).to_parquet(OUT/'daily_risk_contributions.parquet',index=False);pd.DataFrame(industry).to_csv(OUT/'state_and_industry_risk_contributions.csv',index=False);pd.DataFrame(timing).to_csv(OUT/'dynamic_factor_exposure.csv',index=False)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
