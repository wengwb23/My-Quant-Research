"""Freeze A=H+D attribution as three component ranking controls; no tuning or live changes."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_A_path_and_selection import fit
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];PREV=ROOT/'research/results/research_A_economic_mechanism_results';PATH=ROOT/'research/results/research_A_path_selection_results';OUT=ROOT/'research/results/research_A_component_accounts_results';STORE=ROOT/'data/etf_full_history_2010'
RULES=['当前截距排序','截距外偏离排序','提前20日截距排序']

def select(z,rule):
    low=z.sort_values(['vol20','code'])
    current,prior={'当前截距排序':('H','H'),'截距外偏离排序':('D','priorD'),'提前20日截距排序':('H_pre','H_pre')}[rule]
    keep=z[current].gt(z[current].median())&z[prior].gt(z[prior].median())
    return pd.concat([z[keep].sort_values([current,'vol20','code'],ascending=[False,True,True]),low.loc[~keep.reindex(low.index)]]).head(5)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(end='2026-11-13 frozen comparison cutoff',hypothesis='A=H+D; H is fitted intercept times20, D=A-H retains residual sum plus original compounding; older H is estimated20sessions before signal',rules=RULES,not_optimized=True,cohort='same dynamic full corrected sector universe and ex-ante2020initial11category control',budget='Exactly the previous A-control monthly stock,gold,cash target budgets;5stocks30/25/20/15/10percent;all breadth states for mechanism controls',persistence='D uses current model H for both current and previous20day scores, matching A decomposition. H is constant under each model so two-window median screen is mathematically duplicated, not two independent confirmations.',not_same='Factor persistence structure naturally differs; realised beta,volatility,turnover and lot weights are not exactly matched.',no_live_change=True,no_new_OOS=True,additional_configurations=6,old_control='A持续排序 copied only after target identity check',input_sha256=hashlib.sha256((PATH/'features_with_components.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    f=pd.read_parquet(PATH/'features_with_components.parquet');oldtargets=pd.read_parquet(PREV/'matched_budget_targets.parquet');base=oldtargets[oldtargets.rule.eq('A持续排序')].copy();goldcodes=set(pd.read_csv(ROOT/'research/results/research_extended_price_history_results/extended_gold_signals.csv').code)
    codes=sorted(set(f.code)|set(base.code)|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();end=pd.Timestamp('2026-11-13');days=days[(days>='2010-01-01')&(days<=end)]
    adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);design=np.column_stack([np.ones(len(days)),ret['510300.SH'],ret['510500.SH']-ret['510300.SH']]);extra=[]
    with threadpool_limits(limits=1):
        for row in f[f.pool.eq('动态全行业')].itertuples():
            i=days.get_loc(row.signal);pre=fit(design,ret[row.code].to_numpy(),i-20);assert np.isfinite(pre).all()
            M=adj.at[row.signal,'510300.SH']/adj.iloc[i-20]['510300.SH']-1;S=adj.at[row.signal,'510500.SH']/adj.iloc[i-20]['510500.SH']-1-M
            old=fit(design,ret[row.code].to_numpy(),i);assert np.isclose(old[0],row.fitted_daily_intercept,atol=1e-10)
            extra.append(dict(entry=row.entry,code=row.code,H_pre=20*pre[0],out_of_fit_current20=row.return20-pre[1]*M-pre[2]*S))
    f=f.merge(pd.DataFrame(extra),on=['entry','code'],validate='many_to_one');f['H']=f.intercept20;f['D']=f.A20-f.H;f['priorD']=f.priorA20-f.H;assert np.allclose(f.H+f.D,f.A20)
    f.to_parquet(OUT/'component_features.parquet',index=False)
    plans=[];diagnostics=[];budgetrows=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        old=base[base.pool.eq(pool)&base.entry.eq(entry)];gg=old[old.code.isin(goldcodes)];S=float(old.loc[~old.code.isin(goldcodes),'weight'].sum());G=float(gg.weight.sum());budgetrows.append(dict(pool=pool,entry=entry,stock_budget=S,gold_budget=G,cash_budget=1-S-G))
        for rule in RULES:
            chosen=select(z,rule).copy();chosen['weight']=S*np.array([.3,.25,.2,.15,.1]);assert len(chosen)==5
            plans.extend(chosen[['entry','signal','code','weight']].assign(pool=pool,rule=rule).to_dict('records'));plans.extend(gg[['entry','signal','code','weight']].assign(pool=pool,rule=rule).to_dict('records'))
        for factor in ['A20','H','D','H_pre']:
            diagnostics.append(dict(pool=pool,entry=entry,breadth=z.breadth.iloc[0],factor=factor,IC_current_fitted=z[factor].rank().corr(z.A20.rank()),IC_current_held_out=z[factor].rank().corr(z.out_of_fit_current20.rank()),rank_stability_H=z.H.rank().corr(z.H_pre.rank()),IC_forward=z[factor].rank().corr(z.forward_return.rank()) if z.forward_complete.all() else np.nan,IC_forward_residual=z[factor].rank().corr(z.forward_residual.rank()) if z.forward_complete.all() else np.nan,forward_complete=z.forward_complete.all()))
    t=pd.DataFrame(plans);t=pd.concat([base,t],ignore_index=True);t.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(diagnostics).to_csv(OUT/'component_rank_diagnostics.csv',index=False);pd.DataFrame(budgetrows).to_csv(OUT/'frozen_budgets.csv',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    SPLITS[('512040.SH','20231011')]=2.;SPLITS[('512690.SH','20210517')]=2.;SPLITS[('512070.SH','20210913')]=3.;SPLITS[('512760.SH','20200910')]=2.
    (OUT/'additional_action_evidence.json').write_text(json.dumps(dict(code='512760.SH',legal_split='2020-09-09',first_resumed_quote='2020-09-10',ratio=2,source='https://pdf.dfcfw.com/pdf/H2_AN202009101409976493_1.pdf',treatment='Only research-process dictionary; historical live archives remain unchanged; do not derive shares from adj_factor'),indent=2),encoding='utf-8')
    actions=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        ee=sorted(pd.Timestamp(x) for x in g.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in g[g.weight.gt(0)].itertuples():
            d=bycode[row.code];chg=d.adj_factor.diff().abs().gt(1e-9);dates=d.index[chg&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dates:
                known=(row.code,date.strftime('%Y%m%d')) in SPLITS or ((div.ts_code.eq(row.code))&div.ex_date.eq(date)).any();actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=known))
    pd.DataFrame(actions).to_csv(OUT/'corporate_action_audit.csv',index=False);assert all(x['known'] for x in actions),[x for x in actions if not x['known']]
    spec=importlib.util.spec_from_file_location('component_ledger',ROOT/'research/results/research_extended_price_history_results/account_engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.);market=ret['510300.SH']
    oldmetrics=pd.read_csv(PREV/'account_metrics.csv');result=oldmetrics[oldmetrics.rule.eq('A持续排序')].to_dict('records');oldnav=pd.read_parquet(PREV/'account_nav.parquet');curves=[oldnav[oldnav.rule.eq('A持续排序')]];oldtrades=pd.read_parquet(PREV/'account_trades.parquet');tradegroups=[oldtrades[oldtrades.rule.eq('A持续排序')]];gaps=[];reconciled=[]
    windows=[('2010请求','2010-01-01'),('连续2020起','2020-01-01'),('近五年',str((end-pd.DateOffset(years=5)).date())),('近三年',str((end-pd.DateOffset(years=3)).date())),('近一年',str((end-pd.DateOffset(years=1)).date())),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    for (pool,rule),g in t[~t.rule.eq('A持续排序')].groupby(['pool','rule']):
        for label,start in windows:
            if label=='2010请求':result.append(dict(pool=pool,rule=rule,account=label,requested_start=start,coverage='insufficient_history',net_return=np.nan));continue
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];cs=sorted(hh.code.unique());pp={c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs}
            for row in hh.itertuples():assert pd.notna(rawclose.at[row.entry,row.code]) and rawclose.at[row.entry,row.code]>0,('No real execution price',row)
            nav,trades,pnl,pos=engine.ledger(pp,hh,dd,div);assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6)
            for row in trades.itertuples():assert bycode[row.code].at[row.date,'vol']>0
            missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],dtype=bool)];gaps.extend(missing.assign(pool=pool,rule=rule,account=label).to_dict('records'))
            r=metrics(nav,trades,market,rates,label);r.update(pool=pool,rule=rule,requested_start=start,coverage='complete',first_signal=str(hh.signal.min().date()),first_trade=str(trades.date.min().date()),actual_etfs=trades.code.nunique(),planned_rebalance_dates=hh.entry.nunique(),rebalance_per_year=r['rebalance_days']*365.25/(dd[-1]-dd[0]).days);result.append(r);curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label));tradegroups.append(trades.assign(pool=pool,rule=rule,account=label));print('COMPONENT_ACCOUNT',pool,rule,label,round(r['net_return'],5),flush=True)
    # A control exact reproduction at a common window, independent of copying archived results.
    for pool in f.pool.unique():
        hh=base[base.pool.eq(pool)&base.entry.ge('2025-11-13')];dd=days[days>='2025-11-13'];pp={c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in sorted(hh.code.unique())};nn,_,_,_=engine.ledger(pp,hh,dd,div);old=oldnav[oldnav.pool.eq(pool)&oldnav.rule.eq('A持续排序')&oldnav.account.eq('近一年')].sort_values('date');assert np.allclose(nn.value,old.value,atol=1e-6);reconciled.append(dict(pool=pool,account='近一年',every_daily_value_matches=True))
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig');pd.concat(curves,ignore_index=True).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat(tradegroups,ignore_index=True).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account']).to_csv(OUT/'held_price_gaps.csv',index=False);(OUT/'checks.json').write_text(json.dumps(dict(controls_reconciled=reconciled,new_cash_accounts=72,copied_A_control_accounts=24,fee=.0005,min_fee=5,stamp=0,capital=10000,lot=100,no_new_OOS=True,no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
