"""Mechanism identification, not strategy optimisation. Frozen budgets and ex-ante cohort."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
import pandas as pd
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_extended_price_history_results';OUT=ROOT/'research/results/research_A_economic_mechanism_results';STORE=ROOT/'data/etf_full_history_2010';SCOPE='全目录分类纠正版'
RULES=['A持续排序','原始动量持续排序','模型解释涨幅持续排序','低波排序']

def select(z,rule):
    low=z.sort_values(['vol20','code'])
    if rule=='低波排序':return low.head(5)
    x,y={'A持续排序':('A20','priorA20'),'原始动量持续排序':('return20','prior_return20'),'模型解释涨幅持续排序':('explained20','prior_explained20')}[rule]
    persistent=z[x].gt(z[x].median())&z[y].gt(z[y].median())
    return pd.concat([z[persistent].sort_values([x,'vol20','code'],ascending=[False,True,True]),low.loc[~persistent.reindex(low.index)]]).head(5)

def main():
    OUT.mkdir(exist_ok=True)
    reps=pd.read_parquet(SOURCE/'industry_representatives.parquet');reps=reps[reps.scope.eq(SCOPE)&reps.entry.ge('2020-01-01')].copy()
    source=pd.read_parquet(SOURCE/'account_targets.parquet');source=source[source.scope.eq(SCOPE)&source.rule.eq('趋势补黄金')&source.entry.ge('2020-01-01')].copy()
    gold=pd.read_csv(SOURCE/'extended_gold_signals.csv');goldcodes=set(gold.code)
    cohort=sorted(reps.loc[reps.entry.eq(pd.Timestamp('2020-01-02')),'category'].unique());assert len(cohort)==11
    codes=sorted(set(reps.code)|set(source.code)|{'510300.SH','510500.SH','518880.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>=pd.Timestamp('2010-01-01'))&(days<=pd.Timestamp('2026-11-13'))]
    adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    bycode={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    periods=sorted(pd.Timestamp(x) for x in reps.entry.unique());nextentry=dict(zip(periods[:-1],periods[1:]));end=pd.Timestamp('2026-11-13')
    feature=[];coverage=[];targets=[];budgets=[];decompositions=[];ics=[];exposures=[]
    for entry,z in reps.groupby('entry'):
        z=z.copy();signal=z.signal.iloc[0];i=days.get_loc(signal)
        z['prior_return20']=[adj.at[days[i-20],c]/adj.at[days[i-40],c]-1 for c in z.code]
        M=adj.at[signal,'510300.SH']/adj.at[days[i-20],'510300.SH']-1;S=adj.at[signal,'510500.SH']/adj.at[days[i-20],'510500.SH']-1-M
        z['explained20']=z.return20-z.A20;z['prior_explained20']=z.prior_return20-z.priorA20
        assert np.allclose(z.A20,z.return20-z.beta_market*M-z.beta_size*S,atol=1e-10)
        stop=nextentry.get(entry,end);z['forward_complete']=entry in nextentry
        z['forward_return']=[adj.at[stop,c]/adj.at[entry,c]-1 for c in z.code]
        fm=adj.at[stop,'510300.SH']/adj.at[entry,'510300.SH']-1;fs=adj.at[stop,'510500.SH']/adj.at[entry,'510500.SH']-1-fm
        z['forward_residual']=z.forward_return-z.beta_market*fm-z.beta_size*fs
        z['future_market']=fm;z['past_market']=M;z['past_spread']=S
        base=source[source.entry.eq(entry)];gg=base[base.code.isin(goldcodes)].copy();stockbudget=float(base.loc[~base.code.isin(goldcodes),'weight'].sum());goldbudget=float(gg.weight.sum())
        budgets.append(dict(entry=entry,signal=signal,breadth=float(z.breadth.iloc[0]),stock_budget=stockbudget,gold_budget=goldbudget,cash_budget=1-stockbudget-goldbudget))
        for pool in ['动态全行业','2020初固定11类']:
            p=z if pool=='动态全行业' else z[z.category.isin(cohort)].copy();assert len(p)>=5
            coverage.append(dict(pool=pool,entry=entry,signal=signal,etfs=p.code.nunique(),indexes=p.canonical_index.nunique(),industries=p.category.nunique(),breadth_shared=float(z.breadth.iloc[0]),breadth_pool=float(p.return20.gt(0).mean())))
            feature.extend(p.assign(pool=pool).to_dict('records'))
            if entry in nextentry:
                for factor in ['A20','return20','explained20','vol20','beta_market','beta_size']:
                    for outcome in ['forward_return','forward_residual']:
                        ics.append(dict(pool=pool,entry=entry,signal=signal,breadth=float(z.breadth.iloc[0]),factor=factor,outcome=outcome,IC=p[factor].rank().corr(p[outcome].rank()),n=len(p)))
            # Same weights, same number of stocks, same total stock/gold/cash, same trading date.
            for rule in RULES:
                chosen=select(p,rule).copy();chosen['weight']=np.array([.3,.25,.2,.15,.1])*stockbudget
                assert len(chosen)==5
                targets.extend(chosen[['entry','signal','code','weight']].assign(pool=pool,rule=rule).to_dict('records'))
                targets.extend(gg[['entry','signal','code','weight']].assign(pool=pool,rule=rule).to_dict('records'))
                # Gross, fully invested stock sleeve diagnostic, not a net tradable performance claim.
                for row,w in zip(chosen.itertuples(),[.3,.25,.2,.15,.1]):
                    decompositions.append(dict(pool=pool,rule=rule,entry=entry,category=row.category,code=row.code,stock_budget=stockbudget,stock_sleeve_weight=w,complete=entry in nextentry,future_stock=w*row.forward_return,future_market=w*row.beta_market*fm,future_spread=w*row.beta_size*fs,future_residual=w*row.forward_residual))
                exposures.append(dict(pool=pool,rule=rule,entry=entry,breadth=float(z.breadth.iloc[0]),past_market=M,past_spread=S,beta_market=float(np.dot(chosen.beta_market,[.3,.25,.2,.15,.1])),beta_size=float(np.dot(chosen.beta_size,[.3,.25,.2,.15,.1])),past_return=float(np.dot(chosen.return20,[.3,.25,.2,.15,.1])),A=float(np.dot(chosen.A20,[.3,.25,.2,.15,.1]))))
    t=pd.DataFrame(targets);pd.DataFrame(coverage).to_csv(OUT/'monthly_coverage.csv',index=False);pd.DataFrame(budgets).to_csv(OUT/'frozen_budgets.csv',index=False);pd.DataFrame(feature).to_parquet(OUT/'monthly_features.parquet',index=False);pd.DataFrame(ics).to_csv(OUT/'monthly_rank_IC.csv',index=False);pd.DataFrame(decompositions).to_csv(OUT/'gross_sleeve_decomposition.csv',index=False);pd.DataFrame(exposures).to_csv(OUT/'ex_ante_exposures.csv',index=False);t.to_parquet(OUT/'matched_budget_targets.parquet',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any();SPLITS[('512040.SH','20231011')]=2.
    # Confirmed issuer notices. Apply on first resumed price session, never infer share ratio from adj_factor.
    SPLITS[('512690.SH','20210517')]=2.;SPLITS[('512070.SH','20210913')]=3.
    (OUT/'additional_action_evidence.json').write_text(json.dumps([
        dict(code='512690.SH',legal_split_date='2021-05-14',first_resumed_quote='2021-05-17',ratio=2,source='https://pdf.dfcfw.com/pdf/H2_AN202105171492198104_1.pdf'),
        dict(code='512070.SH',legal_split_date='2021-09-10',first_resumed_quote='2021-09-13',ratio=3,source='https://static.cninfo.com.cn/finalpage/2021-09-13/1211037546.PDF')],indent=2),encoding='utf-8')
    actions=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        for row in g[g.weight.gt(0)].itertuples():
            d=bycode[row.code];changes=d.adj_factor.diff().abs().gt(1e-9);ds=d.index[changes&(d.index>row.entry)&(d.index<=nextentry.get(row.entry,end))]
            for date in ds:
                known=(row.code,date.strftime('%Y%m%d')) in SPLITS or ((div.ts_code.eq(row.code))&div.ex_date.eq(date)).any();actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=known))
    pd.DataFrame(actions).to_csv(OUT/'corporate_action_audit.csv',index=False)
    assert all(x['known'] for x in actions),[x for x in actions if not x['known']]
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');market=adj['510300.SH'].pct_change(fill_method=None)
    spec=importlib.util.spec_from_file_location('mechanism_ledger',SOURCE/'account_engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    windows=[('2010请求','2010-01-01'),('连续2020起','2020-01-01'),('近五年',str((end-pd.DateOffset(years=5)).date())),('近三年',str((end-pd.DateOffset(years=3)).date())),('近一年',str((end-pd.DateOffset(years=1)).date())),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    result=[];curves=[];trades=[];gaps=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        for label,start in windows:
            if label=='2010请求':result.append(dict(pool=pool,rule=rule,account=label,requested_start=start,coverage='insufficient_2010_2019_fixed_cohort_not_available',net_return=np.nan));continue
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];cs=sorted(hh.code.unique());pp={c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs}
            for row in hh.itertuples():assert pd.notna(rawclose.at[row.entry,row.code]) and rawclose.at[row.entry,row.code]>0,('Missing scheduled real price',row)
            nav,tt,pnl,pos=engine.ledger(pp,hh,dd,div);assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6)
            for row in tt.itertuples():assert bycode[row.code].at[row.date,'vol']>0
            missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],dtype=bool)];gaps.extend(missing.assign(pool=pool,rule=rule,account=label).to_dict('records'))
            r=metrics(nav,tt,market,rates,label);r.update(pool=pool,rule=rule,requested_start=start,coverage='complete',first_signal=str(hh.signal.min().date()),first_trade=str(tt.date.min().date()),actual_etfs=tt.code.nunique(),planned_rebalance_dates=hh.entry.nunique(),rebalance_per_year=r['rebalance_days']*365.25/(dd[-1]-dd[0]).days);result.append(r)
            curves.extend(dict(pool=pool,rule=rule,account=label,date=d,value=v) for d,v in nav.value.items());trades.append(tt.assign(pool=pool,rule=rule,account=label));print('MECHANISM_ACCOUNT',pool,rule,label,round(r['net_return'],5),flush=True)
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(curves).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat(trades,ignore_index=True).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaps).to_csv(OUT/'held_price_gaps.csv',index=False)
    protocol=dict(end='2026-11-13 frozen warehouse cutoff',cohort_at='2019-12-31 information used for 2020-01-02 entry',cohort=cohort,cohort_chosen_by_future_survival=False,cohort_prices='actual then-eligible industry representatives; code may change by trailing liquidity',main_pool='Dynamic full corrected 1870 catalog /673 classifiable sector candidates',budget_source='same full corrected trend+gold candidate targets for every comparison; not recomputed per ranking or cohort',rank_weights=[.3,.25,.2,.15,.1],rules=RULES,sorting_scope='all breadth states; diagnostic controls, not original S001 replicas',shared_breadth='dynamic full corrected industry breadth for all state splits',not_matched='individual market/size beta, volatility, underlying holdings, actual invested weights after lots/fees are NOT exactly equal',costs='10000CNY,100share lots,commission.0005 minimum5 each side,ETFstamp0,no interest,no terminal sale',no_live_change=True,no_new_OOS=True,account_count=sum(x.get('coverage')=='complete' for x in result),mechanism='Daily gross projected on past-known beta is model attribution, not proof of causal risk premium; A=raw return minus changing factor exposures',literature='https://www.nber.org/papers/w20439; long-short momentum results are hypotheses only, not evidence for this long-only A-share ETF strategy')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
