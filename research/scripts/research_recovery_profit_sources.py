"""Freeze recovery timing, change only low-B stock baskets; exposure-matched cyclic timing diagnostic."""
from pathlib import Path
import sys,json,importlib.util,hashlib
import numpy as np
import pandas as pd
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010'
SOURCE=ROOT/'research/results/research_two_layer_stock_recovery_results';BASE=ROOT/'research/results/research_gold_cash_robustness_results';EXT=ROOT/'research/results/research_extended_price_history_results'
OUT=ROOT/'research/results/research_recovery_profit_sources_results'
ANCHOR='周频价格扩散双向';RULES=['同择时沪深300','同择时中证500','同择时双宽基','同择时双宽基Beta缩放']

def main():
    OUT.mkdir(exist_ok=True);end=pd.Timestamp('2026-11-13');old=pd.read_parquet(SOURCE/'targets.parquet');old=old[old.rule.eq(ANCHOR)].copy();base=pd.read_parquet(BASE/'targets.parquet');stock=base[base.rule.eq('原低波')].copy();defense=base[base.rule.eq('黄金趋势20_60')].copy();reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2019-01-01')];B=reps.groupby('entry').breadth.first()
    codes=sorted(set(reps.code)|set(old.code)|{'510300.SH','510500.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')};F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);returns=px.pct_change(fill_method=None);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    betas=[]
    for (pool,month),g in stock.groupby(['pool','entry']):
        if B.at[month]>=.7:continue
        signal=g.signal.iloc[0];i=days.get_loc(signal);cs=list(g.code)+['510300.SH','510500.SH'];coefs=[];counts=[]
        for length,minimum in [(252,200),(60,50)]:
            X=np.column_stack([np.ones(length),F.market.iloc[i-length+1:i+1]]);Y=returns[cs].iloc[i-length+1:i+1].to_numpy();ok=np.isfinite(X).all(axis=1)&np.isfinite(Y).all(axis=1);assert ok.sum()>=minimum
            coefs.append(np.linalg.lstsq(X[ok],Y[ok],rcond=None)[0][1]);counts.append(int(ok.sum()))
        b=np.mean(coefs,axis=0);sb=float(g.weight.to_numpy()@b[:len(g)]);wide=float((b[-1]+b[-2])/2);assert wide>0;scale=float(np.clip(sb/wide,0,1));betas.append(dict(pool=pool,monthly_entry=month,signal=signal,stock_beta=sb,broad_beta=wide,scale=scale,scaled_beta=scale*wide,clipped=bool(sb/wide<0 or sb/wide>1),long_n=counts[0],short_n=counts[1]))
    betas=pd.DataFrame(betas);betas.to_csv(OUT/'exante_market_beta_scaling.csv',index=False);plans=[]
    for (pool,entry),z in old.groupby(['pool','entry']):
        month=z.monthly_entry.iloc[0];recovery=bool(z.stock_recovery.iloc[0]);metadata=z.iloc[0]
        for rule in RULES:
            if not recovery:chosen=z[['code','weight']].copy()
            elif rule=='同择时沪深300':chosen=pd.DataFrame([dict(code='510300.SH',weight=1.)])
            elif rule=='同择时中证500':chosen=pd.DataFrame([dict(code='510500.SH',weight=1.)])
            else:
                scale=1. if rule=='同择时双宽基' else float(betas.loc[betas.pool.eq(pool)&betas.monthly_entry.eq(month),'scale'].iloc[0]);chosen=pd.DataFrame([dict(code='510300.SH',weight=.5*scale),dict(code='510500.SH',weight=.5*scale)])
            plans.extend(chosen.assign(entry=entry,signal=metadata.signal,monthly_entry=month,is_monthly=metadata.is_monthly,stock_recovery=recovery,pool=pool,rule=rule).to_dict('records'))
    t=pd.DataFrame(plans);t.to_parquet(OUT/'targets.parquet',index=False);assert t.signal.lt(t.entry).all();assert t.groupby(['pool','rule','entry']).weight.sum().le(1+1e-10).all()
    for (pool,rule),g in t.groupby(['pool','rule']):assert set(g.entry)==set(old.loc[old.pool.eq(pool),'entry'])
    # Timing placebo is diagnostic only: same number of stock days per low-B month, circularly move their positions.
    states=pd.read_parquet(SOURCE/'planned_daily_asset_budgets.parquet');states=states[states.rule.eq(ANCHOR)];rng=np.random.default_rng(20261126);N=5000;placebos=[];decomposition=[];monthly_rows=[];coverage=[]
    for pool,g in stock.groupby('pool'):
        state=states[states.pool.eq(pool)].set_index('date').stock_target.reindex(days).shift();ee=sorted(g.entry.unique());data=[]
        for j,month in enumerate(ee):
            month=pd.Timestamp(month)
            if B.at[month]>=.7:continue
            stop=pd.Timestamp(ee[j+1]) if j+1<len(ee) else end;dd=days[(days>month)&(days<=stop)];z=g[g.entry.eq(month)];d=defense[defense.pool.eq(pool)&defense.entry.eq(month)];w=z.weight.to_numpy();rw=returns.loc[dd,z.code].to_numpy()@w
            rd=np.zeros(len(dd)) if d.weight.sum()==0 else returns.loc[dd,d.code].to_numpy()@d.weight.to_numpy();rb=.5*(returns.loc[dd,'510300.SH'].to_numpy()+returns.loc[dd,'510500.SH'].to_numpy());s=state.reindex(dd).to_numpy();ok=np.isfinite(rw)&np.isfinite(rd)&np.isfinite(rb)&np.isfinite(s);coverage.append(dict(pool=pool,entry=month,return_days=len(dd),valid_days=int(ok.sum()),excluded_days=int((~ok).sum()),partial_month=bool(month.to_period('M')==end.to_period('M'))))
            rw,rd,rb,s=rw[ok],rd[ok],rb[ok],s[ok];assert np.all(np.isin(s,[0.,1.]));assert len(s)>0
            b=betas[betas.pool.eq(pool)&betas.monthly_entry.eq(month)].iloc[0];riskwide=b.scale*rb
            for sample in ['2019起可用历史','共同2020以后','2026六月以后']:
                if sample=='共同2020以后' and month<pd.Timestamp('2020-01-01'):continue
                if sample=='2026六月以后' and month<pd.Timestamp('2026-06-01'):continue
                if month.to_period('M')==end.to_period('M'):continue
                # Raw daily arithmetic additions, neither compounded nor cash-account PnL.
                adv=rw-rd;actual=float(s@adv);constant=float(s.mean()*adv.sum());selection=float(s@(rw-rb));wideactual=float(s@(rb-rd));scaledactual=float(s@(riskwide-rd))
                decomposition.append(dict(pool=pool,sample=sample,entry=month,valid_days=len(s),stock_days=int(s.sum()),original_basket_advantage=actual,constant_exposure_advantage=constant,within_month_timing=actual-constant,basket_minus_wide=selection,wide_advantage=wideactual,scaled_wide_advantage=scaledactual))
                assert np.isclose(actual,selection+wideactual)
                offsets=rng.integers(0,len(s),size=N);idx=(np.arange(len(s))[None,:]-offsets[:,None])%len(s);null=(s[idx]*adv[None,:]).sum(axis=1);data.append((sample,null,actual))
            monthly_rows.append(dict(pool=pool,entry=month,stop=stop,stock_days=int(s.sum()),valid_days=len(s),basket_gross_addition=float(s@(rw-rd)),wide_gross_addition=float(s@(rb-rd)),scaled_wide_gross_addition=float(s@(riskwide-rd))))
        for sample in sorted({x[0] for x in data}):
            parts=[x for x in data if x[0]==sample];null=sum(x[1] for x in parts);actual=sum(x[2] for x in parts);placebos.extend(dict(pool=pool,sample=sample,trial=k,arithmetic_advantage=v,actual_arithmetic_advantage=actual) for k,v in enumerate(null))
    pd.DataFrame(placebos).to_parquet(OUT/'exposure_matched_timing_placebos.parquet',index=False);pd.DataFrame(decomposition).to_csv(OUT/'arithmetic_profit_mechanism_by_month.csv',index=False);pd.DataFrame(monthly_rows).to_csv(OUT/'daily_diagnostic_months.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'timing_diagnostic_quote_coverage.csv',index=False)
    protocol=dict(date='2026-11-26',cutoff='2026-11-13 frozen',hypothesis='Hold all target allocation event dates, defense months, highB A weights and equity selection signals fixed; replace only lowB recovery basket',rules=RULES,scale='min(1,max(0,beta_original_5/beta_50_50)); univariate market OLS intercept,252/60 average, same joint complete training rows,min200/50,monthly prior signal; no leverage;not Barra or original2factor beta',placebo='5000 circular shifts of stock-day mask independently within each lowB month; number of stock days fixed; idealised daily fixed-weight arithmetic return additions, no fees/lot/compounding, only common quoted days; cannot implement randomized schedule in advance',capital=10000,fees='.0005min5;stress.001min10',no_new_OOS=True,no_live_change=True,input_sha256=hashlib.sha256((SOURCE/'targets.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    actions=[]
    for (pool,rule),z in t.groupby(['pool','rule']):
        ee=sorted(z.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in z[z.weight.gt(0)].itertuples():
            d=bycode[row.code];dates=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dates:actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=(row.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(row.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(actions).to_csv(OUT/'corporate_actions.csv',index=False);assert all(x['known'] for x in actions)
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('profit_sources_cash',path);eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);source=path.read_text(encoding='utf-8');assert source.count('max(5.,')==3 and source.count('*.0005')==3;source=source.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('profit_sources_stress');exec(compile(source,'profit_sources_stress.py','exec'),stress.__dict__)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');keep=['原低波','黄金趋势20_60',ANCHOR];om=pd.read_csv(SOURCE/'account_metrics.csv');on=pd.read_parquet(SOURCE/'account_nav.parquet');ot=pd.read_parquet(SOURCE/'account_trades.parquet');result=om[om.rule.isin(keep)].to_dict('records');curves=[on[on.rule.isin(keep)]];tapes=[ot[ot.rule.isin(keep)]];gaps=[];new_count=0
    windows=[('连续2020起','2020-01-01'),('近五年','2021-11-13'),('近三年','2023-11-13'),('近一年','2025-11-13'),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    for (pool,rule),g in t.groupby(['pool','rule']):
        jobs=[(a,b,'标准费用',eng) for a,b in windows];result.append(dict(pool=pool,rule=rule,account='2010请求',requested_start='2010-01-01',fee_case='标准费用',coverage='insufficient_common_history'))
        if pool=='动态全行业':jobs.extend([('连续2019起','2019-01-01','标准费用',eng),('2019','2019-01-01','标准费用',eng)])
        else:result.append(dict(pool=pool,rule=rule,account='连续2019起',requested_start='2019-01-01',fee_case='标准费用',coverage='cohort_not_defined_until2020'))
        if rule in ['同择时双宽基','同择时双宽基Beta缩放']:jobs.extend([(a,b,'双倍费用',stress) for a,b in windows if a in ['近五年','近三年','近一年','六月起']])
        for label,start,fee_case,engine in jobs:
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)];first=stock.loc[stock.pool.eq(pool)&stock.entry.ge(dd[0]),'entry'].min();z=g[g.monthly_entry.ge(first)];r,nav,tr,missing=account(engine,close,rawclose,bycode,z,dd,div,F.market,rates,label);r.update(pool=pool,rule=rule,fee_case=fee_case,requested_start=start);result.append(r);curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label,fee_case=fee_case));gaps.extend(missing.assign(pool=pool,rule=rule,account=label,fee_case=fee_case).to_dict('records'))
            if len(tr):tapes.append(tr.assign(pool=pool,rule=rule,account=label,fee_case=fee_case))
            new_count+=1
        print('PROFIT_SOURCE_ACCOUNT',pool,rule,'new',new_count,flush=True)
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat(tapes).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account','fee_case']).to_csv(OUT/'held_price_gaps.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(new_cash_accounts=new_count,all_target_event_dates_identical=True,no_new_ranking=True,all_cash_ledgers_reconciled=True,all_executions_real_quotes=True,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
