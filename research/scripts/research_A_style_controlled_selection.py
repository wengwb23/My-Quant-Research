"""Two frozen style-control candidates; cash ledgers and paired score-permutation diagnostic."""
from pathlib import Path
import sys,json,importlib.util,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_A_path_and_selection import fit
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010'
OUT=ROOT/'research/results/research_A_style_controlled_selection_results'
SOURCE=ROOT/'research/results/research_extended_price_history_results'
RULES={'原A':('A20','priorA20'),'三因子A':('A3','priorA3'),'截面去风格A':('Aorth','priorAorth')}

def choose(z,current,prior):
    low=z.sort_values(['vol20','code'])
    if z.breadth.iloc[0]<.7:return low.head(5)
    keep=z[current].gt(z[current].median())&z[prior].gt(z[prior].median())
    return pd.concat([z[keep].sort_values([current,'vol20','code'],ascending=[False,True,True]),low.loc[~keep.reindex(low.index)]]).head(5)

def main():
    OUT.mkdir(exist_ok=True)
    src=ROOT/'research/results/research_A_path_selection_results/features_with_components.parquet'
    protocol=dict(cutoff='2026-11-13',no_live_change=True,no_new_OOS=True,rules=RULES,fit='OLS252/60 average, intercept, minimum200/50; current coefficients also applied to prior20 window',A3='Replace regression by market,500-minus300,growth-minus-value; subtract all three realised past cumulative-factor returns',Aorth='Cross-sectional OLS current and previous original A on intercept plus current growth-value beta, separately each pool/month; rank residuals',low_breadth='Unchanged original lowvol5 equal20%; candidates only change highbreadth selection',cost='10000CNY;100shares;eachside.0005,min5,ETFstamp0',permutation='3000 joint current/prior A score-label permutations; lowB unchanged; gross fractional monthly diagnostic, NOT cash-account net performance; separate unrestricted and current growth-beta tercile-restricted shuffles',input_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    f=pd.read_parquet(src);codes=sorted(set(f.code)|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet')
    days=F.index;end=pd.Timestamp('2026-11-13')
    px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=px.pct_change(fill_method=None)
    styles={c:pd.read_parquet(ROOT/f'data/A_macro_proxy_20261113/{c}.parquet').set_index('date').close.reindex(days) for c in ['000918','000919']}
    design=np.column_stack([np.ones(len(days)),F[['market','spread','growth_value']]])
    extra=[]
    with threadpool_limits(limits=1):
        for row in f[f.pool.eq('动态全行业')].itertuples():
            i=days.get_loc(row.signal);y=ret[row.code].to_numpy();bb=[];nn=[]
            for length,minimum in [(252,200),(60,50)]:
                X=design[i-length+1:i+1];Y=y[i-length+1:i+1];ok=np.isfinite(X).all(axis=1)&np.isfinite(Y)
                assert ok.sum()>=minimum and np.linalg.matrix_rank(X[ok])==4
                bb.append(np.linalg.lstsq(X[ok],Y[ok],rcond=None)[0]);nn.append(int(ok.sum()))
            b=np.mean(bb,axis=0);a=[]
            for start,stop in [(i-20,i),(i-40,i-20)]:
                m=px.iloc[stop]['510300.SH']/px.iloc[start]['510300.SH']-1;s=px.iloc[stop]['510500.SH']/px.iloc[start]['510500.SH']-1-m
                g=styles['000918'].iloc[stop]/styles['000918'].iloc[start]-styles['000919'].iloc[stop]/styles['000919'].iloc[start]
                a.append(px.iloc[stop][row.code]/px.iloc[start][row.code]-1-b[1:]@np.array([m,s,g]))
            old=fit(design[:,:3],y,i);assert np.allclose(old[1:],[row.beta_market,row.beta_size],atol=1e-10)
            extra.append(dict(entry=row.entry,code=row.code,A3=a[0],priorA3=a[1],beta_growth=b[3],beta_market3=b[1],beta_spread3=b[2],long_n=nn[0],short_n=nn[1]))
    f=f.merge(pd.DataFrame(extra),on=['entry','code'],validate='many_to_one')
    for (pool,entry),z in f.groupby(['pool','entry']):
        X=np.column_stack([np.ones(len(z)),z.beta_growth]);Y=z[['A20','priorA20']].to_numpy();res=Y-X@np.linalg.lstsq(X,Y,rcond=None)[0]
        f.loc[z.index,['Aorth','priorAorth']]=res
        assert np.max(np.abs(X.T@res))<1e-8
    f.to_parquet(OUT/'features.parquet',index=False)
    coverage=f.groupby(['pool','entry']).agg(ETF=('code','nunique'),index_keys=('canonical_index','nunique'),industries=('category','nunique'),breadth=('breadth','first'),long_n_min=('long_n','min'),short_n_min=('short_n','min')).reset_index();coverage.to_csv(OUT/'monthly_coverage.csv',index=False)
    plans=[];diagnostics=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        high=z.breadth.iloc[0]>=.7
        for rule,(current,prior) in RULES.items():
            chosen=choose(z,current,prior).copy();assert len(chosen)==5
            chosen['weight']=[.3,.25,.2,.15,.1] if high else [.2]*5
            plans.extend(chosen[['entry','signal','code','weight']].assign(pool=pool,rule=rule).to_dict('records'))
            diagnostics.append(dict(pool=pool,entry=entry,rule=rule,breadth=z.breadth.iloc[0],beta_growth_target=chosen.weight@chosen.beta_growth,beta_market3_target=chosen.weight@chosen.beta_market3,signal_growth_corr=z[current].corr(z.beta_growth),selected_ETF=','.join(chosen.code)))
    targets=pd.DataFrame(plans);targets.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(diagnostics).to_csv(OUT/'target_exposures.csv',index=False)
    old=pd.read_parquet(SOURCE/'account_targets.parquet');old=old[old.scope.eq('全目录分类纠正版')&old.rule.eq('原配置')&old.entry.ge('2020-01-01')]
    base=targets[targets.pool.eq('动态全行业')&targets.rule.eq('原A')]
    assert old.set_index(['entry','code']).weight.sort_index().equals(base.set_index(['entry','code']).weight.sort_index())
    for (pool,entry),g in targets.groupby(['pool','entry']):
        if float(coverage.loc[coverage.pool.eq(pool)&coverage.entry.eq(entry),'breadth'].iloc[0])<.7:
            assert g.groupby('rule').apply(lambda z:tuple(zip(z.code,z.weight)),include_groups=False).nunique()==1
    print('TARGETS_READY',len(f),f.code.nunique(),flush=True)
    # Conditional permutation test on idealised monthly total-return proxy portfolios.
    rng=np.random.default_rng(20261125);null=[];gross=[];months=[];swap_rows=[];B=3000
    for pool,g in f.groupby('pool'):
        entries=sorted(g.entry.unique());rr={k:[] for k in RULES};runs={k:np.ones(B) for k in ['全池置换','成长载荷分层置换']};actual=1.;valid_count=0
        for j,entry in enumerate(entries):
            z=g[g.entry.eq(entry)].sort_values('code').reset_index(drop=True);stop=pd.Timestamp(entries[j+1]) if j+1<len(entries) else end
            y=(px.loc[stop,z.code].to_numpy()/px.loc[entry,z.code].to_numpy()-1)
            if not np.isfinite(y).all():raise ValueError(('Missing monthly endpoint',pool,entry))
            high=z.breadth.iloc[0]>=.7;w=np.array([.3,.25,.2,.15,.1]) if high else np.full(5,.2)
            selected_weights={}
            for rule,(a,b) in RULES.items():
                chosen=choose(z,a,b);r=float(w@y[chosen.index]);rr[rule].append(r);months.append(dict(pool=pool,entry=entry,stop=stop,rule=rule,breadth=z.breadth.iloc[0],gross_return=r))
                weights=np.zeros(len(z));weights[chosen.index]=w;selected_weights[rule]=weights
            M=px.at[stop,'510300.SH']/px.at[entry,'510300.SH']-1
            S=px.at[stop,'510500.SH']/px.at[entry,'510500.SH']-1-M
            G=styles['000918'].at[stop]/styles['000918'].at[entry]-styles['000919'].at[stop]/styles['000919'].at[entry]
            for rule in ['三因子A','截面去风格A']:
                dw=selected_weights[rule]-selected_weights['原A'];cm=dw*z.beta_market3.to_numpy()*M;cs=dw*z.beta_spread3.to_numpy()*S;cg=dw*z.beta_growth.to_numpy()*G;delta=dw*y;res=delta-cm-cs-cg
                for k in np.flatnonzero(dw):swap_rows.append(dict(pool=pool,entry=entry,rule=rule,code=z.at[k,'code'],category=z.at[k,'category'],weight_change=dw[k],gross_difference=delta[k],market_difference=cm[k],spread_difference=cs[k],growth_difference=cg[k],residual_difference=res[k]))
            actual*=1+rr['原A'][-1]
            curr=z.A20.to_numpy();prior=z.priorA20.to_numpy();v=z.vol20.to_numpy();n=len(z);order=np.arange(n);low=np.lexsort((order,v));cuts=pd.qcut(z.beta_growth.rank(method='first'),3,labels=False).to_numpy()
            if high:
                valid_count+=1
                for method in runs:
                    period=np.empty(B)
                    for trial in range(B):
                        perm=rng.permutation(n) if method=='全池置换' else np.arange(n)
                        if method!='全池置换':
                            for c in range(3):
                                ids=order[cuts==c];perm[ids]=rng.permutation(ids)
                        a=curr[perm];b=prior[perm];keep=(a>np.median(a))&(b>np.median(b));rank=np.lexsort((order,v,-a));selected=np.r_[rank[keep[rank]],low[~keep[low]]][:5];period[trial]=w@y[selected]
                    runs[method]*=1+period
            else:
                for method in runs:runs[method]*=1+rr['原A'][-1]
        for rule,r in rr.items():gross.append(dict(pool=pool,rule=rule,months=len(r),high_months=valid_count,gross_return=np.prod(1+np.array(r))-1))
        for method,r in runs.items():
            null.extend(dict(pool=pool,method=method,trial=k,gross_return=x-1) for k,x in enumerate(r))
            print('PERMUTATION',pool,method,'actual',round(actual-1,4),'p',round((1+(r>=actual).sum())/(B+1),4),flush=True)
    pd.DataFrame(null).to_parquet(OUT/'permutation_distribution.parquet',index=False);pd.DataFrame(gross).to_csv(OUT/'gross_monthly_controls.csv',index=False);pd.DataFrame(months).to_csv(OUT/'gross_monthly_returns.csv',index=False);pd.DataFrame(swap_rows).to_csv(OUT/'candidate_minus_original_sector_choices.csv',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    (OUT/'additional_corporate_action.json').write_text(json.dumps(dict(code='510230.SH',legal_split_date='2020-08-14',first_resumed_quote='2020-08-17',ratio=5.,source='https://www.sse.com.cn/disclosure/fund/announcement/c/2020-08-05/510230_20200805_1.pdf',verification='Fund manager final split-result notice2020-08-17 confirms1:5; locally resume-day adj_factor jump differs and is NOT used as share ratio',research_process_only=True),indent=2),encoding='utf-8')
    bycode={c:z.set_index('date') for c,z in raw.groupby('ts_code')};actions=[]
    for (pool,rule),g in targets.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());stops=dict(zip(ee,ee[1:]+[end]))
        for row in g.itertuples():
            d=bycode[row.code];dates=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dates:
                known=(row.code,date.strftime('%Y%m%d')) in SPLITS or ((div.ts_code.eq(row.code))&div.ex_date.eq(date)).any();actions.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=known))
    pd.DataFrame(actions).to_csv(OUT/'corporate_actions.csv',index=False);assert all(a['known'] for a in actions),[a for a in actions if not a['known']]
    spec=importlib.util.spec_from_file_location('style_control_cash',SOURCE/'account_engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.);result=[];curves=[];tr=[];gaps=[]
    windows=[('2010请求','2010-01-01'),('连续2020起','2020-01-01'),('近五年','2021-11-13'),('近三年','2023-11-13'),('近一年','2025-11-13'),('六月起','2026-06-01')]+[(str(y),f'{y}-01-01') for y in range(2020,2027)]
    for (pool,rule),g in targets.groupby(['pool','rule']):
        for label,start in windows:
            if label=='2010请求':result.append(dict(pool=pool,rule=rule,account=label,requested_start=start,coverage='insufficient_common_history'));continue
            stop=min(end,pd.Timestamp(f'{label}-12-31')) if label.isdigit() else end;dd=days[(days>=pd.Timestamp(start))&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];cs=sorted(hh.code.unique())
            assert all(pd.notna(rawclose.at[r.entry,r.code]) and rawclose.at[r.entry,r.code]>0 for r in hh.itertuples())
            nav,trades,pnl,pos=engine.ledger({c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs},hh,dd,div)
            assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000,atol=1e-6)
            assert all(bycode[r.code].at[r.date,'vol']>0 for r in trades.itertuples())
            missing=pos[~np.array([pd.notna(rawclose.at[d,c]) for d,c in zip(pos.date,pos.code)],bool)];gaps.extend(missing.assign(pool=pool,rule=rule,account=label).to_dict('records'))
            r=metrics(nav,trades,F.market,rates,label);r.update(pool=pool,rule=rule,requested_start=start,coverage='complete',first_signal=str(hh.signal.min().date()),first_trade=str(trades.date.min().date()),actual_etfs=trades.code.nunique(),planned_rebalance_dates=hh.entry.nunique());result.append(r)
            curves.append(nav.reset_index()[['date','value']].assign(pool=pool,rule=rule,account=label));tr.append(trades.assign(pool=pool,rule=rule,account=label));print('ACCOUNT',pool,rule,label,round(r['net_return'],4),flush=True)
    result=pd.DataFrame(result);result.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'account_nav.parquet',index=False);pd.concat(tr).to_parquet(OUT/'account_trades.parquet',index=False);pd.DataFrame(gaps).to_csv(OUT/'held_price_gaps.csv',index=False)
    archive=pd.read_csv(SOURCE/'account_metrics.csv')
    for label in ['近五年','近三年','近一年','连续2020起']:
        a=result[result.pool.eq('动态全行业')&result.rule.eq('原A')&result.account.eq(label)].iloc[0]
        b=archive[archive.scope.eq('全目录分类纠正版')&archive.rule.eq('原配置')&archive.account.eq(label)]
        if len(b):assert np.isclose(a.final,b.iloc[0].final,atol=1e-6)
    (OUT/'checks.json').write_text(json.dumps(dict(legacy_corrected_targets_identical=True,low_breadth_targets_identical=True,cash_reconciled=True,signal_before_entry=bool((targets.signal<targets.entry).all()),held_price_gaps=len(gaps),all_corporate_actions_classified=True,no_live_change=True,no_new_OOS=True,accounts=int(result.coverage.eq('complete').sum())),indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
