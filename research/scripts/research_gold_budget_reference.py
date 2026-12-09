"""Gold-only risk reference audit: full strategies plus a separate older gold module."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';PREV=ROOT/'research/results/compare_live_rule_gold_defense_results';OUT=ROOT/'research/results/research_gold_budget_reference_results';END=pd.Timestamp('2026-11-13')
BASE='黄金现金基线';JOINT='仅黄金联合风险预算';SEP='仅黄金独立市场预算';ROBUST='仅黄金较高风险预算';SELF='黄金自身波动预算';MODELS=[BASE,JOINT,SEP,ROBUST,SELF];PURE='黄金独立模块'

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-27',cutoff=str(END.date()),hypothesis='Gold-only cap previous activeonly5months in live archive;test reference specification and older independentgoldmodule beforecalling itrobust',models=MODELS,definitions='Gold+marketjointLW reference;independent MLEvariances252/60;maxgoldvariance withaveragemarketreference;selfreferencegoldlongvariance/shortvariance',unchanged='Same monthlyA/B selection, same gold20/60positive entry, liquidityrepresentative;nointramonthorders,no new thresholds,no leverage',older='Independent gold module from first historical liquidityrepresentative with>=200/50joint observations;not fullstrategy beforeETFindustrycoverage',protocol='Frozen before accountresults in this turn, but forms motivated byprevious explored outcomes;not new OOS',cost='.0005min5;double.001min10;10000CNY100shareETFstamp0,cash0interest',no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')
    t=pd.read_parquet(PREV/'targets.parquet');t=t[t.rule.eq(BASE)].copy()
    cat=pd.read_parquet(STORE/'catalog.parquet');gold=cat[cat.name.str.contains('黄金ETF|上海金ETF',na=False)].copy();goldcodes=set(gold.ts_code)
    cs=sorted(set(t.code)|goldcodes|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.)
    cal=pd.Series(days,index=days).groupby(days.to_period('M')).agg(['first','last']);pure=[];purelog=[]
    for month in cal.index:
        if month<pd.Period('2013-07') or month+1 not in cal.index:continue
        signal=cal.at[month,'last'];entry=cal.at[month+1,'first'];i=days.get_loc(signal);eligible=[]
        for row in gold.itertuples():
            listed=pd.to_datetime(row.list_date,errors='coerce');ended=pd.to_datetime(row.delist_date,errors='coerce');q=by[row.ts_code].reindex(days[i-19:i+1])
            if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal) or not (q.close.notna()&q.vol.gt(0)).all():continue
            eligible.append((float(q.amount.mean()),row.ts_code))
        if not eligible:continue
        code=sorted(eligible,key=lambda a:(-a[0],a[1]))[0][1]
        counts=[len(ret[[code,'510300.SH']].iloc[i-L+1:i+1].dropna()) for L in [252,60]]
        if counts[0]<200 or counts[1]<50:
            purelog.append(dict(entry=entry,signal=signal,code=code,eligible_gold=len(eligible),long_n=counts[0],short_n=counts[1],status='risk_warmup_insufficient'));continue
        r20=adj.at[signal,code]/adj.iloc[i-20][code]-1;r60=adj.at[signal,code]/adj.iloc[i-60][code]-1;on=bool(np.isfinite([r20,r60]).all() and r20>0 and r60>0)
        pure.append(dict(pool=PURE,rule=BASE,entry=entry,signal=signal,code=code if on else '510300.SH',weight=float(on)))
        purelog.append(dict(entry=entry,signal=signal,code=code,eligible_gold=len(eligible),long_n=counts[0],short_n=counts[1],status='ok',gold20=r20,gold60=r60,invest=on))
    assert pure
    t=pd.concat([t,pd.DataFrame(pure)],ignore_index=True);pd.DataFrame(purelog).to_csv(OUT/'older_gold_coverage.csv',index=False)
    risk=[];plans=[];fit_cache={}
    for (pool,entry),z in t.groupby(['pool','entry']):
        signal=z.signal.iloc[0];active=z[z.weight.gt(0)];isgold=bool(len(active) and active.code.isin(goldcodes).all());scales={model:1. for model in MODELS};counts=[];vg=[];vm=[]
        if isgold:
            code=active.code.iloc[0];key=(signal,code)
            if key not in fit_cache:
                i=days.get_loc(signal);cg=[];vg=[];vm=[];counts=[]
                for L,minimum in [(252,200),(60,50)]:
                    x=ret[[code,'510300.SH']].iloc[i-L+1:i+1].dropna();assert len(x)>=minimum,(pool,entry,code,len(x));counts.append(len(x));cg.append(LedoitWolf().fit(x).covariance_)
                    vg.append(float(x[code].var(ddof=0)));market=ret['510300.SH'].iloc[i-L+1:i+1].dropna();vm.append(float(market.var(ddof=0)))
                cov=np.mean(cg,axis=0);fit_cache[key]=(cov,vg,vm,counts)
            cov,vg,vm,counts=fit_cache[key]
            scales[JOINT]=min(1.,np.sqrt(cov[1,1]/cov[0,0]));scales[SEP]=min(1.,np.sqrt(np.mean(vm)/np.mean(vg)));scales[ROBUST]=min(1.,np.sqrt(np.mean(vm)/max(vg)));scales[SELF]=min(1.,np.sqrt(vg[0]/vg[1]))
            assert scales[ROBUST]<=scales[SEP]+1e-12
        for model,c in scales.items():
            plans.extend(z.assign(rule=model,weight=z.weight*c).to_dict('records'));risk.append(dict(pool=pool,entry=entry,signal=signal,rule=model,asset='黄金' if isgold else '行业或现金',gold_budget=c if isgold else np.nan,long_n=counts[0] if counts else None,short_n=counts[1] if counts else None,gold_variance_long=vg[0] if vg else None,gold_variance_short=vg[1] if vg else None,market_variance=np.mean(vm) if vm else None))
    plans=pd.DataFrame(plans);plans.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(risk).to_csv(OUT/'gold_risk_estimates.csv',index=False);assert plans.signal.lt(plans.entry).all()
    # Exact archived candidate parity before judging new references.
    archived=pd.read_parquet(PREV/'targets.parquet');archived=archived[archived.rule.eq('仅黄金风险限仓')]
    cols=['pool','entry','signal','code','weight'];a=plans[plans.rule.eq(JOINT)&plans.pool.ne(PURE)][cols].sort_values(['pool','entry','code']).reset_index(drop=True);b=archived[cols].sort_values(['pool','entry','code']).reset_index(drop=True);pd.testing.assert_frame_equal(a,b,atol=1e-10,rtol=1e-10)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    source=(EXT/'account_engine.py').read_text(encoding='utf-8');engines={}
    for fee,s in [('标准费用',source),('双倍费用',source.replace('max(5.,','max(10.,').replace('*.0005','*.001'))]:
        eng=types.ModuleType(fee);exec(compile(s,fee+'.py','exec'),eng.__dict__);engines[fee]=eng
    # Read-only price lookup cache. The accounting algorithm itself is unchanged.
    lookup={c:{(d,'close'):v for d,v in zip(days,close[c].to_numpy())} for c in cs}
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    dd=days[(days>='2020-01-01')&(days<='2025-12-31')];hh=plans[plans.pool.eq('实盘归档池')&plans.rule.eq(JOINT)&plans.entry.between(dd[0],dd[-1])];codes=sorted(hh.code.unique());original_prices={c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in codes};cached_prices={c:types.SimpleNamespace(at=lookup[c]) for c in codes}
    exact=engines['标准费用'].ledger(original_prices,hh,dd,div);fast=engines['标准费用'].ledger(cached_prices,hh,dd,div)
    for a,b in zip(exact,fast):pd.testing.assert_frame_equal(a,b)
    results=[];curves=[];trades=[];pnls=[];gaps=[];cache={};count=0
    for (pool,model),g in plans.groupby(['pool','rule']):
        origin=g.entry.min();jobs=[('可得起点连续',origin,END),('历史截至2025',origin,pd.Timestamp('2025-12-31')),('历史截至2024',origin,pd.Timestamp('2024-12-31')),('共同2022至2025',pd.Timestamp('2022-01-01'),pd.Timestamp('2025-12-31')),('2026年内',pd.Timestamp('2026-01-01'),END),('2026前五月',pd.Timestamp('2026-01-01'),pd.Timestamp('2026-05-31')),('2026六月起',pd.Timestamp('2026-06-01'),END)]
        if origin.year<=2020:jobs += [('2020至2025',pd.Timestamp('2020-01-01'),pd.Timestamp('2025-12-31'))]
        if pool==PURE:jobs += [('早期2014至2018',origin,pd.Timestamp('2018-12-31')),('黄金2019至2025',pd.Timestamp('2019-01-01'),pd.Timestamp('2025-12-31'))]
        jobs += [(f'近{n}年',END-pd.DateOffset(years=n),END) for n in [5,3,1]]
        jobs += [(f'{y}独立',max(origin,pd.Timestamp(f'{y}-01-01')),min(END,pd.Timestamp(f'{y}-12-31'))) for y in range(origin.year,2027)]
        results.append(dict(pool=pool,rule=model,account='2010请求',requested_start='2010-01-01',requested_end=str(END.date()),fee_case='标准费用',coverage='基金或策略历史不足'))
        for label,start,stop in jobs:
            dd=days[(days>=start)&(days<=stop)]
            if dd[0]<origin:
                results.append(dict(pool=pool,rule=model,account=label,requested_start=str(start.date()),requested_end=str(stop.date()),fee_case='标准费用',coverage='固定池尚未成立'));continue
            hh=g[g.entry.between(dd[0],dd[-1])]
            for fee,eng in engines.items():
                if fee!='标准费用' and label not in ['历史截至2025','共同2022至2025','2026年内']:continue
                key=(pool,model,str(dd[0]),str(dd[-1]),fee)
                if key not in cache:
                    captured={}
                    def wrapped(prices,targets,calendar,dividends):
                        cached={c:types.SimpleNamespace(at=lookup[c]) for c in prices}
                        nav,tr,p,pos=eng.ledger(cached,targets,calendar,dividends);captured['pnl']=p;return nav,tr,p,pos
                    r,nav,tr,missing=account(types.SimpleNamespace(ledger=wrapped),close,rc,by,hh,dd,div,F.market,rates,label)
                    if len(missing):gaps.extend(missing.assign(pool=pool,rule=model,account=label,fee_case=fee).to_dict('records'))
                    if len(tr):
                        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
                    v=np.r_[10000,nav.value];draw=v/np.maximum.accumulate(v)-1;bt=int(draw.argmin());pk=int(np.flatnonzero(v[:bt+1]==v[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk;cache[key]=(r,nav,tr,captured['pnl']);count+=1
                r,nav,tr,p=cache[key];tag=dict(pool=pool,rule=model,account=label,fee_case=fee);rec=dict(r);rec.update(tag,requested_start=str(start.date()),requested_end=str(stop.date()));results.append(rec);curves.append(nav.reset_index().assign(**tag));trades.append(tr.assign(**tag));pnls.append(p.assign(**tag))
        print('GOLD_REFERENCE',pool,model,'unique ledgers',count,flush=True)
    pd.DataFrame(results).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False);pd.concat([x for x in trades if len(x)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'pnl.parquet',index=False);pd.DataFrame(gaps).to_csv(OUT/'held_quote_gaps.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(new_unique_cash_ledgers=count,price_cache_full_ledger_parity=True,archived_gold_cap_targets_reproduced=True,all_orders_have_real_quotes=True,fees_checked=True,profit_reconciled=True,held_quote_gap_observations=len(gaps),pure_gold_first_entry=str(pd.DataFrame(pure).entry.min().date()),no_live_change=True,no_newOOS=True),indent=2),encoding='utf-8');print('GOLD_REFERENCE_RESEARCH_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
