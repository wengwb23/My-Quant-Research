"""Broader history/cohorts and a causal average-exposure control; risk estimator refinements."""
from pathlib import Path
import sys,json,types,hashlib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from research_etf_frozen_validation import SPLITS
from research_gold_cash_robustness import account

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';OLD=ROOT/'research/results/research_benchmark_risk_budget_results';OUT=ROOT/'research/results/research_risk_budget_broad_validation_results';END=pd.Timestamp('2026-11-13')
BASE='黄金现金基线';JOINT='原联合风险预算';SEP='独立市场风险预算';ROBUST='长短窗较高风险限仓';AVG='历史平均仓位对照';MODELS=[BASE,JOINT,SEP,ROBUST,AVG]

def select(z):
    keep=z.A20.gt(z.A20.median())&z.priorA20.gt(z.priorA20.median())
    return pd.concat([z[keep].sort_values(['A20','vol20','code'],ascending=[False,True,True]),z[~keep].sort_values(['vol20','code'])]).head(5)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(date='2026-11-27',cutoff=str(END.date()),scope='Continuous available sectorETF history from2018Jun;fixed2020/2021/2022 category cohorts forward only;allshare full dynamic breadth;notbackfillfuturecohorts',models=MODELS,new_estimators='Separate LW portfolio covariance from unconditional marketMLEvariance;either meanportfolio variance or worst of252/60, same average marketvariance',average_control='Eachpool assetclass prior-only arithmetic average originaljointc, notaveragecomputedfromfuture;firstclassobservation uses1;zeroscash notincluded',parameters='Inherited252/60 min200/50,B.7,A20,5tilt; no threshold grid or maximumreturn selection',interpretation='Expanded repeated history notnewOOS;new cohorts and estimation alternatives exploratory',fees='.0005min5;double .001min10;10000capital100shares;ETFstamp0;cash0interest',no_live_change=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2018-06-01')].copy()
    coverage=pd.read_csv(EXT/'monthly_coverage.csv');valid=coverage[coverage.scope.eq('全目录分类纠正版')&coverage.entry.between('2018-06-01',str(END.date()))];assert valid.status.eq('ok').all()
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END]
    catalog=pd.read_parquet(STORE/'catalog.parquet');gold=catalog[catalog.name.str.contains('黄金ETF|上海金ETF',na=False)].copy();goldcodes=set(gold.ts_code)
    cs=sorted(set(reps.code)|goldcodes|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.)
    pools={'动态扩展2018六月':None};cohortrecords=[]
    for y in [2020,2021,2022]:
        d=reps.loc[reps.entry.ge(f'{y}-01-01'),'entry'].min();categories=set(reps.loc[reps.entry.eq(d),'category']);name=f'{y}初固定{len(categories)}类';pools[name]=(d,categories)
        cohortrecords.extend(dict(pool=name,known_signal=reps.loc[reps.entry.eq(d),'signal'].iloc[0],first_entry=d,category=c) for c in sorted(categories))
    pd.DataFrame(cohortrecords).to_csv(OUT/'cohort_definitions.csv',index=False)
    bases=[];monthly=[];goldlog=[];risk=[];plans=[]
    for pool,definition in pools.items():
        history={'行业ETF':[],'黄金':[]}
        for entry,z in reps.groupby('entry'):
            if definition is not None and entry<definition[0]:continue
            p=z if definition is None else z[z.category.isin(definition[1])]
            assert len(p)>=5,(pool,entry,len(p))
            b=float(z.breadth.iloc[0]);signal=z.signal.iloc[0];i=days.get_loc(signal)
            monthly.append(dict(pool=pool,entry=entry,signal=signal,eligible_ETFs=p.code.nunique(),index_keys=p.canonical_index.nunique(),industries=p.category.nunique(),full_breadth=b,pool_breadth=float(p.return20.gt(0).mean())))
            if b>=.7:
                chosen=select(p)[['entry','signal','code']].copy();chosen['weight']=[.3,.25,.2,.15,.1];asset='行业ETF'
            else:
                eligible=[]
                for r in gold.itertuples():
                    listed=pd.to_datetime(r.list_date,errors='coerce');ended=pd.to_datetime(r.delist_date,errors='coerce');q=by[r.ts_code].reindex(days[i-19:i+1])
                    if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal) or not (q.close.notna()&q.vol.gt(0)).all():continue
                    eligible.append((float(q.amount.mean()),r.ts_code))
                assert eligible;g=sorted(eligible,key=lambda x:(-x[0],x[1]))[0][1];r20=adj.at[signal,g]/adj.iloc[i-20][g]-1;r60=adj.at[signal,g]/adj.iloc[i-60][g]-1;on=bool(np.isfinite([r20,r60]).all() and r20>0 and r60>0)
                chosen=pd.DataFrame([dict(entry=entry,signal=signal,code=g if on else '510300.SH',weight=float(on))]);asset='黄金' if on else '现金';goldlog.append(dict(pool=pool,entry=entry,signal=signal,code=g,eligible_gold=len(eligible),r20=r20,r60=r60,invest=on))
            bases.extend(chosen.assign(pool=pool).to_dict('records'))
            active=chosen[chosen.weight.gt(0)];scales={model:1. for model in MODELS};vj=[];vp=[];vm=[];jointvm=[]
            if len(active):
                codes=list(active.code);w=active.weight.to_numpy()
                for length,minimum in [(252,200),(60,50)]:
                    x=ret[codes+['510300.SH']].iloc[i-length+1:i+1].dropna();assert len(x)>=minimum,(pool,entry,codes,len(x))
                    cj=LedoitWolf().fit(x).covariance_;cp=LedoitWolf().fit(x[codes]).covariance_;market=ret['510300.SH'].iloc[i-length+1:i+1].dropna();assert len(market)>=minimum
                    vj.append(float(w@cj[:-1,:-1]@w));jointvm.append(float(cj[-1,-1]));vp.append(float(w@cp@w));vm.append(float(market.var(ddof=0)))
                scales[JOINT]=min(1.,np.sqrt(np.mean(jointvm)/np.mean(vj)))
                scales[SEP]=min(1.,np.sqrt(np.mean(vm)/np.mean(vp)))
                scales[ROBUST]=min(1.,np.sqrt(np.mean(vm)/max(vp)))
                scales[AVG]=float(np.mean(history[asset])) if history[asset] else 1.
                assert scales[ROBUST]<=scales[SEP]+1e-12
                assert scales[SEP]**2*np.mean(vp)<=np.mean(vm)+1e-12 and scales[ROBUST]**2*max(vp)<=np.mean(vm)+1e-12
                priorcount=len(history[asset]);history[asset].append(scales[JOINT])
            else:priorcount=0
            for model,c in scales.items():
                plans.extend(chosen.assign(weight=chosen.weight*c,pool=pool,rule=model).to_dict('records'));risk.append(dict(pool=pool,rule=model,entry=entry,signal=signal,asset=asset,exposure=c if len(active) else 0.,prior_class_count=priorcount,original_joint_c=scales[JOINT],portfolio_var_long=vp[0] if vp else np.nan,portfolio_var_short=vp[1] if vp else np.nan,independent_market_var=np.mean(vm) if vm else np.nan))
    base=pd.DataFrame(bases);targets=pd.DataFrame(plans);audit=pd.DataFrame(risk);monthly=pd.DataFrame(monthly)
    base.to_parquet(OUT/'base_targets.parquet',index=False);targets.to_parquet(OUT/'targets.parquet',index=False);audit.to_csv(OUT/'risk_estimates.csv',index=False);monthly.to_csv(OUT/'monthly_coverage.csv',index=False);pd.DataFrame(goldlog).to_csv(OUT/'gold_selection_audit.csv',index=False)
    assert targets.signal.lt(targets.entry).all();assert targets.groupby(['pool','rule','entry']).weight.sum().le(1+1e-12).all()
    # The expanded pool must exactly reproduce the original strategy on the old shared history.
    archived=pd.read_parquet(OLD/'targets.parquet');archived=archived[archived.rule.eq('行业黄金均按宽基风险限仓')]
    parity=[]
    for newpool,oldpool in [('动态扩展2018六月','动态全行业'),('2020初固定11类','2020初固定11类')]:
        a=targets[targets.pool.eq(newpool)&targets.rule.eq(JOINT)&targets.entry.ge('2019-01-01')][['entry','signal','code','weight']].sort_values(['entry','code']).reset_index(drop=True);b=archived[archived.pool.eq(oldpool)][['entry','signal','code','weight']].sort_values(['entry','code']).reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,atol=1e-10,rtol=1e-10);parity.append(dict(pool=newpool,archived_pool=oldpool,matching_rows=len(a)))
    pd.DataFrame(parity).to_csv(OUT/'archived_target_parity.csv',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    actions=[]
    for pool,g in base.groupby('pool'):
        ee=sorted(g.entry.unique());stops=dict(zip(ee,ee[1:]+[END]))
        for row in g[g.weight.gt(0)].itertuples():
            d=by[row.code];dd=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dd:actions.append(dict(pool=pool,code=row.code,date=date,known=(row.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(row.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(actions).to_csv(OUT/'corporate_action_audit.csv',index=False);assert all(x['known'] for x in actions),[x for x in actions if not x['known']]
    s=(EXT/'account_engine.py').read_text(encoding='utf-8');engines={}
    for fee,code in [('标准费用',s),('双倍费用',s.replace('max(5.,','max(10.,').replace('*.0005','*.001'))]:
        eng=types.ModuleType(fee);exec(compile(code,fee+'.py','exec'),eng.__dict__);engines[fee]=eng
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    results=[];curves=[];tapes=[];pnls=[];gaps=[];cache={};count=0
    for (pool,model),g in targets.groupby(['pool','rule']):
        origin=g.entry.min();jobs=[('可得起点连续',origin,END),('历史截至2025',origin,pd.Timestamp('2025-12-31')),('历史截至2024',origin,pd.Timestamp('2024-12-31')),('共同2022至2025',pd.Timestamp('2022-01-01'),pd.Timestamp('2025-12-31')),('2026年内',pd.Timestamp('2026-01-01'),END),('2026前五月',pd.Timestamp('2026-01-01'),pd.Timestamp('2026-05-31')),('2026六月起',pd.Timestamp('2026-06-01'),END)]
        if origin.year<=2020:jobs += [('2020至2025',pd.Timestamp('2020-01-01'),pd.Timestamp('2025-12-31'))]
        if origin.year==2018:jobs += [('2018六月至年底',origin,pd.Timestamp('2018-12-31')),('早期2019至2021',pd.Timestamp('2019-01-01'),pd.Timestamp('2021-12-31'))]
        jobs += [(f'近{years}年',END-pd.DateOffset(years=years),END) for years in [5,3,1]]
        jobs += [(f'{y}独立',max(origin,pd.Timestamp(f'{y}-01-01')),min(END,pd.Timestamp(f'{y}-12-31'))) for y in range(origin.year,2027)]
        results.append(dict(pool=pool,rule=model,account='2010请求',requested_start='2010-01-01',requested_end=str(END.date()),fee_case='标准费用',coverage='不足以完整运行同定义ETF策略'))
        for label,start,stop in jobs:
            requested_days=days[(days>=start)&(days<=stop)]
            if len(requested_days)==0 or requested_days[0]<origin:
                results.append(dict(pool=pool,rule=model,account=label,requested_start=str(start.date()),requested_end=str(stop.date()),fee_case='标准费用',coverage='固定池当时尚未定义'));continue
            for fee in engines:
                if fee!='标准费用' and label not in ['历史截至2025','共同2022至2025','2026年内']:continue
                dd=days[(days>=start)&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];key=(pool,model,str(dd[0]),str(dd[-1]),fee)
                if key not in cache:
                    captured={};eng=engines[fee]
                    def wrapped(prices,targets,calendar,dividends):
                        v,tr,p,pos=eng.ledger(prices,targets,calendar,dividends);captured['pnl']=p;return v,tr,p,pos
                    r,nav,tr,missing=account(types.SimpleNamespace(ledger=wrapped),close,rawclose,by,hh,dd,div,F.market,rates,label)
                    if len(missing):gaps.extend(missing.assign(pool=pool,rule=model,account=label,fee_case=fee).to_dict('records'))
                    if len(tr):
                        minfee,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minfee,tr.amount*rate))
                    v=np.r_[10000,nav.value];draw=v/np.maximum.accumulate(v)-1;bt=int(draw.argmin());pk=int(np.flatnonzero(v[:bt+1]==v[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk
                    cache[key]=(r,nav,tr,captured['pnl']);count+=1
                r,nav,tr,pnl=cache[key];tags=dict(pool=pool,rule=model,account=label,fee_case=fee)
                results.append(dict(r,**{k:v for k,v in tags.items() if k!='account'},account=label,requested_start=str(start.date()),requested_end=str(stop.date()),coverage='complete'))
                curves.append(nav.reset_index().assign(**tags));tapes.append(tr.assign(**tags));pnls.append(pnl.assign(**tags))

        print('BROAD_RISK',pool,model,'unique ledgers',count,flush=True)
    m=pd.DataFrame(results);m.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False);pd.concat([x for x in tapes if len(x)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'pnl.parquet',index=False);pd.DataFrame(gaps).to_csv(OUT/'held_quote_gaps.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(unique_new_ledgers=count,archived_targets_reproduced=True,corporate_actions_explained=True,all_actual_orders_have_quotes=True,fees_checked=True,profit_reconciled=True,held_quote_gap_observations=len(gaps),average_exposure_uses_past_only=True,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8');print('BROAD_RISK_VALIDATION_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
