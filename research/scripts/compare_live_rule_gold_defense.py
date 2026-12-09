"""Separate live-archive universe from expanded pool; test gold-only exposure control."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';BROAD=ROOT/'research/results/research_risk_budget_broad_validation_results';PREV=ROOT/'research/results/test_simplified_gold_cash_strategy_results';OUT=ROOT/'research/results/compare_live_rule_gold_defense_results';END=pd.Timestamp('2026-11-13')
ORIGINAL='原广度择势';GOLD='黄金现金基线';CAP='仅黄金风险限仓';LIVE='实盘归档池';FULL='全目录动态池'

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-27',cutoff=str(END.date()),question='Compare actual archived live selection rules with goldcash defense;separate universe effects;test gold-only cap',live='Archived720 historical holdings match reconstructed live selection;not userbrokeractualPnL',cap='ONLY spotgold positive allocation c=min(1,sqrt(avgJointMarketVariance/avgJointGoldVariance)),252/60LW,min200/50;stock weights unchanged;not extra intramonth trades',exploratory='Gold-only variant proposed after observing previous riskcap asset profit bridge;not preregistered ornewOOS',cost='.0005min5;double.001min10;10000CNY100sharesETFstamp0;cash0interest',no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')
    parity=pd.read_csv(EXT/'legacy_parity.csv');assert parity.targets_match.all()
    h=pd.read_parquet(ROOT/'etf_dashboard_backtest_results/holdings.parquet');h=h[h.entry.ge('2020-01-01')].copy()
    months=pd.read_parquet(ROOT/'etf_dashboard_backtest_results/months.parquet');months=months[months.entry.ge('2020-01-01')].copy();assert months.status.eq('ok').all()
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('原720重建遗留版')&reps.entry.ge('2020-01-01')]
    for entry,z in h.groupby('entry'):
        breadth=float(months.loc[months.entry.eq(entry),'breadth'].iloc[0]);assert np.allclose(z.weight,[.3,.25,.2,.15,.1] if breadth>=.7 else [.2]*5)
    t=pd.read_parquet(BROAD/'base_targets.parquet');t['pool']=t.pool.replace({'动态扩展2018六月':FULL});t['rule']=GOLD
    cat=pd.read_parquet(STORE/'catalog.parquet');gold=cat[cat.name.str.contains('黄金ETF|上海金ETF',na=False)];goldcodes=set(gold.ts_code)
    existing=pd.read_parquet(PREV/'verified_targets.parquet');original=existing[existing.pool.eq('动态全行业')&existing.rule.eq('原低波')].assign(pool=FULL,rule=ORIGINAL)
    codes=sorted(set(h.code)|set(t.code)|set(original.code)|goldcodes|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.)
    live=[];signals=[]
    for row in months.itertuples():
        z=h[h.entry.eq(row.entry)][['entry','signal','code','weight']].copy()
        if row.breadth>=.7:chosen=z
        else:
            i=days.get_loc(row.signal);eligible=[]
            for r in gold.itertuples():
                listed=pd.to_datetime(r.list_date,errors='coerce');ended=pd.to_datetime(r.delist_date,errors='coerce');q=by[r.ts_code].reindex(days[i-19:i+1])
                if pd.isna(listed) or listed>row.signal or (pd.notna(ended) and ended<=row.signal) or not (q.close.notna()&q.vol.gt(0)).all():continue
                eligible.append((float(q.amount.mean()),r.ts_code))
            assert eligible;g=sorted(eligible,key=lambda a:(-a[0],a[1]))[0][1];r20=adj.at[row.signal,g]/adj.iloc[i-20][g]-1;r60=adj.at[row.signal,g]/adj.iloc[i-60][g]-1;on=bool(np.isfinite([r20,r60]).all() and r20>0 and r60>0)
            chosen=pd.DataFrame([dict(entry=row.entry,signal=row.signal,code=g if on else '510300.SH',weight=float(on))])
        live.extend(chosen.assign(pool=LIVE,rule=GOLD).to_dict('records'));signals.append(dict(pool=LIVE,entry=row.entry,signal=row.signal,breadth=row.breadth,branch='行业' if row.breadth>=.7 else '黄金' if chosen.weight.sum()>0 else '现金'))
    t=pd.concat([t,pd.DataFrame(live)],ignore_index=True);cap=[];audit=[]
    for (pool,entry),z in t.groupby(['pool','entry']):
        signal=z.signal.iloc[0];active=z[z.weight.gt(0)];c=1.;isgold=bool(len(active) and active.code.isin(goldcodes).all())
        if isgold:
            code=active.code.iloc[0];i=days.get_loc(signal);covs=[]
            for length,minimum in [(252,200),(60,50)]:
                x=ret[[code,'510300.SH']].iloc[i-length+1:i+1].dropna();assert len(x)>=minimum;covs.append(LedoitWolf().fit(x).covariance_)
            cov=np.mean(covs,axis=0);c=min(1.,np.sqrt(cov[1,1]/cov[0,0]));assert c*c*cov[0,0]<=cov[1,1]+1e-12
        cap.extend(z.assign(weight=z.weight*c,rule=CAP).to_dict('records'));audit.append(dict(pool=pool,entry=entry,signal=signal,asset='黄金' if isgold else '行业或现金',gold_budget=c if isgold else np.nan))
    plans=pd.concat([t,pd.DataFrame(cap),h.assign(pool=LIVE,rule=ORIGINAL),original],ignore_index=True)
    plans.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'gold_budget_audit.csv',index=False);pd.DataFrame(signals).to_csv(OUT/'live_state_audit.csv',index=False);assert plans.signal.lt(plans.entry).all()
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    actions=[]
    for (pool,rule),g in plans.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());stop=dict(zip(ee,ee[1:]+[END]))
        for r in g[g.weight.gt(0)].itertuples():
            d=by[r.code];dd=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>r.entry)&(d.index<=stop[r.entry])]
            for date in dd:actions.append(dict(pool=pool,rule=rule,code=r.code,date=date,known=(r.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(r.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(actions).to_csv(OUT/'corporate_action_audit.csv',index=False);assert all(r['known'] for r in actions),[r for r in actions if not r['known']]
    source=(EXT/'account_engine.py').read_text(encoding='utf-8');engines={}
    for fee,s in [('标准费用',source),('双倍费用',source.replace('max(5.,','max(10.,').replace('*.0005','*.001'))]:
        eng=types.ModuleType(fee);exec(compile(s,fee+'.py','exec'),eng.__dict__);engines[fee]=eng
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    results=[];curves=[];tapes=[];pnls=[];gaps=[];cache={};count=0
    for (pool,rule),g in plans.groupby(['pool','rule']):
        origin=g.entry.min();jobs=[('2020至2025','2020-01-01','2025-12-31'),('共同2022至2025','2022-01-01','2025-12-31'),('2026年内','2026-01-01',str(END.date())),('2026六月起','2026-06-01',str(END.date()))]
        jobs += [(f'近{n}年',str((END-pd.DateOffset(years=n)).date()),str(END.date())) for n in [5,3,1]]
        jobs += [(f'{y}独立',f'{y}-01-01',str(min(END,pd.Timestamp(f'{y}-12-31')).date())) for y in range(2020,2027)]
        if pool not in [LIVE,FULL]:
            jobs=[j for j in jobs if j[0] in ['共同2022至2025','2026年内','2026六月起']]
        results.append(dict(pool=pool,rule=rule,account='2010请求',coverage='真实同定义行业ETF历史不足',requested_start='2010-01-01',requested_end=str(END.date()),fee_case='标准费用'))
        for label,start,end in jobs:
            dd=days[(days>=pd.Timestamp(start))&(days<=pd.Timestamp(end))]
            if dd[0]<origin:
                results.append(dict(pool=pool,rule=rule,account=label,coverage='固定池尚未定义',requested_start=start,requested_end=end,fee_case='标准费用'));continue
            hh=g[g.entry.between(dd[0],dd[-1])]
            for fee,engine in engines.items():
                if fee!='标准费用' and label not in ['2020至2025','共同2022至2025','2026年内']:continue
                key=(pool,rule,str(dd[0]),str(dd[-1]),fee)
                if key not in cache:
                    captured={}
                    def wrapped(prices,targets,cal,dividends):
                        n,tr,p,pos=engine.ledger(prices,targets,cal,dividends);captured['pnl']=p;return n,tr,p,pos
                    r,nav,tr,missing=account(types.SimpleNamespace(ledger=wrapped),close,rc,by,hh,dd,div,F.market,rates,label)
                    if len(missing):gaps.extend(missing.assign(pool=pool,rule=rule,account=label,fee_case=fee).to_dict('records'))
                    if len(tr):
                        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
                    v=np.r_[10000,nav.value];d=v/np.maximum.accumulate(v)-1;bt=int(d.argmin());pk=int(np.flatnonzero(v[:bt+1]==v[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk;cache[key]=(r,nav,tr,captured['pnl']);count+=1
                r,nav,tr,p=cache[key];tag=dict(pool=pool,rule=rule,account=label,fee_case=fee);out=dict(r);out.update(tag,requested_start=start,requested_end=end);results.append(out);curves.append(nav.reset_index().assign(**tag));tapes.append(tr.assign(**tag));pnls.append(p.assign(**tag))
        print('LIVE_GOLD_COMPARISON',pool,rule,'unique ledgers',count,flush=True)
    pd.DataFrame(results).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False);pd.concat([x for x in tapes if len(x)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'pnl.parquet',index=False);pd.DataFrame(gaps).to_csv(OUT/'held_price_gaps.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(unique_new_ledgers=count,live_archived_targets_have_matching_reconstruction=True,all_corporate_actions_explained=True,fees_and_actual_quotes_checked=True,profit_reconciled=True,held_quote_gap_observations=len(gaps),no_live_change=True,no_newOOS=True),indent=2),encoding='utf-8');print('LIVE_GOLD_COMPARISON_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
