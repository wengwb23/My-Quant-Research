"""Stage review: frozen S001 versus passive500 and all-continuing500 execution.
Run: python run.py research_stage_execution_review.py
"""
from pathlib import Path
import importlib.util,json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import ledger,metrics
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_stage_execution_review_results';CACHE=ROOT/'etf_dashboard_backtest_results';STORE=ROOT/'data/etf_full_history_2010'

def extended_ledger(prices,targets,days,dividends,terminal=False,passive_band=0.,skips=None,early_exits=None,filter_all=False):
    codes=list(prices);q={c:0 for c in codes};cash=10000.;pending={};receivable=0.;prev={c:None for c in codes};lastvalue=10000.;nav=[];pnl=[];trades=[];positions=[];previous_weights={}
    for date in days:
        daily={c:0. for c in codes}
        for c in codes:
            price=float(prices[c].at[date,'close']);old=q[c];ratio=SPLITS.get((c,date.strftime('%Y%m%d')),1.)
            if old:
                n=old*ratio;mode=ROUNDING.get((c,date.strftime('%Y%m%d')),0);q[c]=int(np.floor(n) if mode==1 else np.ceil(n) if mode==2 else round(n));assert price>0
                daily[c]+=q[c]*price-old*prev[c]
                action=dividends[(dividends.ts_code.eq(c))&dividends.ex_date.eq(date)]
                for a in action.itertuples():
                    amount=old*a.div_cash;receivable+=amount;pending[a.pay_date]=pending.get(a.pay_date,0)+amount;daily[c]+=amount
        cash+=pending.pop(date,0.)
        # Paid receivable is recovered from its due-date cumulative amount separately.
        paid=sum(v for k,v in list(pending.items()) if k<date)
        if paid:raise ValueError('Dividend payment date absent from calendar')
        # Recompute outstanding receivable directly from pending to avoid roundoff drift.
        receivable=sum(pending.values())
        selected=targets[targets.entry.eq(date)];entry=len(selected)>0;force=terminal and date==days[-1];early=early_exits is not None and date in early_exits
        if entry or force or early:
            equity=cash+sum(q[c]*float(prices[c].at[date,'close']) for c in codes);desired={c:0 for c in codes}
            if not force:
                if entry:
                    for row in selected.itertuples():desired[row.code]=int(equity*row.weight/float(prices[row.code].at[date,'close'])/100+1e-10)*100
                else:
                    desired=q.copy()
                    for c in early_exits[date]:
                        if c in desired:desired[c]=0
                current_weights=dict(zip(selected.code,selected.weight)) if entry else previous_weights
                for c in codes:
                    diff=desired[c]-q[c];amount=abs(diff)*float(prices[c].at[date,'close'])
                    same_weight=c in previous_weights and c in current_weights and abs(previous_weights[c]-current_weights[c])<1e-10
                    if q[c]>0 and desired[c]>0 and (same_weight or filter_all) and 0<amount<passive_band:
                        if skips is not None:skips.append(dict(date=date,code=c,shares=diff,amount=amount,weight=current_weights[c]))
                        desired[c]=q[c]
                previous_weights=current_weights
            for side in ['sell','buy']:
                for c in sorted(codes):
                    diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])
                    if side=='sell' and diff<0:
                        amount=-diff*price;fee=max(5.,amount*.0005);cash+=amount-fee;q[c]+=diff
                    elif side=='buy' and diff>0:
                        diff=(diff//100)*100
                        while diff>0 and diff*price+max(5.,diff*price*.0005)>cash+1e-8:diff-=100
                        if diff<=0:continue
                        amount=diff*price;fee=max(5.,amount*.0005);cash-=amount+fee;q[c]+=diff
                    else:continue
                    daily[c]-=fee;trades.append(dict(date=date,code=c,shares=diff,price=price,amount=amount,fee=fee,side=side,terminal=force,early_exit=bool(early and not entry and not force)))
        value=cash+sum(q[c]*float(prices[c].at[date,'close']) for c in codes)+receivable
        assert cash>=-1e-7 and np.isclose(sum(daily.values()),value-lastvalue,atol=1e-6),(date,sum(daily.values()),value-lastvalue)
        nav.append(dict(date=date,value=value,cash=cash,receivable=receivable));lastvalue=value
        for c in codes:
            pnl.append(dict(date=date,code=c,pnl=daily[c]));prev[c]=float(prices[c].at[date,'close'])
            if q[c]:positions.append(dict(date=date,code=c,shares=q[c],value=q[c]*prev[c]))
    return pd.DataFrame(nav).set_index('date'),pd.DataFrame(trades),pd.DataFrame(pnl),pd.DataFrame(positions)

def main():
    OUT.mkdir(exist_ok=True)
    fee_policy=json.loads((ROOT/'etf_fee_policy.json').read_text());assert fee_policy['commission_rate_each_side']==.0005 and fee_policy['minimum_commission_cny_per_order']==5 and fee_policy['strategy_simulated_sell_stamp_duty_rate']==0
    protocol=dict(extension='all continuing-position adjustments under500, including changed prescribed weights; new/full exits protected',candidate='passive500: existing position and rounded target both positive; previous prescribed weight equals current; 0<adjustment_value<500CNY. New, exits, changed prescribed weights not filtered.',threshold_fixed=True,capital=10000,commission=.0005,minimum=5,ETF_stamp=0,main_endpoint='mark to market, no artificial terminal sale',dates='2026-11-18 complete daily cutoff; archived2026 choices not changed',scope='Execution-only same-pool comparison, not full-market new selection or new OOS',costs=['standard','double_fees'],no_live_change=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    reuse='--reuse-prices' in sys.argv
    months=pd.read_parquet(CACHE/'months.parquet');holds=pd.read_parquet(CACHE/'holdings.parquet');codes=json.loads((CACHE/'codes.json').read_text());p=pd.read_parquet(OUT/'prices_used.parquet' if reuse else CACHE/'prices.parquet');oldend=p.date.max();tail=[]
    for code in ([] if reuse else codes):
        path=STORE/f'daily/{code}.parquet'
        if path.exists():
            d=pd.read_parquet(path);tail.append(d[d.date.gt(oldend)])
    inputs=ROOT/'research/results/research_etf_short_shocks_results/inputs'
    for path in ([] if reuse else inputs.glob('fund_daily_*.parquet')):
        af=inputs/('fund_adj_'+path.stem.split('_')[-1]+'.parquet')
        if not af.exists():continue
        d=pd.read_parquet(path).merge(pd.read_parquet(af)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;tail.append(d[d.ts_code.isin(codes)&d.date.gt(oldend)])
    p=pd.concat([p,*[d for d in tail if len(d)]],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');p.to_parquet(OUT/'prices_used.parquet',index=False)
    marketdays=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(inputs/'market300.parquet').trade_date)).sort_values()
    end=min(p.date.max(),marketdays.max(),pd.Timestamp('2026-11-18'));calendar=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(int).eq(1),'cal_date'])).union(marketdays).sort_values();days=days[(days<=end)&(days>=pd.Timestamp('2010-01-01'))];assert days[-1]==end
    cs=codes;close=p.pivot(index='date',columns='ts_code',values='close').reindex(index=days,columns=cs);opening=p.pivot(index='date',columns='ts_code',values='open').reindex_like(close);af=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(close);sp=np.ones(close.shape);rd=np.zeros(close.shape,dtype=np.int32);dv=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date);assert not div.duplicated(['ts_code','ex_date']).any()
    for (code,stamp),ratio in SPLITS.items():
        d=pd.Timestamp(stamp)
        if code in cs and d in days:sp[days.get_loc(d),cs.index(code)]=ratio;rd[days.get_loc(d),cs.index(code)]=ROUNDING.get((code,stamp),0)
    for row in div.itertuples():
        if row.ex_date in days:dv[days.get_loc(row.ex_date),cs.index(row.ts_code)]=row.div_cash;pay[days.get_loc(row.ex_date),cs.index(row.ts_code)]=days.searchsorted(row.pay_date)
    unresolved=[]
    for row in holds.itertuples():
        nxt=months.entry[months.entry.gt(row.entry)];stop=nxt.min() if len(nxt) else end;a=af[row.code].loc[row.entry:stop];changed=a.diff().abs().gt(1e-9)
        for d in a.index[changed]:
            if (row.code,d.strftime('%Y%m%d')) not in SPLITS and not (div.ts_code.eq(row.code)&div.ex_date.eq(d)).any():unresolved.append((row.code,str(d.date())))
    assert not unresolved,unresolved
    # Existing independently tested audit engine; copy to this result folder, keeping old research immutable.
    source=(ROOT/'research/results/research_etf_turnover_value_results/audit_engine.py').read_text(encoding='utf-8');assert source.count('terminal=t==ends[s]')==1;source=source.replace('terminal=t==ends[s]','terminal=False').replace('def simulate_audit(','def simulate_passive(');path=OUT/'passive_engine.py'
    if not path.exists() or path.read_text(encoding='utf-8')!=source:path.write_text(source,encoding='utf-8')
    sys.path.insert(0,str(OUT));from passive_engine import simulate_passive
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(CACHE/'rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');market=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    known=pd.merge_asof(pd.DataFrame({'date':days}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct;rf=(1+known.shift()/100)**(1/252)-1
    windows=[('2010以来',pd.Timestamp('2010-01-01')),('近五年',end-pd.DateOffset(years=5)),('近三年',end-pd.DateOffset(years=3)),('近一年',end-pd.DateOffset(years=1)),('2026年初',pd.Timestamp('2026-01-01')),('2026六月',pd.Timestamp('2026-06-01'))]
    globalend=end
    windows=[(label,start,globalend) for label,start in windows]+[(f'{year}年独立',pd.Timestamp(year,1,1),min(globalend,pd.Timestamp(year,12,31))) for year in range(2014,2027)]
    rows=[];curves=[];skiprows=[];assertions=[];outputs={}
    for label,start,end in windows:
        offset=int(days.searchsorted(start));dd=days[(days>=start)&(days<=end)];end=dd[-1];mm=months[months.entry.ge(dd[0])&months.entry.le(end)];ids=np.full((3,len(mm),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
        for j,r in enumerate(mm.itertuples()):
            z=holds[holds.entry.eq(r.entry)];ids[:,j,:len(z)]=[cs.index(c) for c in z.code];weights[:,j,:len(z)]=z.weight
        entries=np.tile(np.array([dd.get_loc(x) for x in mm.entry],dtype=np.int32),(3,1));ends=np.full(3,len(dd)-1,dtype=np.int32);modes=np.zeros(3,dtype=np.int32);bands=np.tile(np.array([0.,500.,500.])[:,None],(1,len(mm)));filter_modes=np.array([1,1,0],dtype=np.int32);draws=np.ones((3,len(mm),len(cs)));probs=np.zeros(3);stop=offset+len(dd);pi=pay[offset:stop].copy();pi[pi>=0]-=offset
        for cost,rate,minimum in [('standard',.0005,5.),('double_fees',.001,10.)]:
            output=simulate_passive(ids,weights,entries,ends,modes,np.array([[rate,0.],[rate,0.],[rate,0.]]),np.full(3,minimum),close.ffill().fillna(0).to_numpy()[offset:stop],opening.fillna(0).to_numpy()[offset:stop],close.fillna(0).to_numpy()[offset:stop],sp[offset:stop],rd[offset:stop],dv[offset:stop],pi,bands,filter_modes,draws,probs);outputs[label,cost]=output
            for k,name in enumerate(['原版','被动500','延续仓小额500']):
                v=output[0][k];assert np.isfinite(v).all();nav=pd.DataFrame({'value':v},index=dd);r=nav.value.pct_change(fill_method=None);excess=r-rf.reindex(dd);fit=pd.concat([(r-rf.reindex(dd)).rename('y'),(market.reindex(dd)-rf.reindex(dd)).rename('x')],axis=1).dropna();beta,alpha=np.polyfit(fit.x,fit.y,1);curve=np.r_[10000.,v];draw=curve/np.maximum.accumulate(curve)-1;t=int(draw.argmin());peak=int(np.flatnonzero(curve[:t+1]==curve[:t+1].max())[-1]);hits=np.flatnonzero(curve[t+1:]>=curve[peak]);repair=int(hits[0]+1) if len(hits) else None;first=holds.loc[holds.entry.ge(dd[0])&holds.entry.le(end),'entry'].min();bad=mm[mm.status.ne('ok')]
                rows.append(dict(window=label,requested_start=str(start.date()),start=str(dd[0].date()),end=str(end.date()),first_trade=str(first.date()) if pd.notna(first) else None,first_signal=str(mm.loc[mm.status.eq('ok'),'signal'].min().date()) if mm.status.eq('ok').any() else None,valid_signal_months=int(mm.status.eq('ok').sum()),unavailable_months=len(bad),coverage_status='complete_archived_targets' if len(bad)==0 else 'incomplete_not_formal_performance',rule=name,cost=cost,final=v[-1],net_return=v[-1]/10000-1,cagr=(v[-1]/10000)**(365.25/(end-dd[0]).days)-1,volatility=r.std()*np.sqrt(252),sharpe=excess.mean()/excess.std()*np.sqrt(252) if excess.notna().sum()==len(dd)-1 else np.nan,alpha=alpha*252,beta=beta,alpha_beta_observations=len(fit),alpha_beta_first=str(fit.index.min().date()),max_drawdown=draw[t],peak=str(dd[max(0,peak-1)].date()),trough=str(dd[max(0,t-1)].date()),peak_to_trough_trading_days=t-peak,recovery=str(dd[t+repair-1].date()) if repair is not None else None,recovery_trading_days=repair,peak_to_recovery_trading_days=t-peak+repair if repair is not None else None,unrecovered_observation_days=len(curve)-1-t if repair is None else None,turnover=output[2][k]/(2*np.mean(v)),rebalance_days=int(output[4][k]),orders=int(output[3][k]),fees=output[1][k],skip_requests=int(output[5][k,0]),max_single_weight_gap=output[5][k,7],unavailable_months_after_first=int((bad.entry.ge(first)).sum()) if pd.notna(first) else 0))
                curves.extend(dict(window=label,cost=cost,rule=name,date=d,value=x) for d,x in zip(dd,v))
            if cost=='standard':
                for j,r in enumerate(mm.itertuples()):
                    for c in np.flatnonzero(output[6][1,j]):skiprows.append(dict(window=label,date=r.entry,code=cs[c],requested_shares=int(output[6][1,j,c]),reference_amount=abs(output[6][1,j,c])*close.at[r.entry,cs[c]]))
        print('DONE',label,flush=True)
    # Independent daily-ledger validation of the candidate, including actual suppressed requests.
    price_dict={c:p[p.ts_code.eq(c)].set_index('date').sort_index() for c in cs};audit=[]
    for label,start in [('2026年初','2026-01-01'),('2026六月','2026-06-01')]:
        dd=days[days>=start];hh=holds[holds.entry.ge(dd[0])];skips=[]
        for k,band in enumerate([0.,500.,500.]):
            relevant={c:price_dict[c].reindex(dd) for c in hh.code.unique()};assert all(v.close.gt(0).all() for v in relevant.values())
            skips=[]
            nav,trades,pnl,positions=extended_ledger(relevant,hh,dd,div,passive_band=band,skips=skips if band else None,filter_all=k==2);fast=outputs[label,'standard'];assert np.allclose(nav.value,fast[0][k],atol=1e-6),(label,band);assert np.isclose(trades.fee.sum(),fast[1][k]);assertions.append(dict(window=label,rule=['原版','被动500','延续仓小额500'][k],exact_ledger_match=True))
            if band:
                prefix=('ytd' if label=='2026年初' else 'june')+('_all' if k==2 else '_passive');trades.to_csv(OUT/f'{prefix}_candidate_trades.csv',index=False);positions.to_parquet(OUT/f'{prefix}_candidate_positions.parquet',index=False);pd.DataFrame(skips).to_csv(OUT/f'{prefix}_suppressed_requests.csv',index=False)
                for a in (skips if k==1 else []):audit.append(dict(window=label,**a))
    # Protected decisions: suppressed requests must concern same prescribed weight and a continuing ETF.
    for a in audit:
        now=holds[holds.entry.eq(a['date'])];earlier=months.entry[months.entry.lt(a['date'])].max();before=holds[holds.entry.eq(earlier)];assert a['code'] in set(now.code)&set(before.code);assert np.isclose(now.set_index('code').at[a['code'],'weight'],before.set_index('code').at[a['code'],'weight']);assert 0<a['amount']<500
    stats=pd.DataFrame(rows);stats.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(curves).to_parquet(OUT/'daily_nav.parquet',index=False);pd.DataFrame(skiprows).to_csv(OUT/'all_suppressed_requests.csv',index=False);pd.DataFrame(assertions).to_csv(OUT/'independent_ledger_checks.csv',index=False)
    expected=pd.read_csv(ROOT/'research/results/review_strategy_2026_results/account_metrics.csv')
    assert np.isclose(stats.query("window=='2026年初' and rule=='原版' and cost=='standard'").final.iloc[0],expected.final.iloc[0])
    assert np.isclose(stats.query("window=='2026六月' and rule=='原版' and cost=='standard'").final.iloc[0],expected.final.iloc[2])
    end=globalend
    paired=[]
    for (window,cost),g in stats.groupby(['window','cost']):
        b=g[g.rule.eq('原版')].iloc[0]
        for name in ['被动500','延续仓小额500']:
            c=g[g.rule.eq(name)].iloc[0]
            paired.append(dict(window=window,cost=cost,rule=name,base_return=b.net_return,candidate_return=c.net_return,delta_pp=(c.net_return-b.net_return)*100,extra_net_yuan=c.final-b.final,fees_saved=b.fees-c.fees,other_path_pnl=(c.final-b.final)-(b.fees-c.fees),orders_saved=b.orders-c.orders,max_single_weight_gap=c.max_single_weight_gap,unavailable_months=b.unavailable_months,coverage_status=b.coverage_status))
    pd.DataFrame(paired).to_csv(OUT/'paired_comparison.csv',index=False)
    coverage=dict(source_metadata_ETF=720,archived_actual_selected_ETF=holds.code.nunique(),price_ETF=len(cs),archived_months=len(months),valid_signal_months=int(months.status.eq('ok').sum()),source_first_trade=str(holds.entry.min().date()),end=str(end.date()),rates_last=str(rates.date.max().date()),no_new_OOS=True,no_live_change=True,holdings_hash=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest())
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2))
    catalog=pd.read_parquet(STORE/'catalog.parquet');meta=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet').drop_duplicates('ts_code').set_index('ts_code');chosen=meta.reindex(holds.code.unique());coverage.update(local_catalog_products=len(catalog),selected_index_name_groups=chosen.benchmark.nunique(),selected_category_proxy_groups=chosen.category_proxy.nunique(),selection_pool_size_by_month='not archived; unknown, not reconstructed',catalog_outside_frozen_metadata=len(set(catalog.ts_code)-set(meta.index)))
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2))
    pool=months.copy();pool['selected_products']=pool.entry.map(holds.groupby('entry').code.nunique()).fillna(0).astype(int);pool.to_csv(OUT/'monthly_coverage.csv',index=False)
    stats['scheduled_rebalance_per_year']=stats.rebalance_days/((pd.to_datetime(stats.end)-pd.to_datetime(stats.start)).dt.days/365.25)
    stats.to_csv(OUT/'metrics.csv',index=False)
    # Same-start independent buy-and-hold cash benchmark; do not backfill prelisting.
    benchrows=[];benchcurves=[]
    for label,start,stop_date in windows:
        dd=days[(days>=start)&(days<=stop_date)];bp=price_dict['510300.SH'].reindex(dd)
        if not bp.close.gt(0).all():
            benchrows.append(dict(account=label,coverage_status='benchmark_not_available_for_full_window'));continue
        targets=pd.DataFrame([dict(entry=dd[0],code='510300.SH',weight=1.)])
        bn,bt,_,_=ledger({'510300.SH':bp},targets,dd,div)
        bm=metrics(bn,bt,market,rates,label);bm['coverage_status']='complete';benchrows.append(bm)
        benchcurves.extend(dict(window=label,date=d,value=v) for d,v in bn.value.items())
    pd.DataFrame(benchrows).to_csv(OUT/'benchmark_metrics.csv',index=False)
    benchcurves=pd.DataFrame(benchcurves);benchcurves.to_parquet(OUT/'benchmark_daily_nav.parquet',index=False)
    cv=pd.DataFrame(curves);plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,label in zip(axs.flat,['2010以来','近五年','近三年','近一年','2026年初','2026六月']):
        for name in ['原版','被动500','延续仓小额500']:
            z=cv[cv.window.eq(label)&cv.cost.eq('standard')&cv.rule.eq(name)];ax.plot(z.date,z.value/10000-1,label=name,lw=1.2)
        bz=benchcurves[benchcurves.window.eq(label)]
        if len(bz):ax.plot(bz.date,bz.value/10000-1,label='沪深300 ETF买持',color='gray',ls='--',lw=1.)
        ax.set_title(label+('（长历史信号不全）' if label=='2010以来' else '独立1万元'));ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
    fig.suptitle('固定原信号，仅改变小额调仓执行｜至'+str(end.date()));fig.savefig(OUT/'account_comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for ax,label in zip(axs,['近五年','2026六月']):
        for name in ['原版','被动500','延续仓小额500']:
            z=cv[cv.window.eq(label)&cv.cost.eq('standard')&cv.rule.eq(name)];v=np.r_[10000.,z.value];ax.plot(z.date,(v/np.maximum.accumulate(v)-1)[1:],label=name)
        bz=benchcurves[benchcurves.window.eq(label)]
        if len(bz):
            bv=np.r_[10000.,bz.value];bd=(bv/np.maximum.accumulate(bv)-1)[1:];assert (bd<=1e-12).all();ax.plot(bz.date,bd,label='沪深300 ETF买持',color='gray',ls='--',lw=1.)
        ax.set_title(label+'回撤');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend();ax.tick_params(axis='x',rotation=25)
    fig.savefig(OUT/'drawdown_comparison.png',dpi=160);plt.close(fig)
    (OUT/'checks.json').write_text(json.dumps(dict(independent_2026_ledgers_match=True,baseline_matches_old_review=True,corporate_action_audit_pass=True,rule_targets_unchanged=True,no_live_change=True),indent=2))
    from check_execution_filter_extension import main as check_boundaries
    check_boundaries()
    from build_stage_review_report import main as write_report
    write_report()
    print(pd.DataFrame(paired).query("cost=='standard'").to_string(index=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
