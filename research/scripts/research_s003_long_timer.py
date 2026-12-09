"""Test the frozen red timing gate against its same-leader reference on older ETF data."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_paper import QUOTE_COLUMNS, evaluate_month, load_dividends
from etf_dividend_shadow import PROXIES, exposure, read_snapshot, shadow_catalog
from etf_review_candidate import gold_signal
from research_current_gold_defense import ROOT, plt
from research_s003_product_attribution import STORE, market_inputs


OUT=ROOT/'research/results/research_s003_long_timer_results'
REF=ROOT/'research/results/research_extended_price_history_results'
IDX=ROOT/'data/sector_proxy_2010_20261113'
ARCHIVE,EXPANDED,PROXY='原档现金月','扩展真实ETF','固定十行业代理'
CODES=('510300.SH','510500.SH')


def sector_index():
    meta=pd.read_parquet(IDX/'index_metadata.parquet')
    sectors=meta.loc[~meta.ts_code.isin(['000300.SH','000905.SH']),'ts_code']
    assert len(sectors)==10
    extended=pd.read_parquet(OUT/'十行业指数补充行情.parquet')
    data=pd.concat([pd.read_parquet(IDX/f'{code}.parquet')[['date','ts_code','close']]
                    for code in sectors]+[extended.loc[extended.ts_code.isin(sectors),['date','ts_code','close']]])
    closes=data.pivot(index='date',columns='ts_code',values='close').sort_index()
    assert closes.notna().all().all()
    return closes.pct_change(20,fill_method=None).gt(0).sum(axis=1)/len(sectors)


def monthly_options(panel,gold,dates,latest,audit,red):
    real=pd.read_csv(REF/'monthly_coverage.csv',parse_dates=['signal','entry'])
    real=real[real.scope.eq('全目录分类纠正版')].set_index('signal')
    breadth=sector_index()
    red_quotes=panel[panel.ts_code.isin(set(red.index)|set(CODES))]
    prices=red_quotes.pivot(index='date',columns='ts_code',values='adj_close').reindex(index=dates)
    amount=red_quotes.pivot(index='date',columns='ts_code',values='amount').reindex(index=dates,columns=red.index)
    prices=prices.reindex(columns=red.index.union(CODES))
    listed=pd.to_datetime(red.list_date,format='%Y%m%d',errors='coerce')
    ended=pd.to_datetime(red.delist_date,format='%Y%m%d',errors='coerce')
    gold_quotes=panel[panel.ts_code.isin(gold.index)]
    original=pd.read_csv(ROOT/'research/results/research_s002_mechanism_challenges_results/机制样本.csv',
                         parse_dates=['signal'])
    pools={dt:q[['code','shock','amount']].rename(columns={'shock':'vol_ratio','amount':'amount20'})
           for dt,q in original[original.red].groupby('signal')}
    for file in (ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json'):
        snap=read_snapshot(file)
        if snap['regime']=='cash':
            p=pd.DataFrame(snap['pool'])
            pools[pd.Timestamp(snap['signal_date'])]=p.loc[p.eligible&p.representative,['code','vol_ratio','amount20']]
    same_date,representatives=[],[]
    for entry in dates.to_series().groupby(dates.to_period('M')).first():
        if entry.year<2010 or entry>latest:
            continue
        pos=dates.get_loc(entry)
        if not pos:
            same_date.extend(dict(scope=scope,signal=pd.NaT,entry=entry,stop=pd.NaT,reason='无上月信号',
                                  code=None,trigger=False,breadth=np.nan,indexes=0,closed=False)
                             for scope in (ARCHIVE,EXPANDED,PROXY))
            continue
        signal=dates[pos-1]
        next_month=dates[(dates>entry)&(dates.to_period('M')!=entry.to_period('M'))]
        stop=next_month[0] if len(next_month) else pd.NaT
        window=prices.loc[:signal].tail(253)
        minute=amount.loc[:signal].tail(60)
        pool=red[['benchmark_key']].assign(code=red.index)
        pool['eligible']=(len(window)>=61)&(listed.le(signal)&(ended.isna()|ended.gt(signal))&
                          window.tail(61).gt(0).all().reindex(red.index)&minute.tail(20).mean().ge(5000))
        pool['amount20']=minute.tail(20).mean()
        pool['vol_ratio']=minute.tail(5).mean()/minute.mean()
        reps=(pool[pool.eligible].reset_index(drop=True).sort_values(['amount20','code'],ascending=[False,True])
              .drop_duplicates('benchmark_key'))
        if reps.empty:
            leader=None
        else:
            leader=reps.iloc[0].code
        try:
            gold_code,g20,g60=gold_signal(gold_quotes,gold,signal)
        except ValueError:
            gold_code,g20,g60=None,np.nan,np.nan
        gold_state=None if not np.isfinite([g20,g60]).all() else bool(g20>0 and g60>0)
        true_b=real.at[signal,'breadth'] if signal in real.index and real.at[signal,'status']=='ok' else np.nan
        proxy_b=breadth.get(signal,np.nan)
        for scope in (ARCHIVE,EXPANDED,PROXY):
            use_archive=scope in {ARCHIVE,EXPANDED} and entry.year>=2020
            b=true_b if scope==EXPANDED else proxy_b if scope==PROXY else np.nan
            code=leader
            gate=reps.vol_ratio.between(1.2,2.0).any()
            indexes=len(reps)
            if use_archive:
                if signal not in audit.index:
                    reason='原档非现金'
                else:
                    recorded=audit.loc[signal]
                    code,gate=recorded.leader,bool(recorded.original)
                    indexes=int(recorded.benchmarks)
                    reason='可用'
            elif scope==ARCHIVE:
                reason='原档未覆盖'
            elif pd.isna(b):
                reason='行业广度不足'
            elif b>=.7:
                reason='高广度'
            elif gold_state is None:
                reason='黄金未具备历史'
            elif gold_state:
                reason='黄金合格'
            elif code is None:
                reason='无合格红利ETF'
            else:
                reason='可用'
            same_date.append(dict(scope=scope,signal=signal,entry=entry,stop=stop,reason=reason,
                                  code=code,trigger=gate,breadth=b,indexes=indexes,gold20=g20,gold60=g60,
                                  closed=pd.notna(stop) and stop<=latest))
            if reason=='可用':
                selection=pools[signal] if use_archive else reps[['code','vol_ratio','amount20']]
                assert len(selection)==indexes and selection.vol_ratio.between(1.2,2).any()==gate
                for record in selection.sort_values(['amount20','code'],ascending=[False,True]).itertuples():
                    representatives.append(dict(scope=scope,signal=signal,entry=entry,code=record.code,
                                                amount20=record.amount20,vol_ratio=record.vol_ratio))
    return pd.DataFrame(same_date),prices,pd.DataFrame(representatives)


def outcome(panel,calendar,ready,prices):
    div=load_dividends(ROOT)
    results=[]
    checkpoints=ready[ready.reason.eq('可用')&ready.closed]
    cache={}
    for row in checkpoints.itertuples():
        key=row.signal,row.code
        if key not in cache:
            marks=prices.loc[:row.signal].tail(253)
            params=exposure(marks,row.code)
            model=dict(code=row.code,**params)
            snap={'planned_entry':str(row.entry.date()),'tracks':{'模型':{'龙头':model}}}
            local=panel[panel.ts_code.isin({row.code,*PROXIES})&
                        panel.date.between(row.entry-pd.Timedelta(days=105),row.stop)]
            try:
                answer=evaluate_month(snap,local[QUOTE_COLUMNS],calendar,row.stop,div)
            except (KeyError,ValueError) as exc:
                cache[key]=[],str(exc)
            else:
                cache[key]=answer['accounts'],''
        accounts,error=cache[key]
        if not accounts:
            results.append(dict(scope=row.scope,signal=row.signal,entry=row.entry,stop=row.stop,
                                code=row.code,trigger=row.trigger,indexes=row.indexes,error=error))
        for leg in accounts:
            ret=leg['net_return']
            results.append(dict(scope=row.scope,signal=row.signal,entry=row.entry,stop=row.stop,
                                code=row.code,trigger=row.trigger,indexes=row.indexes,
                                capital=leg['capital'],reference_net=ret,gate_net=ret if row.trigger else 0.,
                                difference=0. if row.trigger else -ret,error=''))
    return pd.DataFrame(results)


def summarize(ledger, latest):
    ready=ledger[ledger.error.eq('')].copy()
    ranges={'全部可比':(pd.Timestamp('2010-01-01'),latest),'2020以前':(pd.Timestamp('2010-01-01'),pd.Timestamp('2019-12-31')),
            '2020起':(pd.Timestamp('2020-01-01'),latest),
            **{f'近{n}年':(latest-pd.DateOffset(years=n),latest) for n in (5,3,1)},
            '2026六月起':(pd.Timestamp('2026-06-01'),latest)}
    rows=[]
    rng=np.random.default_rng(20261202)
    for (scope,cap),sample in ready.groupby(['scope','capital']):
        for name,(start,end) in ranges.items():
            r=sample[sample.entry.between(start,end)]
            reject=r[~r.trigger]
            if r.empty:
                continue
            sums=r.difference.sum()
            influential=reject.loc[reject.difference.abs().idxmax()] if not reject.empty else None
            n=int(r.trigger.sum())
            values=r.reference_net.to_numpy()
            draws=np.array([values[rng.permutation(len(values))[:n]].sum() for _ in range(4000)])
            observed=r.gate_net.sum()
            rows.append(dict(scope=scope,capital=cap,window=name,first=r.entry.min(),last=r.stop.max(),
                             cash_months=len(r),triggered=n,disagreements=len(reject),
                             rejected_winners=int(reject.reference_net.gt(0).sum()),
                             rejected_losers=int(reject.reference_net.lt(0).sum()),
                             gate_sum=observed,leader_sum=values.sum(),difference=sums,
                             influential=None if influential is None else influential.entry,
                             difference_without_largest=None if influential is None else sums-influential.difference,
                             random_upper_tail=(1+np.count_nonzero(draws>=observed-1e-12))/(1+len(draws))))
    return pd.DataFrame(rows)


def compare_old_regimes(ledger, coverage):
    s=ledger[ledger.error.eq('')&ledger.entry.dt.year.lt(2020)]
    states=coverage[coverage.entry.dt.year.lt(2020)].pivot(index='entry',columns='scope',
                                                         values=['reason','breadth','indexes'])
    pairs=s.pivot(index=['capital','entry'],columns='scope',values=['difference','reference_net'])
    pairs.columns=['_'.join(col) for col in pairs.columns]
    states.columns=['_'.join(col) for col in states.columns]
    return pairs.reset_index().merge(states.reset_index(),on='entry',how='left',validate='many_to_one')


def main():
    panel,gold,calendar,_,_,audit=market_inputs()
    latest_quotes=pd.read_parquet(OUT/'20261202_ETF核验行情.parquet')
    latest=latest_quotes.date.max()
    panel=pd.concat([panel,latest_quotes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    red=shadow_catalog(pd.read_parquet(STORE/'catalog.parquet'))
    dates=calendar[calendar<=latest]
    plan,prices,representatives=monthly_options(panel,gold,dates,latest,audit,red)
    plan.to_csv(OUT/'2010起逐月覆盖.csv',index=False,encoding='utf-8-sig')
    representatives.to_csv(OUT/'逐月红利指数代表.csv',index=False,encoding='utf-8-sig')
    results=outcome(panel,calendar,plan,prices)
    results.to_csv(OUT/'逐月同标的账本.csv',index=False,encoding='utf-8-sig')
    summary=summarize(results,latest)
    summary.to_csv(OUT/'扩大样本结果.csv',index=False,encoding='utf-8-sig')
    compare_old_regimes(results,plan).to_csv(OUT/'旧样本市场口径对照.csv',index=False,encoding='utf-8-sig')
    print('EXCLUDED',results.loc[results.error.ne(''),['scope','entry','error']].to_string(index=False),flush=True)
    print(summary.to_string(index=False),flush=True)
    fig,axes=plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
    for ax,(cap,r) in zip(axes,results[results.error.eq('')].groupby('capital'),strict=True):
        for scope,label in ((ARCHIVE,'Original archive'),(EXPANDED,'Extended ETF breadth'),(PROXY,'Fixed sector indexes')):
            s=r[r.scope.eq(scope)].sort_values('entry').set_index('entry').difference
            ax.step(s.index,100*s.cumsum(),where='post',label=label)
        ax.set_title(f'CNY {int(cap):,}')
        ax.set_ylabel('Cumulative monthly difference (pp)')
        ax.grid(alpha=.15)
        ax.axhline(0,color='#666666',linewidth=.8)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'扩大样本择时差.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
