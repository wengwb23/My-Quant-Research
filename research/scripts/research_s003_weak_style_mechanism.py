"""Point-in-time dividend style matching using independent same-industry stocks."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from audit_s003_dividend_industry import ETF,INDEX,SOURCE,dated_weights,industry_at,stocks_and_industry
from etf_dividend_shadow import PROXIES,exposure
from etf_personal_backtest import ensure
from etf_review_candidate import candidate_target
from research_s003_dividend_diversification import build_pair,load_data,performance_files


R=ROOT/'research/results'
OUT=R/'research_s003_weak_style_mechanism_results'
REG=R/'research_s003_product_attribution_results/时点替代品.csv'
BASE=R/'research_s003_concentration_budget_results/账户指标.csv'
SECTORS={'bank':'银行','coal':'煤炭','transport':'交通运输','oil':'石油石化'}
ARMS=('cash','s003','fixed_sh','fixed_lv','raw_momentum','industry_fit','industry_or_cash','fit_trigger_only')


def save(t,name):
    pd.DataFrame(t).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def diagnostics(panel,calendar,latest,archive,*,output=True):
    weights=pd.concat([pd.read_parquet(f) for f in sorted(SOURCE.glob('*.parquet'))
                       if f.name.startswith(tuple(INDEX.values()))],ignore_index=True)
    weights['date']=pd.to_datetime(weights.trade_date.astype(str),format='%Y%m%d')
    membership=pd.read_parquet(ROOT/'data/industry/membership_history.parquet')
    pool=set(membership.loc[membership.l1_name.isin(SECTORS.values()),'ts_code'])
    stocks,industry=stocks_and_industry(pool|set(weights.con_code))
    dates=pd.DatetimeIndex(sorted(panel.date.unique()))
    # Never carry stock marks beyond the latest verified stock session.
    stock_end=stocks.index.max()
    marks=stocks.reindex(dates[dates<=stock_end]).ffill(limit=5)
    adj=panel[panel.ts_code.isin(set(ETF.values())|set(PROXIES))].pivot(
        index='date',columns='ts_code',values='adj_close').reindex(dates)
    rows, sectors, profiles = [],[],[]
    for signal,history in archive.iterrows():
        j=dates.get_indexer([signal])[0]
        upcoming=calendar[calendar>signal]
        if j<20 or not len(upcoming):
            raise ValueError(f'Missing ETF date for archived signal {signal}')
        entry=upcoming[0]
        future=dates[(dates>entry)&(dates.to_period('M')!=entry.to_period('M'))]
        stop=future[0] if len(future) else pd.NaT
        result=dict(signal=signal,entry=entry,stop=stop,trigger=history.original,leader=history.leader,
                    red_indexes=history.benchmarks,closed=pd.notna(stop),status='ok')
        if pd.notna(stop):
            outcome=adj.loc[stop,list(ETF.values())]/adj.loc[entry,list(ETF.values())]-1
            result.update(sh_forward=outcome[ETF['SH']],lv_forward=outcome[ETF['LV']],
                          lv_minus_sh=outcome[ETF['LV']]-outcome[ETF['SH']])
        m20=adj.at[signal,PROXIES[0]]/adj.at[dates[j-20],PROXIES[0]]-1
        result.update(market20=m20,weak_market=bool(m20<0))
        ref=adj.loc[signal,list(ETF.values())]/adj.loc[dates[j-20],list(ETF.values())]-1
        result.update(raw_sh=ref[ETF['SH']],raw_lv=ref[ETF['LV']],raw_gap=ref[ETF['LV']]-ref[ETF['SH']])
        held=dated_weights(weights,signal)
        if held is None or signal>stock_end:
            result['status']='weights_missing' if held is None else 'independent_stock_quotes_missing'
            rows.append(result)
            continue
        styles=pd.concat({k:v[1] for k,v in held.items()},axis=1).fillna(0.)
        groups=industry_at(industry,signal,styles.index)
        if styles.reindex(groups.index).sum().min()<.95:
            result['status']='holding_industry_coverage_below_95pct'
            rows.append(result)
            continue
        mix=styles.join(groups.rename('industry')).groupby('industry')[list(ETF)].sum()
        sector_w=mix.reindex(SECTORS.values(),fill_value=0.)
        peers=industry_at(industry,signal,pool).drop(index=styles.index,errors='ignore')
        p20=(marks.loc[signal]/marks.loc[dates[j-20]]-1).reindex(peers.index)
        p5=(marks.loc[signal]/marks.loc[dates[j-5]]-1).reindex(peers.index)
        ahead=(marks.loc[stop]/marks.loc[entry]-1).reindex(peers.index) if pd.notna(stop) and stop<=stock_end else None
        state=[]
        for key,sector in SECTORS.items():
            codes=peers[peers.eq(sector)].index
            w20=p20.reindex(codes).dropna()
            w5=p5.reindex(codes).dropna()
            f=ahead.reindex(codes).dropna() if ahead is not None else pd.Series(dtype=float)
            row=dict(signal=signal,entry=entry,sector=key,members_without_index_stocks=len(codes),
                     valid20=len(w20),valid5=len(w5),return20=w20.median(),return5=w5.median(),
                     fraction_up=w20.gt(0).mean(),future_members=len(f),future=f.median(),
                     sh_w=sector_w.at[sector,'SH'],lv_w=sector_w.at[sector,'LV'])
            state.append(row)
        sectors.extend(state)
        state=pd.DataFrame(state).set_index('sector')
        if state.valid20.min()<5 or state.valid5.min()<5 or state.return20.isna().any():
            result['status']='independent_sector_peers_below_5'
            rows.append(result)
            continue
        ex=state.return20-m20
        result.update(score_sh=float(state.sh_w@ex),score_lv=float(state.lv_w@ex),
                      bank_vs_resource20=float(state.at['bank','return20']-state.loc[['coal','transport','oil'],'return20'].mean()),
                      bank_breadth_edge=float(state.at['bank','fraction_up']-state.loc[['coal','transport','oil'],'fraction_up'].mean()),
                      sh_sector_coverage=float(state.sh_w.sum()),lv_sector_coverage=float(state.lv_w.sum()))
        result['score_gap']=result['score_lv']-result['score_sh']
        if state.future_members.min()>=5 and pd.notna(stop):
            m=(adj.at[stop,PROXIES[0]]/adj.at[entry,PROXIES[0]]-1)
            result['realised_sector_gap']=float((state.lv_w-state.sh_w)@(state.future-m))
        profiles.append(dict(signal=signal,entry=entry,stop=stop,core_styles_overlap=float(styles.min(axis=1).sum()),
                             past_snapshot_sh=held['SH'][0],past_snapshot_lv=held['LV'][0],candidate_stocks=len(styles),
                             other_peers=len(peers)))
        rows.append(result)
    data=pd.DataFrame(rows)
    if output:
        save(data,'现金月事前信号与事后差异.csv')
        save(sectors,'同行参与面与四行业权重.csv')
        save(profiles,'行业与成分覆盖.csv')
    return data, adj, stock_end


def grouped_mechanisms(data):
    rows=[]
    rng=np.random.default_rng(31206)
    x=data[data.status.eq('ok')&data.closed].copy()
    samples={
        'all':x,'triggered':x[x.trigger],'weak':x[x.weak_market],
        'positive_market':x[~x.weak_market],'pre2026':x[x.entry.dt.year.lt(2026)],
        '2026':x[x.entry.dt.year.eq(2026)],
    }
    for group, subset in samples.items():
        for col in ('score_gap','raw_gap','bank_vs_resource20','bank_breadth_edge','realised_sector_gap'):
            v=subset.dropna(subset=[col,'lv_minus_sh']).copy()
            if len(v)<2:
                continue
            v['win']=np.sign(v[col])*np.sign(v.lv_minus_sh)>0
            v['gain']=np.where(v[col].gt(0),v.lv_forward,v.sh_forward)
            v['edge']=v.gain-(v.lv_forward+v.sh_forward)/2
            by=v.groupby(v.entry.dt.year).edge.agg(['sum','size'])
            sampled=rng.integers(len(by),size=(10000,len(by)))
            means=by['sum'].to_numpy()[sampled].sum(axis=1)/by['size'].to_numpy()[sampled].sum(axis=1)
            rows.append(dict(group=group,feature=col,months=len(v),years=len(by),wins=int(v.win.sum()),
                             pearson=v[[col,'lv_minus_sh']].corr().iloc[0,1],
                             spearman=v[[col,'lv_minus_sh']].corr(method='spearman').iloc[0,1],
                             chosen_gross=v.gain.mean(),paired_edge=v.edge.mean(),
                             lower=np.quantile(means,.025),upper=np.quantile(means,.975)))
    save(rows,'风格匹配及市场分层.csv')


def allocate(raw,p,g,*,rule,original,by_date,beta,book):
    d=pd.Timestamp(raw['signal_date'])
    if d not in book:
        book[d]=original(raw,p,g)
    target=book[d]
    if rule=='s003' or target['branch'] not in ('cash','dividend_research'):
        return target
    record=by_date.get(d)
    if rule=='cash' or (record is None and rule!='fit_trigger_only'):
        return candidate_target(raw,p,g)
    if rule=='fit_trigger_only' and (not target['branch']=='dividend_research' or record is None):
        return target
    if rule=='fixed_sh':
        style='SH'
    elif rule=='fixed_lv':
        style='LV'
    elif rule=='raw_momentum':
        style='LV' if record['raw_gap']>0 else 'SH'
    else:
        if rule=='industry_or_cash' and max(record['score_sh'],record['score_lv'])<=0:
            return candidate_target(raw,p,g)
        style='LV' if record['score_gap']>0 else 'SH'
    row=beta[d,style]
    return {**target,'branch':'dividend_research','targets':[row],'research_weekly_exit':row['weekly_exit_ready']}


def saved_stats(path, start, latest, capital):
    file=path/'summary.json'
    if not file.is_file() or not all((path/f).is_file() for f in
                                      ('daily_nav.parquet','holdings.parquet','trades.parquet')):
        return None
    stats=json.loads(file.read_text(encoding='utf-8'))
    if (stats.get('end'),stats.get('requested_start'),stats.get('initial'))!=(
            str(latest.date()),str(start.date()),capital):
        return None
    return stats


def run(resume=False):
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest=load_data()
    panel,original,_,_,coverage=build_pair(store,base,latest)
    calendar=calendar.union(pd.DatetimeIndex(base.date.unique())).sort_values()
    archive=pd.read_csv(REG,parse_dates=['signal']).set_index('signal')
    checkpoint=OUT/'现金月事前信号与事后差异.csv'
    if resume and latest==pd.Timestamp('2026-12-04') and checkpoint.is_file():
        x=pd.read_csv(checkpoint,parse_dates=['signal','entry','stop'])
        assert set(x.signal)==set(archive.index)
        adj=panel[panel.ts_code.isin(set(ETF.values())|set(PROXIES))].pivot(
            index='date',columns='ts_code',values='adj_close')
        stock_end=pd.Timestamp('2026-12-01')
    else:
        x,adj,stock_end=diagnostics(panel,calendar,latest,archive)
        grouped_mechanisms(x)
    by_date=x[x.status.eq('ok')].set_index('signal').to_dict('index')
    beta={(d,k):dict(code=c,target_weight=1.,**exposure(adj.loc[:d].tail(253),c))
          for d in by_date for k,c in ETF.items()}
    prior=pd.read_csv(BASE)
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{k}年':latest-pd.DateOffset(years=k) for k in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    rows,balance,curves,book,signals=[],[],{}, {},{}
    print('Mechanism coverage',len(by_date),'out of',len(archive),'stocks through',stock_end,flush=True)
    for window,start in windows.items():
        for rule in ARMS:
            for costs in ((0,15) if window in ('2020起','2026六月起') else (0,)):
                for cap in (10000,100000):
                    e=prior[(prior.window.eq(window))&prior.strategy.eq('original')&
                            prior.capital.eq(cap)&prior.bps.eq(costs)&prior.end.eq(str(latest.date()))&
                            prior.requested_start.eq(str(start.date()))]
                    if rule=='s003' and len(e)==1:
                        path=ROOT/e.iloc[0].source
                        st=json.loads((path/'summary.json').read_text(encoding='utf-8'))
                    else:
                        path=OUT/'ledgers'/f'{window}_{rule}_{cap}_{costs}'
                        model=partial(allocate,rule=rule,original=original,by_date=by_date,beta=beta,book=book)
                        st=saved_stats(path,start,latest,cap) if resume else None
                        if st is None:
                            st=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                  signals=signals,research_output=path,target_transform=model,slippage_bps=costs)
                    row,nav=performance_files(window,start,cap,rule,1,st,path)
                    rows.append(dict(row,bps=costs,source=str(path.relative_to(ROOT))))
                    if costs==0 and window in ('2020起','2026六月起'):
                        curves[window,rule,cap]=nav.value
                    if costs==0 and window=='2026六月起':
                        balance.extend(dict(strategy=rule,capital=cap,month=str(m),balance=v)
                                       for m,v in nav.value.groupby(nav.index.to_period('M')).last().items())
            save(rows,'双本金账户与滑点.csv')
            print(window,rule,flush=True)
    pairs=[]
    for (window,rule,cap),nav in curves.items():
        if rule not in ('industry_fit','industry_or_cash','fit_trigger_only'):
            continue
        for ctrl in (('s003',) if rule=='fit_trigger_only' else ('fixed_sh','fixed_lv','raw_momentum')):
            other=curves[window,ctrl,cap]
            selected_nav=nav.groupby(nav.index.to_period('M')).last()
            control_nav=other.groupby(other.index.to_period('M')).last()
            z=np.log((selected_nav/selected_nav.shift(fill_value=cap))/
                     (control_nav/control_nav.shift(fill_value=cap))).iloc[:-1]
            top=z.idxmax()
            pairs.append(dict(window=window,model=rule,control=ctrl,capital=cap,best=str(top),
                              relative=np.expm1(z.sum()),without_best=np.expm1(z.drop(top).sum())))
    save(pairs,'账户剔除最大月份.csv')
    save(balance,'六月以来资金.csv')
    summary={k:int(v) for k,v in coverage.items()}
    summary.update(latest=str(latest.date()),stock_end=str(stock_end.date()),
                   quotes=int(panel.ts_code.nunique()),cash_signals=len(archive),
                   covered_cash=len(by_date),covered_closed=int((x.closed&x.status.eq('ok')).sum()))
    (OUT/'coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    # Historical sensitivity: change the two largest calendar contributions back to fixed low vol.
    stress_dates=[pd.Timestamp('2021-09-30'),pd.Timestamp('2026-07-31')]
    stress={d:{**row} for d,row in by_date.items()}
    for d in stress_dates:
        assert stress[d]['score_gap']<=0
        stress[d]['score_gap']=1.
    model=partial(allocate,rule='industry_fit',original=original,by_date=stress,beta=beta,book=book)
    stress_rows=[]
    start=windows['2020起']
    for bps in (0,15):
        for cap in (10000,100000):
            path=OUT/'ledgers'/f'两大贡献月换回低波_{cap}_{bps}'
            st=saved_stats(path,start,latest,cap) if resume else None
            if st is None:
                st=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                          signals=signals,research_output=path,target_transform=model,slippage_bps=bps)
            h=pd.read_parquet(path/'holdings.parquet')
            assert h[h.signal.isin(stress_dates)].sort_values('signal').code.tolist()==[ETF['LV']]*2
            row,_=performance_files('2020起',start,cap,'两大贡献月换回低波',1,st,path)
            stress_rows.append(dict(row,bps=bps,source=str(path.relative_to(ROOT))))
    save(stress_rows,'两大贡献月换回低波账户.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(resume='--resume' in sys.argv)
