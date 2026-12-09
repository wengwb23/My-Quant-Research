"""Independent-index confirmation for absolute leaders in archived cash months."""
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_low_breadth_industry_groups import GROUPS
from audit_low_breadth_a_paths import account
from research_e007_synced_exit import ROOT, R, load_data
from etf_daily_review import select, ORIGINAL_EXCLUDE, EXTRA_EXCLUDE, CATEGORIES

OUT=R/'research_cash_theme_confirmation'
HORIZONS=(5,10,20)
CAPITALS=(10000,100000)
ARMS=('raw','a','a_peer')


def save(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def catalogs():
    archive=ROOT/'data/etf_broad_validation'
    base=pd.read_parquet(archive/'selected_metadata.parquet').set_index('ts_code')
    ext=archive/'coverage_expansion'
    expanded=pd.concat([base,pd.read_parquet(ext/'metadata.parquet').set_index('ts_code')])
    through=pd.Timestamp(pd.read_json(ext/'manifest.json',typ='series').history_through)
    official=pd.read_csv(ROOT/'data/etf_index_reference_20261120/ETF_index_exact_name_mapping.csv')
    exact=official[official.status.eq('unique_exact_match')].set_index('key').index_codes
    def annotate(meta):
        text=meta.name.fillna('')+' '+meta.benchmark.fillna('')
        a=meta[meta.fund_type.eq('股票型')&meta.category_proxy.isin(CATEGORIES)&
               ~text.str.contains(ORIGINAL_EXCLUDE+'|'+EXTRA_EXCLUDE,case=False,regex=True)].copy()
        a['listed']=pd.to_datetime(a.list_date,errors='coerce')
        a['delisted']=pd.to_datetime(a.delist_date,errors='coerce')
        def clean(name):
            # Strip the explicit portfolio multiplier while preserving real index names ending in 100.
            name=re.sub(r'\s*[×*]\s*100\s*%\s*$','',str(name))
            return re.sub(r'[\s×*%]|收益率|收益','',name)
        a['key']=a.benchmark.map(clean)
        a=a[a.key.str.len().gt(0)]
        a['index']=a.key.map(exact).fillna(a.key)
        a=a[~a.index.duplicated()]
        return a
    return base,expanded,annotate(base),annotate(expanded),through


def near_stats(group, price, amount, date, loc):
    candidates=group.loc[group.listed.le(date)&(group.delisted.isna()|group.delisted.gt(date))]
    codes=price.columns.intersection(candidates.index)
    recent=price.iloc[loc-5:loc+1][codes]
    prior=price.iloc[loc-10:loc-4][codes]
    liquidity=amount.iloc[loc-19:loc+1][codes].mean().where(amount.iloc[loc-19:loc+1][codes].count().eq(20))
    eligible=(recent.gt(0).all()&prior.gt(0).all()&liquidity.ge(5000))
    codes=eligible.index[eligible]
    data=candidates.loc[codes,['category_proxy','index','key']].copy()
    data['amount20']=liquidity
    data['ret5']=recent.iloc[-1]/recent.iloc[0]-1
    data['past5']=prior.iloc[-1]/prior.iloc[0]-1
    data=data.sort_values('amount20',ascending=False,kind='stable').drop_duplicates('index')
    return data


def signals(panel,gold,dates,latest):
    from etf_review_candidate import candidate_target
    base,expanded,source,added,through=catalogs()
    s=R/'research_s003_top2_accounts_results/逐月信号核对.csv'
    cash=pd.read_csv(s,parse_dates=['signal']).signal.sort_values()
    use=panel[panel.ts_code.isin(set(added.index)|set(source.index)|{'510300.SH','510500.SH'})]
    px=use.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    raw=use.pivot(index='date',columns='ts_code',values='close').reindex(dates)
    amt=use.pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    d=np.log(px.where(px.gt(0))).diff()
    theme={c:k for k,ls in GROUPS.items() for c in ls.split()}
    single,all_pools,groups=[],[],[]
    for month in cash:
        loc=dates.searchsorted(month,side='right')
        entry=dates[loc]
        future=dates[(dates>entry)&(dates.to_period('M')>entry.to_period('M'))]
        stop=future[0] if len(future) else pd.Timestamp.max
        past=panel[panel.date.between(month-pd.Timedelta(days=400),month)]
        meta,available=(expanded,added) if month>through else (base,source)
        x=select(past,meta,month,include_betas=True,include_representatives=True)
        assert candidate_target(x,past,gold)['branch']=='cash'
        reps=pd.DataFrame(x['research_representatives']).set_index('code')
        for i in range(loc,len(dates)-1):
            date,due=dates[i:i+2]
            if due>=stop or due>latest:
                break
            if date.to_period('W')==due.to_period('W'):
                continue
            peers=near_stats(available,px,amt,date,i)
            peers['theme']=peers.category_proxy.map(theme)
            peer_rows=[]
            for code,z in reps.iterrows():
                past20=px[code].iloc[i-20:i+1]
                r5=d.iloc[i-4:i+1]
                r20=d.iloc[i-19:i+1]
                if not past20.gt(0).all() or not r20[[code,'510300.SH','510500.SH']].notna().all().all():
                    continue
                A=lambda k:(k[code]-z.beta_market*k['510300.SH']-
                            z.beta_size*(k['510500.SH']-k['510300.SH'])).sum()
                raw20=past20.iloc[-1]/past20.iloc[0]-1
                code_info=available.loc[code] if code in available.index else None
                own_index=code_info['index'] if code_info is not None else None
                if own_index is None:
                    continue
                p=peers[peers.index.to_series().ne(code)&peers['index'].ne(own_index)]
                same=p[p.category_proxy.eq(z.category)]
                family=p[p.theme.eq(theme[z.category])&p.category_proxy.ne(z.category)]
                row=dict(month=entry.to_period('M'),month_signal=month,signal=date,due=due,
                         exit_month=stop,code=code,category=z.category,absolute=raw20,a20=A(r20),a5=A(r5),
                         n_same=len(same),n_family=len(family),total_peer_indexes=len(peers),
                         n_exact=int(peers['index'].ne(peers.key).sum()),
                         same_up=same.ret5.gt(0).mean() if len(same)>=2 else np.nan,
                         same_change=(same.ret5.gt(0).mean()-same.past5.gt(0).mean()) if len(same)>=2 else np.nan,
                         family_up=family.ret5.gt(0).mean() if len(family)>=2 else np.nan)
                row['prequalified']=raw20>0 and row['a5']>0
                peer_rows.append(row)
            single.extend(peer_rows)
            if not peer_rows:
                continue
            month_group=pd.DataFrame(peer_rows)
            for scope in ['same','family']:
                eligible=month_group[month_group.prequalified & month_group[f'{scope}_up'].notna()].copy()
                groups.append(dict(scope=scope,month=entry.to_period('M'),signal=date,count=len(eligible),
                                   leaders=int(month_group.prequalified.sum()),n_reps=len(reps),
                                   n_peer_indexes=len(peers)))
                if len(eligible)<2:
                    continue
                eligible['blend']=.5*(eligible.a20.rank(pct=True)+eligible[f'{scope}_up'].rank(pct=True))
                for arm,key in zip(ARMS,['absolute','a20','blend'],strict=True):
                    chosen=eligible.sort_values([key,'a20','code'],ascending=[False,False,True]).head(2)
                    all_pools.extend(dict(scope=scope,arm=arm,**q) for q in chosen.to_dict('records'))
        print(month.date(),flush=True)
    save(single,'条件与同行覆盖.csv')
    save(groups,'逐周可用池.csv')
    cols=['date','ts_code','ex_date','div_cash']
    source_div=pd.read_parquet(ROOT/'data/etf_full_history_2010/dividends.parquet')
    source_div['date']=pd.to_datetime(source_div.ex_date.astype(str).str[:8],format='%Y%m%d',errors='coerce')
    div=source_div[cols].dropna(subset=['date','div_cash']).drop_duplicates(['date','ts_code','div_cash'])
    return_all=pd.DataFrame(all_pools)
    return return_all,raw,px,div


def audit(picks,raw,adjusted,div,dates,latest):
    rows,events,failed=[],[],[]
    for (scope,week),p in picks.groupby(['scope','signal']):
        start=p.due.iloc[0]
        loc=dates.searchsorted(start)
        for h in HORIZONS:
            if loc+h>=len(dates):
                continue
            end=dates[loc+h]
            used=sorted(set(p.code))
            buy,out=raw.loc[start,used],raw.loc[end,used]
            ex=div.loc[div.date.gt(start)&div.date.le(end)].groupby('ts_code').div_cash.sum().reindex(used,fill_value=0)
            tradable=(out+ex)/buy-1
            theoretical=adjusted.loc[end,used]/adjusted.loc[start,used]-1
            if not (buy.gt(0)&out.gt(0)&np.isfinite(theoretical)&(tradable-theoretical).abs().le(.005)).all():
                failed.append(dict(scope=scope,signal=week,h=h,reason='执行报价或公司行动未完全核对'))
                continue
            for arm,g in p.groupby('arm'):
                assert len(g)==2
                joined=g.set_index('code').join(pd.DataFrame(dict(buy=buy,**{f'sell{h}':out,f'div{h}':ex})))
                gross=tradable.reindex(joined.index).mean()
                meta=dict(scope=scope,arm=arm,signal=week,entry=start,end=end,h=h,
                          month=str(g.month.iloc[0]),codes='|'.join(g.code),gross=gross)
                rows.append(meta)
                for cap in CAPITALS:
                    for bps in (0,15):
                        t=joined.copy()
                        t['buy']*=1+bps/10000
                        t[f'sell{h}']*=1-bps/10000
                        events.append(dict(meta,capital=cap,bps=bps,net=account(t,cap,h)))
    save(rows,'同池毛收益.csv')
    save(events,'双本金逐信号独立账本.csv')
    save(failed,'共同事件缺失.csv')


def expansion_sensitivity(picks):
    """Replace breadth level with the first difference at a fixed comparison universe."""
    conditions=pd.read_csv(OUT/'条件与同行覆盖.csv',parse_dates=['signal','due'])
    filtered=conditions[conditions.prequalified & conditions.same_change.notna()]
    rows=[]
    for _,pool in filtered.groupby('signal'):
        if len(pool)<2:
            continue
        pool=pool.assign(blend=.5*(pool.a20.rank(pct=True)+pool.same_change.rank(pct=True)))
        for arm,key in zip(ARMS,['absolute','a20','blend'],strict=True):
            chosen=pool.sort_values([key,'a20','code'],ascending=[False,False,True]).head(2)
            rows.extend(dict(scope='same_change',arm=arm,**row) for row in chosen.to_dict('records'))
    return pd.concat([picks,pd.DataFrame(rows)],ignore_index=True)


def run():
    OUT.mkdir(exist_ok=True)
    _,panel,gold,_,latest=load_data()
    dates=pd.DatetimeIndex(panel.date.unique()).sort_values()
    if sys.argv[1:]==['--audit-only']:
        picks=pd.read_csv(OUT/'逐周选择.csv',parse_dates=['signal','due'])
        picks=expansion_sensitivity(picks)
        selected=panel[panel.ts_code.isin(picks.code)]
        raw=selected.pivot(index='date',columns='ts_code',values='close').reindex(dates)
        adjusted=selected.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
        div=pd.read_parquet(ROOT/'data/etf_full_history_2010/dividends.parquet',columns=['ts_code','ex_date','div_cash'])
        div['date']=pd.to_datetime(div.ex_date.astype(str).str[:8],format='%Y%m%d',errors='coerce')
        div=div.dropna(subset=['date','div_cash']).drop_duplicates(['date','ts_code','div_cash'])
    else:
        picks,raw,adjusted,div=signals(panel,gold,dates,latest)
        save(picks,'逐周选择.csv')
        picks=expansion_sensitivity(picks)
    audit(picks,raw,adjusted,div,dates,latest)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
