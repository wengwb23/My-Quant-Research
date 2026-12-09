"""Describe forward red returns after nonoverlapping daily market tail episodes."""
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_shadow import shadow_catalog
from research_current_gold_defense import ROOT
from research_s003_dividend_diversification import load_data
from research_s003_market_shocks import OUT, PROXIES


def main():
    store,base,_,_,latest=load_data()
    catalog=shadow_catalog(pd.read_parquet(store/'catalog.parquet'))
    start=pd.to_datetime(catalog.list_date.astype('string'),errors='coerce')
    end=pd.to_datetime(catalog.delist_date.astype('string'),errors='coerce')
    fields=['date','ts_code','adj_close','amount']
    cache=ROOT/'data/etf_daily_updates'
    files=[store/'daily'/f'{code}.parquet' for code in catalog.index]
    files+=sorted((cache/'expanded_cash').glob('*.parquet'))+sorted((cache/'dividend_shadow_quotes').glob('*.parquet'))
    panel=pd.concat([*[pd.read_parquet(f,columns=fields) for f in files if f.is_file()],base[fields]],ignore_index=True)
    panel=panel[panel.ts_code.isin(catalog.index.union(PROXIES))].drop_duplicates(['date','ts_code'],keep='last')
    dates=pd.DatetimeIndex(sorted(base.date.unique()))
    px=panel.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    amt=panel.pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    valid=px.gt(0).rolling(61,min_periods=61).sum().eq(61)
    liquid=amt.rolling(20,min_periods=20).mean()
    daily=pd.read_csv(OUT/'宽基逐日状态.csv',index_col='date',parse_dates=True)
    regimes=daily.market_state
    turns=regimes[regimes.ne(regimes.shift())&regimes.isin(['宽基上行异常','宽基下行异常'])]
    rows=[]
    prior_end=pd.Timestamp.min
    for date,state in turns.items():
        i=dates.get_loc(date)
        if date<=prior_end or i+6>=len(dates):
            continue
        entry,finish=dates[[i+1,i+6]]
        assert finish<=latest
        eligible=start.le(date)&(end.isna()|end.gt(date))
        eligible=eligible & valid.loc[date].reindex(catalog.index,fill_value=False)
        score=liquid.loc[date].reindex(catalog.index)
        reps=catalog.loc[eligible&score.ge(5000),['benchmark_key']].assign(amount=score)
        reps=reps.sort_index().sort_values('amount',ascending=False,kind='stable').drop_duplicates('benchmark_key')
        info=dict(signal=date,state=state,entry=entry,end=finish,indexes=len(reps),
                  volume_percentile=daily.at[date,'volume_percentile'])
        prior_end=finish
        if len(reps)<2:
            rows.append(dict(info,coverage='可用基准不足'))
            continue
        leader=reps.index[0]
        peers=reps.index[1:]
        market=daily.loc[date,[f'{c}_r5' for c in PROXIES]].astype(float).median()
        week=px.loc[date,reps.index]/px.loc[dates[i-5],reps.index]-1
        frac=week[peers].gt(market).mean()
        hold=px.loc[finish,[leader,PROXIES[0]]]/px.loc[entry,[leader,PROXIES[0]]]-1
        tag='龙头落后且红利参与不广' if frac<=.5 and week[leader]<=daily.at[date,'510300.SH_r5'] else '其余红利状态'
        rows.append(dict(info,coverage='完整' if hold.notna().all() else '结果报价缺失',
                         leader=leader,red_participation=frac,shape=tag,leader_gross=hold[leader],
                         relative_future=hold[leader]-hold[PROXIES[0]]))
    sample=pd.DataFrame(rows)
    sample.to_csv(OUT/'不重叠冲击段.csv',index=False,encoding='utf-8-sig')
    usable=sample[sample.coverage.eq('完整')]
    summary=usable.groupby(['state','shape']).agg(episodes=('signal','size'),positive=('leader_gross',lambda v:v.gt(0).sum()),
                                                gross_mean=('leader_gross','mean'),
                                                gross_median=('leader_gross','median'),
                                                relative_mean=('relative_future','mean'))
    summary.to_csv(OUT/'冲击段后续表现.csv',encoding='utf8')
    print(sample.coverage.value_counts().to_string(),flush=True)
    print(summary.to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
