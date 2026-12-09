"""Separate index membership, vote count, and continuous strength."""
import pandas as pd
from audit_multi_index_universe import CODES, EXTRA, ROOT, STORE, END

OUT=ROOT/'research/results/validate_grouped_index_strength_results'


def main():
    OUT.mkdir(exist_ok=True)
    q={k:pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').adj_close
       for k,c in (CODES|EXTRA).items()}
    px=pd.DataFrame(q).reindex(q['沪深300'].sort_index().index).loc[:END]
    r=px.pct_change(fill_method=None)
    y=px['沪深300'].shift(-6)/px['沪深300'].shift(-1)-1
    votes=[]; stats=[]; tapes=[]
    for n in (40,60,120):
        z=(r/r.rolling(n).std().shift()).loc['2020-01-02':]
        for name in EXTRA:
            common=z[[*CODES,name]].dropna()
            core=common[list(CODES)].ge(2).sum(axis=1)
            expanded=common.ge(2).sum(axis=1)
            votes.append(dict(window=n,index=name,days=len(common),start=common.index.min(),
                core_two=int(core.ge(2).sum()),expanded_two=int(expanded.ge(2).sum()),
                expanded_three=int(expanded.ge(3).sum()),
                added_at_fixed_count=int((core.eq(1)&common[name].ge(2)).sum())))
        a=z[list(CODES)].dropna()
        sectors=pd.DataFrame({'大盘':a['沪深300'],'中小盘':a[['中证500','中证1000']].mean(axis=1),
                              '成长':a['创业板指']})
        for model,score in [('四只等权',a.mean(axis=1)),('三组等权',sectors.mean(axis=1))]:
            # Use a common event universe and retain first eligible event per trading week.
            mask=a.max(axis=1).ge(2)
            events=pd.DataFrame({'score':score,'future5':y,'event':mask}).loc[a.index]
            events=events[events.event].groupby(lambda d:d.to_period('W-SUN')).head(1).copy()
            # Boundaries learned from earlier calendar years; insufficient training stays unknown.
            events['bucket']=pd.NA
            for year,h in events.groupby(events.index.year):
                prior=events.loc[events.index.year<year,'score']
                if len(prior)<15:continue
                low,high=prior.quantile([1/3,2/3])
                events.loc[h.index,'bucket']=h.score.map(lambda v:'低' if v<=low else '高' if v>high else '中')
            events.index.name='date'
            tapes.append(events.reset_index().assign(window=n,model=model))
            for era,h in [('全部检验年',events),('2025起',events[events.index.year>=2025])]:
                for bucket,g in h.dropna(subset=['bucket','future5']).groupby('bucket'):
                    stats.append(dict(window=n,model=model,era=era,bucket=bucket,events=len(g),
                                      mean5=g.future5.mean(),median5=g.future5.median()))
    pd.DataFrame(votes).to_csv(OUT/'vote_count.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'continuous_strength.csv',index=False)
    pd.concat(tapes,ignore_index=True).to_csv(OUT/'events.csv',index=False)


if __name__=='__main__':
    main()
