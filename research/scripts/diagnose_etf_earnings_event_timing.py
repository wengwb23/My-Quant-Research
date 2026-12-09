"""Measure ETF price reaction before and after feasible announcement entry."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from complete_etf_financial_cohort import CACHE, cohort
from diagnose_etf_earnings_repricing import OUT, finance, history, snapshots
from diagnose_extended_etf_states import CACHE as QUOTE_CACHE


def build():
    _, _, _, _, quotes, sessions = history()
    quotes = quotes[quotes.date.isin(sessions)]
    recent = []
    for f in sorted(QUOTE_CACHE.glob('????????_prices.parquet')):
        day = pd.Timestamp(f.name[:8])
        if day <= sessions[-1] or not (QUOTE_CACHE/f'{day:%Y%m%d}_quality.json').exists():
            continue
        d = pd.read_parquet(f,columns=['date','ts_code','adj_close'])
        if d.ts_code.is_unique and d.date.eq(day).all() and d.adj_close.gt(0).all():
            recent.append(d)
    if recent:
        quotes = pd.concat([quotes,*recent],ignore_index=True)
        sessions = sessions.union(pd.DatetimeIndex(quotes.date.unique())).sort_values()
    prices = quotes.pivot(index='date',columns='ts_code',values='adj_close').reindex(sessions)
    members = snapshots()
    f = finance(sorted(CACHE.glob('*.parquet'))).dropna(subset=['netprofit_yoy'])
    f['entry'] = sessions[sessions.searchsorted(f.ann_date,side='right')]
    events = dict(tuple(f.groupby('entry')))
    monthly = pd.read_csv(OUT/'成分与公告覆盖.csv',parse_dates=['signal','entry','snapshot'])
    monthly = monthly[monthly.status.eq('has_snapshot')].sort_values(['amount','code'],ascending=[False,True])
    monthly = monthly.drop_duplicates(['entry','index'])
    anchors=set(pd.to_datetime(cohort().entry))
    rows=[]
    for start, group in monthly.groupby('entry'):
        for entry in sessions[(sessions>=start)&(sessions.to_period('M')==start.to_period('M'))]:
            if entry not in events:
                continue
            new=events[entry].sort_values(['end_date','ann_date']).drop_duplicates('ts_code',keep='last')
            new=new.set_index('ts_code')
            i=sessions.get_loc(entry)
            # Include every disclosure batch mapped to the same next session, e.g. a holiday.
            pre=sessions.searchsorted(new.ann_date.min(),side='left')-1
            for item in group.itertuples():
                w=members[item.index][item.snapshot]
                e=new.reindex(w.index).netprofit_yoy.dropna()
                if e.empty or pre<0 or new.ann_date.min()<=item.signal:
                    continue
                coverage=w.loc[e.index].sum()
                impulse=w.loc[e.index]@np.sign(e)
                values=prices[item.code]
                a,b=values.iloc[pre],values.iloc[i]
                row=dict(entry=entry,month=str(entry.to_period('M')), code=item.code,index=item.index,
                         classification=item.category,report_names=len(e),report_weight=coverage,
                         impulse=impulse,positive_weight=w.loc[e.index[e.gt(0)]].sum(),
                         negative_weight=w.loc[e.index[e.lt(0)]].sum(),
                         anchor=start in anchors,pre_to_entry=b/a-1 if a>0 and b>0 else np.nan)
                for delay in (0,1):
                    for h in (1,5,20):
                        part=values.iloc[i+delay:i+delay+h+1]
                        if len(part)==h+1 and part.gt(0).all():
                            row[f'd{delay}_r{h}']=part.iloc[-1]/part.iloc[0]-1
                rows.append(row)
    return pd.DataFrame(rows)


def pair(d):
    pairs=[]
    for label,q in [('all',d),('anchor',d[d.anchor]),('other',d[~d.anchor])]:
        for strength in (0,.02):
            use=q[q.report_weight.ge(strength)&q.impulse.ne(0)]
            use=use.assign(positive=use.impulse.gt(0))
            for h in (1,5,20):
                fields=['pre_to_entry',f'd0_r{h}',f'd1_r{h}']
                clean=use.dropna(subset=fields)
                for day,g in clean.groupby('entry'):
                    group=g.groupby('positive')
                    if group.size().reindex([False,True],fill_value=0).min()<2:
                        continue
                    side=group[fields].mean()
                    pairs.append(dict(sample=label,weight_floor=strength,h=h,entry=day,
                                      pos_n=int(g.positive.sum()),neg_n=int((~g.positive).sum()),
                                      pre_high=side.loc[True,fields[0]],pre_spread=side.loc[True,fields[0]]-side.loc[False,fields[0]],
                                      high=side.loc[True,fields[1]],low=side.loc[False,fields[1]],
                                      spread=side.loc[True,fields[1]]-side.loc[False,fields[1]],
                                      later_high=side.loc[True,fields[2]],later_low=side.loc[False,fields[2]],
                                      later_spread=side.loc[True,fields[2]]-side.loc[False,fields[2]]))
    return pd.DataFrame(pairs)


def main():
    data=build()
    assert not data.duplicated(['entry','index']).any()
    result=pair(data)
    for name,frame in [('公告后逐指数窗口',data),('公告后同日配对',result)]:
        frame.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    result['month']=result.entry.dt.to_period('M')
    cols=['pre_high','pre_spread','high','low','spread','later_high','later_spread']
    summary=(result.groupby(['sample','weight_floor','h','month'])[cols].mean()
             .groupby(level=[0,1,2]).agg(['mean','count']))
    summary.to_csv(OUT/'公告后月份等权汇总.csv',encoding='utf-8-sig')
    print('rows, ETF, index, dates:',len(data),data.code.nunique(),data['index'].nunique(),data.entry.nunique())
    print(summary.xs('mean',axis=1,level=1).round(4).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
