"""Monthly, point-in-time industry ETF description of the 2026 cash regime."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_e007_synced_exit import ROOT, R, load_data

from etf_daily_review import select
from matplotlib import pyplot as plt

OUT=R/'research_2026_june_etf_market'
TECH={'telecom','semiconductor','electronics','software'}
CARRY={'bank','utilities','coal','oil_gas'}


def write(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def run():
    OUT.mkdir(exist_ok=True)
    _,panel,gold,_,latest=load_data()
    archive=ROOT/'data/etf_broad_validation'
    m=pd.read_parquet(archive/'selected_metadata.parquet').set_index('ts_code')
    extra=archive/'coverage_expansion'
    expanded=pd.concat([m,pd.read_parquet(extra/'metadata.parquet').set_index('ts_code')])
    through=pd.Timestamp(pd.read_json(extra/'manifest.json',typ='series').history_through)
    dates=pd.DatetimeIndex(panel.date.unique()).sort_values()
    marks=panel.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    amounts=panel.pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    wide=['510300.SH','510500.SH','518880.SH']
    prior=pd.read_csv(R/'research_s002_e007_cash_stagnation/2026逐月平线归因.csv').set_index('month')
    rows,monthly,previous=[],[],set()
    for period, sessions in pd.Series(dates,index=dates).groupby(dates.to_period('M')):
        if not pd.Period('2026-05')<=period<=latest.to_period('M'):
            continue
        start,close=sessions.iloc[0],sessions.iloc[-1]
        signal=dates[dates.get_loc(start)-1]
        available=panel[panel.date.between(signal-pd.Timedelta(days=400),signal)]
        target=select(available,expanded if signal>through else m,signal,include_representatives=True)
        g=pd.DataFrame(target['research_representatives'])
        expected=prior.loc[str(period)]
        assert len(g)==expected.reps and np.isclose(target['breadth'],expected.breadth)
        g['month']=str(period)
        g['signal']=signal
        g['end']=close
        g['calendar_return']=g.code.map(marks.loc[close]/marks.loc[signal]-1)
        g['entry_return']=g.code.map(marks.loc[close]/marks.loc[start]-1)
        g['past_leader']=g.category.isin(previous)
        g=g.sort_values(['calendar_return','code'],ascending=[False,True])
        coverage=int(g.calendar_return.notna().sum())
        winners=set(g.head(5).category)
        subset=g.sort_values(['adjusted20','code'],ascending=[False,True])
        raw=g.sort_values(['return20','code'],ascending=[False,True]).head(5)
        trend=subset[subset.persistent & subset.return20.gt(0)].head(5)
        a5=subset.head(5)
        w=marks.loc[close,wide]/marks.loc[signal,wide]-1
        indices=marks.index[marks.index<=signal][-60:]
        q=amounts.loc[indices,g.code]
        g['volume_5_60']=g.code.map(q.tail(5).mean()/q.mean())
        g['held_top5_a']=g.code.isin(a5.code)
        g['held_top5_raw']=g.code.isin(raw.code)
        g['held_a_positive_persistent']=g.code.isin(trend.code)
        rows.extend(g.to_dict('records'))
        monthly.append(dict(month=str(period),signal=signal,first=start,end=close,complete=period<latest.to_period('M'),
                            signal_breadth=target['breadth'],valid=coverage,pool=len(g),
                            winners=int(g.calendar_return.gt(0).sum()),median=g.calendar_return.median(),
                            range80=g.calendar_return.quantile(.9)-g.calendar_return.quantile(.1),
                            tech=g[g.category.isin(TECH)].calendar_return.mean(),
                            bank_coal_oil_utilities=g[g.category.isin(CARRY)].calendar_return.mean(),
                            top=", ".join(f'{z.name}({z.calendar_return:+.1%})' for z in g.head(3).itertuples()),
                            csi300=w.iloc[0],csi500=w.iloc[1],gold=w.iloc[2],
                            overlap=len(winners&previous) if previous else None,
                            prev5_rel=g[g.past_leader].entry_return.mean()-g.entry_return.mean(),
                            a5_rel=a5.entry_return.mean()-g.entry_return.mean(),
                            raw5_rel=raw.entry_return.mean()-g.entry_return.mean(),
                            a_trend_slots=len(trend),a_trend_rel=trend.entry_return.mean()-g.entry_return.mean()))
        previous=winners
    write(rows,'月初冻结行业与月末结果.csv')
    x=pd.DataFrame(monthly)
    write(x,'月度结构.csv')
    win=x[x.month.ge('2026-06')]
    fig,axes=plt.subplots(3,1,figsize=(11,9),layout='constrained')
    w=marks.loc['2026-06-01':latest,wide].rename(columns=dict(zip(wide,['CSI 300 ETF','CSI 500 ETF','Gold ETF'])))
    (w/w.iloc[0]*100).plot(ax=axes[0],lw=1.6)
    axes[0].set(ylabel='June 1 close = 100')
    xx=np.arange(len(win))
    axes[1].bar(xx-.17, win.signal_breadth*100,.34,label='At prior month-end')
    axes[1].bar(xx+.17,win.winners/win.valid*100,.34,label='Up in shown month')
    axes[1].axhline(70,color='#a44b4b',lw=1,ls='--',label='E007/S002 threshold')
    axes[1].set(ylabel='Positive industry ETFs (%)',xticks=xx,xticklabels=win.month)
    axes[1].legend(frameon=False,ncol=3,fontsize=8)
    axes[2].bar(xx-.18,win.tech*100,.36,label='Technology group')
    axes[2].bar(xx+.18,win.bank_coal_oil_utilities*100,.36,label='Banks, coal, oil & utilities')
    axes[2].axhline(0,color='gray',lw=.8)
    axes[2].set(ylabel='Calendar-month returns (%)',xticks=xx,xticklabels=win.month)
    axes[2].legend(frameon=False)
    for ax in axes:ax.grid(alpha=.18,axis='y')
    fig.suptitle('2026 A-share ETF market through December 4')
    fig.savefig(OUT/'六月以来宽基行业与广度.png',dpi=145)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
