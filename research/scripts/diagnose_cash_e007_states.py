"""Price-state diagnostics only. This module never builds trades or strategy variants."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_cash_theme_confirmation import ROOT, R, load_data, catalogs, near_stats
from etf_daily_review import select

OUT=R/'research_cash_and_e007_state_diagnostics'
WIDE=['510300.SH','510500.SH']


def save(data, name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def cash_states(panel, price, amounts, dates, known, base, expanded, source, added, through):
    cash=pd.read_csv(R/'research_s003_top2_accounts_results/逐月信号核对.csv',parse_dates=['signal'])
    assert cash.signal.nunique()==31
    calendar=known.union(dates).sort_values()
    weeks=calendar.to_series().groupby(calendar.to_period('W')).last()
    high={n:price.gt(price.shift(1).rolling(n,min_periods=n).max())
          .where(price.shift(1).rolling(n,min_periods=n).count().eq(n)&price.notna())
          for n in (20,60)}
    rows=[]
    log=np.log(price.where(price.gt(0))).diff()
    for month_signal in cash.signal:
        universe,meta=(added,expanded) if month_signal>through else (source,base)
        entry=dates[dates.searchsorted(month_signal,side='right')]
        sl=panel[panel.date.between(month_signal-pd.Timedelta(days=400),month_signal)]
        target=select(sl,meta,month_signal,include_betas=True,include_representatives=True)
        month=entry.to_period('M')
        for signal in weeks[(weeks>=entry)&(weeks<=dates[-1])&(weeks.dt.to_period('M')==month)]:
            i=dates.get_loc(signal)
            peers=near_stats(universe,price,amounts,signal,i)
            returns=log.iloc[i-19:i+1]
            m=returns[WIDE[0]]
            size=returns[WIDE[1]]-m
            for x in pd.DataFrame(target['research_representatives']).itertuples():
                if x.code not in universe.index:
                    continue
                key=universe.at[x.code,'index']
                related=peers[peers.category_proxy.eq(x.category)&peers['index'].ne(key)]
                m5=related.ret5.median() if len(related)>=2 else np.nan
                residual=returns[x.code]-x.beta_market*m-x.beta_size*size
                f=residual.iloc[-5:].mean() if residual.notna().all() else np.nan
                s=residual.iloc[:15].mean() if residual.notna().all() else np.nan
                for span,grid in high.items():
                    fresh=grid.at[signal,x.code]
                    earlier=grid[x.code].iloc[i-10:i]
                    prior_high=earlier.eq(True).any() if earlier.notna().all() else np.nan
                    label='other'
                    if not (np.isfinite([m5,f,s]).all() and pd.notna(fresh) and pd.notna(prior_high)):
                        label='unclassified_data'
                    elif fresh and f>0 and f>s and abs(m5)<=.01:
                        label='early'
                    elif not fresh and prior_high and f<0 and f<s and m5<=-.02:
                        label='late'
                    row=dict(month=str(month),signal=signal,code=x.code,category=x.category,span=span,state=label,
                             high_now=fresh,prior_high=prior_high,residual5_per_day=f,residual15_per_day=s,
                             peers=len(related),peer5_median=m5)
                    for h in (5,10):
                        if i+h<len(dates):
                            q=price[x.code].iloc[i:i+h+1]
                            if q.gt(0).all():
                                row[f'return{h}']=q.iloc[-1]/q.iloc[0]-1
                    rows.append(row)
    return pd.DataFrame(rows)


def cash_summary(data):
    rows=[]
    for span,g in data.groupby('span'):
        for label,subset in [('all',g),('exclude_june',g[g.month.ne('2026-06')]),
                             ('before2026',g[g.month.lt('2026-01')]),('june_only',g[g.month.eq('2026-06')])]:
            for state in ('early','late'):
                d=subset[subset.state.eq(state)]
                for h in (5,10):
                    key=f'return{h}'
                    x=d.dropna(subset=[key])
                    q=x[key]
                    by=x.groupby('month')[key].mean()
                    rows.append(dict(span=span,sample=label,state=state,h=h,classified=len(d),n=len(x),
                                     weeks=x.signal.nunique(),months=len(by),positive=q.gt(0).sum(),
                                     positive_months=by.gt(0).sum(),win=q.gt(0).mean(),mean=q.mean(),
                                     month_equal_mean=by.mean(),p10=q.quantile(.1),p25=q.quantile(.25),
                                     median=q.median(),p75=q.quantile(.75),p90=q.quantile(.9)))
    return pd.DataFrame(rows)


def e007_daily(panel, price, dates, base, expanded, through):
    r=R/'research_s002_top2_risk_audit_results'
    legs=pd.read_csv(r/'高广度逐月逐席位.csv',parse_dates=['signal','exit']).query('rank<=2')
    states=pd.read_csv(R/'research_e007_market_confirmation/行业与宽基每日状态.csv',parse_dates=['entry','signal','check'])
    nav_path=R/'research_e007_s002_s003_comparison/统一账户指标.csv'
    saved=pd.read_csv(nav_path)
    nav={}
    for row in saved.query("strategy=='E007' and window=='long' and bps==0").itertuples():
        nav[row.capital]=pd.read_parquet(ROOT/row.source/'daily_nav.parquet').set_index('date').value
    log=np.log(price.where(price.gt(0))).diff()
    market=log[WIDE[0]]
    size=log[WIDE[1]]-market
    rows=[]
    for (signal,entry),g in states.groupby(['signal','entry']):
        select_input=panel[panel.date.between(signal-pd.Timedelta(days=400),signal)]
        p=select(select_input,expanded if signal>through else base,signal,include_betas=True)
        pair=p['targets'][:2]
        assigned=legs[legs.signal.eq(signal)].sort_values('rank')
        codes=[item['code'] for item in pair]
        assert codes==assigned.code.tolist()
        ex=assigned.exit.dropna()
        first_exit=ex.min() if len(ex) else pd.Timestamp.max
        r=pd.DataFrame({x['code']:log[x['code']]-x['beta_market']*market-x['beta_size']*size for x in pair})
        short=r.rolling(5,min_periods=5).mean()
        slow=r.shift(5).rolling(15,min_periods=15).mean()
        closes=price[codes]
        new20=closes.gt(closes.shift(1).rolling(20,min_periods=20).max()).where(
            closes.shift(1).rolling(20,min_periods=20).count().eq(20)&closes.notna())
        has_fresh=new20.rolling(5,min_periods=5).max()
        for x in g.itertuples():
            check=x.check
            if not entry<=check<first_exit:
                continue
            if not np.isfinite([x.frac_down,x.market300,x.market500]).all():
                continue
            f,s=short.loc[check],slow.loc[check]
            high=has_fresh.loc[check]
            if not (f.notna()&s.notna()&high.notna()).all():
                continue
            price_weak=bool(high.eq(0).all())
            residual_weak=bool((f.lt(0)&f.lt(s)).all())
            row=dict(month=str(entry.to_period('M')),signal=signal,entry=entry,check=check,
                     code1=codes[0],code2=codes[1],frac_down=x.frac_down,market300=x.market300,market500=x.market500,
                     pool_weak=x.frac_down>.5,broad_strong=x.market300>=0 and x.market500>=0,
                     price_weak=price_weak,residual_weak=residual_weak,either=price_weak or residual_weak,
                     both=price_weak and residual_weak)
            i=dates.get_loc(check)
            for h in (3,5):
                if i+h>=len(dates) or dates[i+h].to_period('M')!=entry.to_period('M'):
                    continue
                horizon=dates[i:i+h+1]
                values=closes.loc[horizon]
                if not values.gt(0).all().all():
                    continue
                path=(values/values.iloc[0]).mean(axis=1)
                row[f'min_from_signal{h}']=path.min()-1
                row[f'drawdown{h}']=(path/path.cummax()-1).min()
                row[f'close{h}']=path.iloc[-1]-1
                for capital,n in nav.items():
                    marks=n.reindex(horizon)
                    if marks.gt(0).all():
                        row[f'actual{capital}_{h}']=marks.min()/marks.iloc[0]-1
            rows.append(row)
    return pd.DataFrame(rows)


def e007_summary(data):
    rows=[]
    for scope,q in [('divergence',data[data.pool_weak&data.broad_strong]),
                    ('all_pool_weak',data[data.pool_weak])]:
        conditions={
            'baseline': pd.Series(True,index=q.index),
            'price_weak': q.price_weak,
            'residual_weak': q.residual_weak,
            'either': q.either,
            'both': q.both,
            'neither': ~q.either,
        }
        for label,mask in conditions.items():
            for h in (3,5):
                d=q.loc[mask].dropna(subset=[f'min_from_signal{h}']).sort_values('check')
                for unit,x in [('daily',d),('first_per_month',d.drop_duplicates('month'))]:
                    losses=x[f'min_from_signal{h}'].lt(-.03)
                    by=losses.groupby(x.month).mean()
                    rows.append(dict(scope=scope,state=label,h=h,unit=unit,n=len(x),months=by.size,
                                     hits=losses.sum(),prob=losses.mean(),equal_month_prob=by.mean(),
                                     peak_drawdown_hits=x[f'drawdown{h}'].lt(-.03).sum(),
                                     actual10000_hits=x[f'actual10000_{h}'].lt(-.03).sum(),
                                     actual100000_hits=x[f'actual100000_{h}'].lt(-.03).sum()))
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(exist_ok=True)
    _,panel,_,known,latest=load_data()
    assert latest==pd.Timestamp('2026-12-04')
    dates=pd.DatetimeIndex(panel.date.unique()).sort_values()
    base,expanded,source,added,through=catalogs()
    codes=set(added.index)|set(source.index)|set(WIDE)
    px=panel[panel.ts_code.isin(codes)]
    price=px.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    amounts=px.pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    cash=cash_states(panel,price,amounts,dates,known,base,expanded,source,added,through)
    assert cash.month.nunique()==31
    daily=e007_daily(panel,price,dates,base,expanded,through)
    assert daily.month.nunique()==24
    save(cash,'现金月状态逐观察.csv')
    save(cash_summary(cash),'现金月收益分布.csv')
    save(daily,'E007持仓每日风险.csv')
    save(e007_summary(daily),'E007补跌概率.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
