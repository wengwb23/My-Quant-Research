"""Compare distinct earnings signals on the same ETF-month and issuer support."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_etf_earnings_repricing import OUT, ROOT, finance, snapshots


def revisions():
    path = ROOT/'data/constituent_guidance_history_2010_20261113/announced_by_20261113.parquet'
    cols = ['ts_code', 'ann_date', 'end_date', 'net_profit_min', 'net_profit_max']
    g = pd.read_parquet(path, columns=cols).drop_duplicates()
    for key in ('ann_date', 'end_date'):
        g[key] = pd.to_datetime(g[key].astype('string'), format='%Y%m%d', errors='coerce')
    g = g.dropna(subset=['ann_date','end_date'])
    key = ['ts_code','end_date','ann_date']
    midpoint = (g.net_profit_min+g.net_profit_max)/2
    g['midpoint'] = midpoint.where(g.net_profit_min.le(g.net_profit_max) & ~g.duplicated(key, keep=False))
    g = g.sort_values('ann_date').drop_duplicates(key)
    g['revision'] = g.groupby(['ts_code','end_date']).midpoint.diff()
    return g


def features(rows):
    reported = finance()
    old = reported[['ts_code','end_date','ann_date','netprofit_yoy']].rename(
        columns={'ann_date':'old_ann','netprofit_yoy':'old_yoy'})
    old['end_date'] += pd.DateOffset(years=1)
    reported = reported.merge(old,on=['ts_code','end_date'],how='left',validate='one_to_one')
    reported['accel'] = (reported.netprofit_yoy-reported.old_yoy).where(reported.old_ann.lt(reported.ann_date))
    guidance, weights = revisions(), snapshots()
    out = []
    for day, group in rows.groupby('signal'):
        recent_cut = day-pd.Timedelta(days=45)
        known = reported[reported.ann_date.lt(day)].sort_values(['end_date','ann_date'])
        recent = known.drop_duplicates('ts_code',keep='last').loc[lambda x:x.ann_date.ge(recent_cut)].set_index('ts_code')
        rg = guidance[guidance.ann_date.lt(day)&guidance.ann_date.ge(recent_cut)]
        rg = rg.dropna(subset=['revision']).sort_values('ann_date').drop_duplicates('ts_code',keep='last')
        rg = rg.set_index('ts_code').revision
        for item in group.itertuples():
            w = weights[item.index][item.snapshot]
            f = recent[['netprofit_yoy','accel']].reindex(w.index).dropna()
            q = rg.reindex(w.index).dropna()
            c, d = w[f.index].sum(), w[q.index].sum()
            out.append(dict(signal=day,code=item.code, index=item.index, common_weight=c,
                            common_names=len(f), revisions_weight=d, revisions_names=len(q),
                            growth=w[f.index[f.netprofit_yoy.gt(0)]].sum()/c if c else np.nan,
                            acceleration=w[f.index[f.accel.gt(0)]].sum()/c if c else np.nan,
                            guidance=w[q.index[q.gt(0)]].sum()/d if d else np.nan))
    return pd.DataFrame(out), guidance


def compare(q):
    results = []
    for level in (.4,.6):
        valid = q[q.common_weight.ge(level)&q.common_names.ge(5)]
        for h in (5,20):
            outcome = f'return{h}'
            for signal, g in valid.dropna(subset=[outcome,'momentum','A']).groupby('signal'):
                if len(g)<5 or min(g.growth.nunique(),g.acceleration.nunique())<3:
                    continue
                # Hold constituents, index-months and price controls fixed across the two scores.
                ranks = g[['momentum','A','growth','acceleration']].rank(pct=True)
                x = np.column_stack([np.ones(len(g)),ranks[['momentum','A']]])
                for method in ('growth','acceleration'):
                    rank = ranks[method]
                    z = rank-x@np.linalg.lstsq(x,rank,rcond=None)[0]
                    y = g[outcome]
                    high, low = y[z>z.median()],y[z<=z.median()]
                    results.append(dict(signal=signal,entry=g.entry.iloc[0],h=h,coverage=level,method=method,
                                        indices=len(g),high=high.mean(),low=low.mean(),
                                        diff=high.mean()-low.mean(),ic=z.corr(y,method='spearman')))
    return pd.DataFrame(results)


def main():
    r = pd.read_csv(OUT/'成分与公告覆盖.csv',parse_dates=['signal','snapshot','entry'])
    r = r[r.status.eq('has_snapshot')].sort_values(['amount','code'],ascending=[False,True])
    r = r.drop_duplicates(['signal','index'])
    f, revisions_all = features(r)
    q = r.merge(f,on=['signal','code','index'],validate='one_to_one')
    scores = compare(q)
    assert scores.groupby(['signal','h','coverage']).method.nunique().eq(2).all()
    nav = pd.read_parquet(ROOT/'etf_personal_backtest_results/20200101_e007_10000/daily_nav.parquet')
    nav = nav.set_index('date').sort_index()
    for h in (5,20):
        mask = scores.h.eq(h)
        scores.loc[mask,'e007_return'] = scores.loc[mask,'entry'].map(nav.value.shift(-h)/nav.value-1)
    scores['e007_active'] = scores.entry.map(nav.cash.div(nav.value).lt(.95))
    for name, frame in [('同比与加速共同样本',q),('同比与加速同月结果',scores)]:
        frame.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(scores.groupby(['coverage','h','method']).agg(n=('diff','size'),high=('high','mean'),
          low=('low','mean'),diff=('diff','mean'),ic=('ic','mean')).round(4))
    print('guidance valid',revisions_all.revision.notna().sum(),
          'companies', revisions_all.loc[revisions_all.revision.notna(),'ts_code'].nunique())
    for threshold in (.0,.1,.2):
        g=q[q.revisions_names.ge(3)&q.revisions_weight.ge(threshold)]
        print('guidance',threshold,len(g),g.signal.nunique(),g.groupby('signal').size().ge(5).sum())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
