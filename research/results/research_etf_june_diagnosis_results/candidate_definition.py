def representatives(panel, meta, signal):
    """Compute only current/past features. Does not require a future exit quote."""
    dates = pd.DatetimeIndex(sorted(panel.loc[panel.date.le(signal),'date'].unique()))[-253:]
    p = panel.loc[panel.date.isin(dates)]
    px = p.pivot(index='date', columns='ts_code', values='adj_close').sort_index().tail(253)
    if len(px) < 253 or px.index[-1] != signal or px.loc[signal, PROXIES].isna().any():
        raise ValueError('Missing signal-date benchmark data or insufficient history')
    r = px.pct_change(fill_method=None)
    m = r[PROXIES[0]]
    factors = pd.DataFrame({'market':m, 'size':r[PROXIES[1]]-m})
    turn = p.pivot(index='date', columns='ts_code', values='turnover_quality_proxy_pct').reindex_like(px)
    amounts = p.pivot(index='date', columns='ts_code', values='amount').reindex_like(px).tail(20)
    amt = amounts.mean().where(amounts.count()==20)
    ff = frames(px,turn)
    text = meta.name.fillna('')+' '+meta.benchmark.fillna('')
    eligible = meta[meta.fund_type.eq('股票型') & ~text.str.contains(ORIGINAL_EXCLUDE)]
    bench = px[PROXIES]
    recent = px.iloc[-1]/px.iloc[-21]-1
    prior = px.iloc[-21]/px.iloc[-41]-1
    mr = bench.iloc[-1]/bench.iloc[-21]-1
    mp = bench.iloc[-21]/bench.iloc[-41]-1
    rows=[]
    for code,row in eligible.iterrows():
        if code not in px or not px.at[signal,code]>0 or px[code].tail(252).count()<240 or not amt[code]>=5000:
            continue
        if not all(np.isfinite(v.at[signal,code]) for v in ff.values()):
            continue
        fit=factors.assign(y=r[code]).tail(252).dropna()
        short=fit.loc[fit.index>=px.index[-60]]
        if len(fit)<200 or len(short)<50:
            continue
        beta=lambda a:np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[['market','size']]]),a.y,rcond=None)[0][1:]
        bm,bs=.5*beta(fit)+.5*beta(short)
        now=recent[code]-bm*mr.iloc[0]-bs*(mr.iloc[1]-mr.iloc[0])
        old=prior[code]-bm*mp.iloc[0]-bs*(mp.iloc[1]-mp.iloc[0])
        adj5=px.iloc[-1][code]/px.iloc[-6][code]-1-bm*(bench.iloc[-1,0]/bench.iloc[-6,0]-1)-bs*(bench.iloc[-1,1]/bench.iloc[-6,1]-bench.iloc[-1,0]/bench.iloc[-6,0])
        if not np.isfinite(now) or not np.isfinite(adj5):
            continue
        rows.append(dict(code=code,name=row['name'],category=row.category_proxy,benchmark=re.sub(r'[\s×*%]|收益率|收益','',str(row.benchmark)),
                         amount20=float(amt[code]),vol20=float(ff['vol20'].at[signal,code]),return20=float(recent[code]),
                         adjusted20=float(now),prior_adjusted20=float(old) if np.isfinite(old) else None))
    b=pd.DataFrame(rows)
    if b.empty:raise ValueError('No qualifying ETF')
    b=b.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('benchmark')
    if len(b)<10:raise ValueError('Fewer than 10 qualifying distinct benchmarks')
    extra=text.str.contains(EXTRA_EXCLUDE,case=False,regex=True)
    b=b[b.category.isin(CATEGORIES)&~b.code.isin(meta.index[extra])].drop_duplicates('category').copy()
    if len(b)<5:raise ValueError('Fewer than five qualifying industry representatives')
    breadth=float(b.return20.gt(0).mean())
    b['persistent']=b.adjusted20.gt(b.adjusted20.median())&b.prior_adjusted20.gt(b.prior_adjusted20.median())
    return b,px,breadth
