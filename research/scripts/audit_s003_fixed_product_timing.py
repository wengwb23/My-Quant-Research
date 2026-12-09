"""Reconcile S003 account exports and measure monthly timing concentration."""
import numpy as np
import pandas as pd

from research_s003_product_attribution import BASE, CROSS, FIXED, OUT, SAME, ROOT


def main():
    summary=pd.read_csv(OUT/'账户指标.csv')
    audit=pd.read_csv(OUT/'时点替代品.csv',parse_dates=['signal']).set_index('signal')
    assert len(summary)==70 and summary.end.nunique()==1 and summary.rf_complete.all()
    assert summary.groupby(['window','strategy','mode']).capital.nunique().eq(2).all()
    annual,monthly,sensitivity,splits=[],[],[],[]
    for cap in (10000,100000):
        navs={}
        for row in summary[summary.window.eq('2020起')&summary.capital.eq(cap)].itertuples():
            path=ROOT/row.source
            h=pd.read_parquet(path/'holdings.parquet')
            actual=h[h.signal.isin(audit.index)].set_index('signal').code
            eligible=audit if row.mode=='每个现金月' else audit[audit.original]
            if row.strategy in FIXED:
                expected=pd.Series(row.strategy,index=eligible.index,name='code')
            elif row.strategy==BASE:
                expected=eligible.leader.rename('code')
            else:
                col='same' if row.strategy==SAME else 'cross'
                assert row.strategy in (SAME,CROSS)
                expected=eligible[col].fillna(eligible.leader).rename('code')
            pd.testing.assert_series_equal(actual.sort_index(),expected.sort_index(),check_freq=False)
            values=pd.read_parquet(path/'daily_nav.parquet').set_index('date').value
            assert np.isclose(values.iloc[-1]/cap-1,row.net_return)
            navs[row.strategy,row.mode]=values
            end=values.groupby(values.index.year).last()
            annual.extend(dict(capital=cap,strategy=row.strategy,mode=row.mode,year=year,net_return=v)
                          for year,v in (end/end.shift(fill_value=cap)-1).items())
            if row.strategy=='512890.SH':
                trades=pd.read_parquet(path/'trades.parquet')
                last=pd.Timestamp('2021-10-22')
                first=pd.Timestamp('2021-10-25')
                qty=trades.loc[trades.code.eq(row.strategy)&trades.date.lt(last),'signed_shares'].sum()
                assert qty>0 and not trades.date.between(last,first).any()
                assert np.isclose(values.at[first]-values.at[last],qty*(2*.801-1.639),atol=.01)
                splits.append(dict(capital=cap,mode=row.mode,shares_before=qty,shares_after=2*qty,
                                   nav_halt=values.at[last],nav_resume=values.at[first],
                                   daily_return=values.at[first]/values.at[last]-1))
        for code in FIXED:
            a=navs[code,'原信号']; b=navs[code,'每个现金月']
            r=pd.concat([a,b],axis=1,keys=['signal','all_cash'])
            end=r.groupby(r.index.to_period('M')).last()
            logs=np.log(end/end.shift(fill_value=cap))
            delta=logs.signal-logs.all_cash
            complete=delta[delta.index<r.index.max().to_period('M')]
            best=complete.idxmax()
            monthly.extend(dict(code=code,capital=cap,month=str(t),timing_log_delta=v) for t,v in delta.items())
            sensitivity.append(dict(code=code,capital=cap,base_T=(a.iloc[-1]/b.iloc[-1]-1),
                                    before_incomplete_month=np.expm1(complete.sum()),best_month=str(best),
                                    best_log=complete[best],without_best=np.expm1(complete.drop(best).sum())))
    pd.DataFrame(annual).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(OUT/'固定产品逐月择时增量.csv',index=False,encoding='utf-8-sig')
    data=pd.DataFrame(sensitivity)
    data.to_csv(OUT/'固定产品择时留一诊断.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(splits).to_csv(OUT/'512890拆分核验.csv',index=False,encoding='utf-8-sig')
    print(data.to_string(index=False))
    print(summary[summary.window.isin(['2020起','2026六月起'])][
        ['window','strategy','mode','capital','net_return','sharpe','max_drawdown']].to_string(index=False))


if __name__=='__main__':
    main()
