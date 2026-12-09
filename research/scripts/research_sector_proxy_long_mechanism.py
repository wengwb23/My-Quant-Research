"""2010+ CSI800 ten-sector PRICE INDEX mechanism diagnostic, not tradable ETF performance."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'data/sector_proxy_2010_20261113';OUT=ROOT/'research/results/research_historical_scope_audit_results'
MARKET='000300.SH';SIZE='000905.SH'

def main():
    OUT.mkdir(exist_ok=True);meta=pd.read_parquet(DATA/'index_metadata.parquet');cs=meta.ts_code.to_list();sector=[c for c in cs if c not in [MARKET,SIZE]];assert len(sector)==10
    raw=pd.concat([pd.read_parquet(DATA/f'{c}.parquet') for c in cs],ignore_index=True);px=raw.pivot(index='date',columns='ts_code',values='close').sort_index();days=px.index;assert px.notna().all().all();ret=px.pct_change(fill_method=None);vol=np.log(px/px.shift()).rolling(20).std();marketvol=ret[MARKET].rolling(20).std();vmed=marketvol.rolling(252).median();months=pd.Series(days,index=days).groupby(days.to_period('M')).agg(['first','last']);weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last());nextday=dict(zip(days[:-1],days[1:]));rows=[];events=[];coverage=[]
    for period in months.index:
        if period<pd.Period('2009-12') or period+1 not in months.index:continue
        signal=months.at[period,'last'];entry=months.at[period+1,'first'];stop=months.at[period+2,'first'] if period+2 in months.index else days[-1];i=days.get_loc(signal)
        if i<252:continue
        assert (pd.to_datetime(meta.loc[meta.ts_code.isin(sector),'list_date'])<=signal).all()
        R20=px.loc[signal,sector]/px.iloc[i-20][sector]-1;breadth=float(R20.gt(0).mean());chosen=vol.loc[signal,sector].sort_values(kind='stable').head(5).index.to_list();r60=px.at[signal,MARKET]/px.iloc[i-60][MARKET]-1;regime=('上行' if r60>0 else '下行')+('高波' if marketvol.at[signal]>vmed.at[signal] else '低波');low=breadth<.7;state=False
        checks=[signal]+[d for d in days[(days>=entry)&(days<stop)] if d in weekends and d in nextday and nextday[d]<stop]
        for d in checks:
            j=days.get_loc(d);C=bool((px.loc[d,[MARKET,SIZE]]/px.iloc[j-20][[MARKET,SIZE]]-1).gt(0).all());D=float(((px.loc[d,sector]/px.iloc[j-20][sector]-1).gt(0).astype(int)-(px.iloc[j-5][sector]/px.iloc[j-25][sector]-1).gt(0).astype(int)).mean());new=bool(low and C and (state or D>0))
            if d==signal or new!=state:events.append(dict(entry=nextday[d],month_entry=entry,state=float(new),signal=d))
            state=new
        rows.append(dict(entry=entry,stop=stop,signal=signal,breadth=breadth,low=low,sector_count=10,basket=','.join(chosen),regime=regime,marketR60=r60,marketvol20=marketvol.at[signal]))
    monthly=pd.DataFrame(rows);ev=pd.DataFrame(events).sort_values('entry').drop_duplicates('entry',keep='last');state=ev.set_index('entry').state.reindex(days).ffill().shift();diag=[];null_parts=[];rng=np.random.default_rng(20261126);N=5000
    def sample(entry):
        if entry<pd.Timestamp('2019-01-01'):return '2010至2018'
        if entry<pd.Timestamp('2026-01-01'):return '2019至2025'
        if entry<pd.Timestamp('2026-06-01'):return '2026前五月'
        return '2026六月后'
    for row in monthly[monthly.low].itertuples():
        dd=days[(days>row.entry)&(days<=row.stop)];basket=row.basket.split(',');rs=ret.loc[dd,basket].mean(axis=1).to_numpy();rw=ret.loc[dd,[MARKET,SIZE]].mean(axis=1).to_numpy();s=state.reindex(dd).to_numpy();assert np.isfinite(np.r_[rs,rw,s]).all();actual=float(s@rs);constant=float(s.mean()*rs.sum());label=sample(row.entry);diag.append(dict(sample=label,year=row.entry.year,entry=row.entry,stop=row.stop,regime=row.regime,breadth=row.breadth,valid_days=len(dd),stock_days=int(s.sum()),basket_advantage=actual,constant_exposure=constant,timing=actual-constant,wide_advantage=float(s@rw),basket_minus_wide=float(s@(rs-rw)),unconditional_lowvol=float(rs.sum()),partial=bool(row.entry.to_period('M')==pd.Period('2026-11'))))
        offsets=rng.integers(0,len(s),size=N);idx=(np.arange(len(s))[None,:]-offsets[:,None])%len(s);null=(s[idx]*rs[None,:]).sum(axis=1);null_parts.append((label,null,actual))
    diag=pd.DataFrame(diag);diag.to_csv(OUT/'proxy_2010_monthly_mechanism.csv',index=False);monthly.to_csv(OUT/'proxy_2010_all_months_coverage.csv',index=False);ev.to_csv(OUT/'proxy_2010_frozen_recovery_events.csv',index=False)
    summary=diag.groupby('sample').agg(months=('entry','size'),valid_days=('valid_days','sum'),stock_days=('stock_days','sum'),basket_advantage=('basket_advantage','sum'),constant_exposure=('constant_exposure','sum'),timing=('timing','sum'),wide_advantage=('wide_advantage','sum'),basket_minus_wide=('basket_minus_wide','sum'),unconditional_lowvol=('unconditional_lowvol','sum')).reset_index();summary.to_csv(OUT/'proxy_2010_period_mechanism.csv',index=False)
    diag.groupby(['sample','regime']).agg(months=('entry','size'),stock_days=('stock_days','sum'),timing=('timing','sum'),basket_minus_wide=('basket_minus_wide','sum'),basket_advantage=('basket_advantage','sum')).reset_index().to_csv(OUT/'proxy_2010_known_regime_mechanism.csv',index=False)
    placebos=[]
    for label in sorted({x[0] for x in null_parts}):
        parts=[x for x in null_parts if x[0]==label];null=sum(x[1] for x in parts);actual=sum(x[2] for x in parts);placebos.append(dict(sample=label,trials=N,actual=actual,random_median=np.median(null),q025=np.quantile(null,.025),q975=np.quantile(null,.975),actual_percentile=np.mean(null<actual),upper_tail_p=(1+(null>=actual).sum())/(N+1)))
    pd.DataFrame(placebos).to_csv(OUT/'proxy_2010_timing_placebo.csv',index=False)
    (OUT/'proxy_protocol.json').write_text(json.dumps(dict(data='12CSI price indices,10fixed800sectors plus300/500;2005preheat,2010+diagnostic',publication='sector publication dates from index_basic all2009-07-03;prepublication prices only warmup,nottraded2005history',cash_backtest=False,notETF=True,not_total_return=True,no_gold=True,interpretation='Test only lowbreadth stock recovery mechanism versus cash;priceindices lackETFfees,premiums,dividends,tradingunits;never labelled realstrategyreturns',regime='Signal-known60sessionmarketreturn sign and20dayvol relative trailing252median;not tuned threshold',outputs='dailyfixedweight arithmetic sums,not compoundedreturns oralpha',no_live_change=True,no_new_OOS=True),ensure_ascii=False,indent=2),encoding='utf-8');print('LONG_PROXY',len(monthly),'months',len(diag),'lowbreadth months',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
