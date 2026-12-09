"""Fixed1/2/4-calendar-week outcomes and next-week risk, same signal entry."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinate_meaning_effect_results';SOURCE=ROOT/'research/results/research_weekly_asset_trading_coordinates_results';DAILY=ROOT/'research/results/research_etf_short_shocks_results'

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(universe='Source1871catalogscreen;1283ETF/405textgroups weekly qualified pool, current P,N,Q complete. Original354ETF/20industry N,D,H,Q samepanel control. Exclusions and historyqualification inherited; no newprofitfilter.',
        outcomes='All horizons enter nextcalendarweek firstopen; exit1/2/4calendarweek end actual lastquote, entire exitweek must complete. Reindex exact market dates, no forwardfill or product reselect. Nextweek dailylogreturn sd>=3dailyquotes, divided by PRIOR60market-session sd>=40valid for normalizedrisk. Future window returns includes dailyclose-close overnight for risk only.',
        semantics='Nown vs same-text OTHER ETF current N/P; Qown vs other Q. Same current price-qualified representative, no selection by future/NAVavailability. D early/late breadth same reconstructed10+20nonlimitcohort. CurrentH vs next risk; does not establish investor identity or causality.',
        analysis='Same all-horizon-complete cohort for comparisons; currentNAVann strictly before nextentry DATE. Fixed horizons1,2,4 no besthorizon choice. Current market state N300>0 vs<=0 naturalzero, if used;5000sixcalendar-monthblocks, all years reported, no fullpath multiplecorrection. Pure factor diagnostics, no account/livechanges.'),indent=2))
    p=pd.read_parquet(SOURCE/'all_product_weekly.parquet');m=pd.read_parquet(DAILY/'inputs/market300.parquet');m['date']=pd.to_datetime(m.trade_date);cal=pd.DatetimeIndex(sorted(m.date));current_period=cal.max().to_period('W-FRI');weeks={period:pd.DatetimeIndex(g.values) for period,g in pd.Series(cal,index=cal).groupby(cal.to_period('W-FRI'))};updates=[]
    for path in (DAILY/'inputs').glob('fund_daily_*.parquet'):
        factor=DAILY/'inputs'/('fund_adj_'+path.stem.split('_')[-1]+'.parquet')
        if factor.exists():
            d=pd.read_parquet(path).merge(pd.read_parquet(factor)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;updates.append(d)
    updates=pd.concat(updates,ignore_index=True);frames=[]
    for i,(code,g) in enumerate(p.groupby('code')):
        d=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet');extra=updates[updates.ts_code.eq(code)]
        if not extra.empty:d=pd.concat([d,extra],ignore_index=True)
        d=d.sort_values('date').drop_duplicates('date',keep='last').set_index('date').reindex(cal);px=d.adj_close.where(d.adj_close>0);rr=np.log(px/px.shift(1));past=rr.rolling(60,min_periods=40).std(ddof=1).shift(1);groups=rr.groupby(cal.to_period('W-FRI'));weekvol=groups.std(ddof=1).where(groups.count()>=3)
        z=g.copy();entry=(d.open*d.adj_factor).reindex(pd.DatetimeIndex(z.entry)).to_numpy()
        for horizon in [1,2,4]:
            ends=[weeks.get(pd.Period(period,'W-FRI')+horizon,[]) for period in z.period];ends=[v[-1] if len(v) and v[-1].to_period('W-FRI')<current_period else pd.NaT for v in ends];z['exit_'+str(horizon)]=ends;endpx=px.reindex(pd.DatetimeIndex(ends)).to_numpy();z['return_'+str(horizon)]=np.log(endpx/entry)
        z['future_vol']=z.period.map(lambda x:weekvol.get(pd.Period(x,'W-FRI')+1,np.nan));z['future_vol']=z.future_vol.where(z.exit_1.notna());z['past_vol']=past.reindex(pd.DatetimeIndex(z.signal)).to_numpy();z['risk_ratio']=z.future_vol/z.past_vol;frames.append(z)
        if i%300==0:print('PRICE',i,flush=True)
    f=pd.concat(frames,ignore_index=True);assert np.allclose(np.expm1(f.return_1),f.next_return,equal_nan=True,atol=1e-9)
    for h in [1,2,4]:
        valid=f['return_'+str(h)].notna();assert f.loc[valid,'exit_'+str(h)].ge(f.loc[valid,'entry']).all();assert f.loc[valid,'exit_'+str(h)].le(cal.max()).all()
    f.to_parquet(OUT/'product_outcomes.parquet',index=False);(OUT/'outcome_checks.json').write_text(json.dumps(dict(original_oneweek_outcome_reproduced=True,same_entry_for_all_horizons=True,no_partial_exit_week=True,no_fill=True,no_live_change=True),indent=2));print('ROWS',len(f),'ETF',f.code.nunique())

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
