"""Broad5minute tail features, external daily validation and exact trading-date outcomes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_followup_results';DATA=ROOT/'data/etf_tail_minutes/sina_20261119'

def aggregate(path):
    d=pd.read_parquet(path);d['trade_time']=pd.to_datetime(d.trade_time);d['date']=d.trade_time.dt.normalize();d['clock']=d.trade_time.dt.strftime('%H:%M')
    for col in ['open','high','low','close','vol','amount']:d[col]=pd.to_numeric(d[col],errors='coerce')
    expected=set(pd.date_range('2000-01-01 09:35','2000-01-01 11:30',freq='5min').strftime('%H:%M'))|set(pd.date_range('2000-01-01 13:05','2000-01-01 15:00',freq='5min').strftime('%H:%M'));reg=d[d.clock.isin(expected)].copy();reg['tv']=reg.vol.where(reg.clock>'14:30',0);reg['ta']=reg.amount.where(reg.clock>'14:30',0);reg['pv']=reg.vol.where(reg.clock.between('14:05','14:30'),0)
    g=reg.groupby('date');a=g.agg(bars=('clock','nunique'),valid_volume_bars=('vol','count'),valid_amount_bars=('amount','count'),day_volume=('vol','sum'),day_amount=('amount','sum'),tail_volume=('tv','sum'),tail_amount=('ta','sum'),placebo_volume=('pv','sum'))
    prices=reg.pivot(index='date',columns='clock',values='close')
    for clock,label in [('14:00','p1400'),('14:30','p1430'),('14:55','p1455'),('15:00','close')]:a[label]=prices.get(clock,np.nan)
    a['open']=reg[reg.clock.eq('09:35')].set_index('date').open;a['source_complete']=a.bars.eq(48)&a.valid_volume_bars.eq(48)&a[['open','p1400','p1430','close']].gt(0).all(axis=1)&a.day_volume.gt(0);a['day_amount']=a.day_amount.where(a.valid_amount_bars.eq(48));a['tail_amount']=a.tail_amount.where(a.valid_amount_bars.eq(48));a['tail_share']=a.tail_volume/a.day_volume;a['tail_amount_share']=a.tail_amount/a.day_amount;a['tail_return']=np.log(a.close/a.p1430);a['pre_return']=np.log(a.p1430/a.open);a['placebo_return']=np.log(a.p1430/a.p1400);a['last5_return']=np.log(a.close/a.p1455);a['code']=d.ts_code.iloc[0];return a.reset_index()

def main():
    OUT.mkdir(exist_ok=True);u=pd.read_csv(OUT/'secondary_universe.csv',dtype={'list_date':str,'delist_date':str});u=u.drop_duplicates('code');meta=u.set_index('code');parts=[];qualities=[]
    extra=[];inputs=ROOT/'research/results/research_etf_short_shocks_results/inputs'
    for file in inputs.glob('fund_daily_*.parquet'):
        date=file.stem.split('_')[-1];adj=inputs/f'fund_adj_{date}.parquet';d=pd.read_parquet(file)
        if adj.exists():d=d.merge(pd.read_parquet(adj)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one')
        else:d['adj_factor']=np.nan
        d['date']=pd.to_datetime(d.trade_date);extra.append(d)
    extra=pd.concat(extra,ignore_index=True);audit=[]
    for i,code in enumerate(u.code):
        path=DATA/f'{code}_5min.parquet'
        if not path.exists():continue
        a=aggregate(path);listing=pd.to_datetime(meta.loc[code,'list_date'],errors='coerce');ending=pd.to_datetime(meta.loc[code,'delist_date'],errors='coerce');a['historical_listing_ok']=a.date.ge(listing)&(a.date.lt(ending) if pd.notna(ending) else True)
        quote=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet';daily=[]
        if quote.exists():daily.append(pd.read_parquet(quote,columns=['date','open','close','vol','amount','adj_factor']))
        tail=extra[extra.ts_code.eq(code)]
        if not tail.empty:daily.append(tail[['date','open','close','vol','amount','adj_factor']])
        daily=pd.concat(daily,ignore_index=True).drop_duplicates('date',keep='last') if daily else pd.DataFrame(columns=['date','open','close','vol','amount','adj_factor']);daily=daily.rename(columns={'open':'daily_open','close':'daily_close','vol':'daily_vol','amount':'daily_amount'})
        a=a.merge(daily,on='date',how='left',validate='one_to_one');a['volume_error']=(a.day_volume-a.daily_vol*100).abs()/(a.daily_vol*100);a['amount_error']=(a.day_amount-a.daily_amount*1000).abs()/(a.daily_amount*1000);a['close_error']=(a.close-a.daily_close).abs();a['open_error']=(a.open-a.daily_open).abs();a['external_available']=a.daily_close.gt(0)&a.daily_vol.gt(0);a['external_ok']=a.external_available&a.volume_error.le(.005)&a.close_error.le(.00101)&a.open_error.le(.00101)&(a.amount_error.le(.005)|a.day_amount.isna())
        qualities.append(a.copy());z=a[a.source_complete&a.historical_listing_ok&(~a.external_available|a.external_ok)].copy().sort_values('date');z['rest_volume']=z.day_volume-z.tail_volume;z['rest_amount']=z.day_amount-z.tail_amount;z['regime']=np.where(z.date.lt('2026-07-06'),'SH_pre20260706','SH_post20260706') if code.endswith('.SH') else 'SZ_call';z['key']=str(meta.loc[code,'key']);z['name']=str(meta.loc[code,'name'])
        for col,label in [('tail_share','share_abnormal'),('tail_volume','tail_volume_abnormal'),('tail_amount','tail_amount_abnormal'),('rest_amount','rest_amount_abnormal')]:
            baseline=z.groupby('regime')[col].transform(lambda v:v.rolling(20,min_periods=20).median().shift(1));z[label]=np.log(z[col]/baseline).where(z[col].gt(0)&baseline.gt(0))
        z['liquidity']=z.day_amount.rolling(20,min_periods=20).mean().shift(1);z['prior20_external_ok']=z.groupby('regime').external_ok.transform(lambda v:v.astype(int).rolling(20,min_periods=20).sum().shift(1)).eq(20);parts.append(z)
        audit.append(dict(code=code,raw_days=len(a),complete_days=int(a.source_complete.sum()),known_daily_comparisons=int(a.external_available.sum()),daily_mismatch=int((a.external_available&~a.external_ok).sum()),usable_days=len(z),baseline20_days=int(z.share_abnormal.notna().sum())))
        if i%300==0:print('FEATURE',i,flush=True)
    f=pd.concat(parts,ignore_index=True);q=pd.concat(qualities,ignore_index=True);q[['code','date','source_complete','historical_listing_ok','external_available','external_ok','volume_error','amount_error','close_error','open_error']].to_parquet(OUT/'daily_quality.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'coverage_by_code.csv',index=False)
    index=aggregate(DATA/'000300.SH_5min.parquet');index=index[index.source_complete].sort_values('date');index.to_csv(OUT/'index_daily_tail.csv',index=False);cal=pd.DatetimeIndex(index.date);ordinal=pd.Series(np.arange(len(cal)),index=cal);nextday=pd.Series(cal,index=cal).shift(-1);f['position']=f.date.map(ordinal);f['next_date']=f.date.map(nextday)
    future=f[['code','date','open','close','adj_factor','external_ok']].rename(columns={c:'next_'+c for c in ['date','open','close','adj_factor','external_ok']});f=f.merge(future,on=['code','next_date'],how='left',validate='many_to_one');f['forward_1']=np.log(f.next_close/f.next_open);f['overnight_gap_adjusted']=np.log(f.next_open*f.next_adj_factor/(f.close*f.adj_factor));f.loc[~(f.adj_factor.gt(0)&f.next_adj_factor.gt(0)),'overnight_gap_adjusted']=np.nan
    endmap=pd.Series(cal,index=cal).shift(-5);f['exit5_date']=f.date.map(endmap);endpoint=f[['code','date','close','adj_factor','external_ok']].rename(columns={'date':'exit5_date','close':'exit5_close','adj_factor':'exit5_factor','external_ok':'exit5_external_ok'});f=f.merge(endpoint,on=['code','exit5_date'],how='left',validate='many_to_one');f['forward_5']=np.log(f.exit5_close*f.exit5_factor/(f.next_open*f.next_adj_factor));f.loc[~(f.exit5_factor.gt(0)&f.next_adj_factor.gt(0)),'forward_5']=np.nan
    f=f.merge(index[['date','tail_return','pre_return']].rename(columns={'tail_return':'index_tail_return','pre_return':'index_pre_return'}),on='date',how='left',validate='many_to_one');f['tail_vs_300']=f.tail_return-f.index_tail_return;f.to_parquet(OUT/'tail_features_and_outcomes.parquet',index=False)
    allowed=f[np.isfinite(f[['share_abnormal','tail_amount_abnormal','liquidity','tail_return']]).all(axis=1)&f.prior20_external_ok&f.external_ok].copy();reps=allowed.sort_values(['date','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['date','key']);reps.to_parquet(OUT/'historical_representatives.parquet',index=False)
    cov=dict(catalog=1871,planned_ETF=len(u),downloaded_ETF=len(audit),usable_ETF=f.code.nunique(),text_groups=f.key.nunique(),first=str(f.date.min().date()),last=str(f.date.max().date()),raw_usable_ETF_days=len(f),full_index_days=len(cal),twenty_day_baseline_ETF=f.loc[f.share_abnormal.notna(),'code'].nunique(),effect_candidate_ETF=reps.code.nunique(),effect_candidate_groups=reps.key.nunique(),effect_candidate_days=reps.date.nunique(),effect_first=str(reps.date.min().date()),effect_last=str(reps.date.max().date()),unknown_external_latest_rows=int((f.date.eq(f.date.max())&~f.external_available).sum()),amount_present_ETF=f.loc[f.day_amount.notna(),'code'].nunique())
    (OUT/'coverage.json').write_text(json.dumps(cov,indent=2));summary=json.loads((OUT/'download_summary.json').read_text());summary.pop('amount_not_observed',None);summary['amount_observed_ETF']=cov['amount_present_ETF'];summary['amount_availability']='Actual field audited; no price-times-volume estimation';(OUT/'download_summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'checks.json').write_text(json.dumps(dict(minute_daily_units_checked=True,partial_days_excluded=True,historical_listing_filter=True,past20_baseline_excludes_current=True,representatives_use_past_liquidity=True,nextday_exact_index_calendar=True,overnight_adjustment_missing_not_filled=True,no_actor_identification=True,no_live_change=True),indent=2));print(cov);print(pd.DataFrame(audit)[['raw_days','complete_days','daily_mismatch']].sum().to_dict())

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
