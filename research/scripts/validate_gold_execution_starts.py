"""Start-date and account-size checks for frozen passive500 execution."""
import sys,types
import numpy as np
import pandas as pd
from research_gold_execution_integration import ROOT,STORE,EXT,REF,OUT,END,BASE,CAP,MODELS,BAND
from research_gold_cash_robustness import account
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

def main():
    t=pd.read_parquet(REF/'targets.parquet');t=t[t.pool.isin(['实盘归档池','全目录动态池'])&t.rule.isin(MODELS)];cs=sorted(set(t.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs]).drop_duplicates(['date','ts_code']);by={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.);lookup={c:{(d,'close'):v for d,v in zip(days,close[c].to_numpy())} for c in cs}
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    source=(EXT/'account_engine.py').read_text(encoding='utf-8');assert source.count('cash=10000.')==1 and source.count('lastvalue=10000.')==1;eng=types.ModuleType('execution_starts');exec(compile(source,'execution_starts.py','exec'),eng.__dict__)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    results=[];cache={}
    for (pool,rule),g in t.groupby(['pool','rule']):
        for start in pd.date_range('2020-01-01','2024-01-01',freq='QS'):
            for years in [1,2]:
                stop=start+pd.DateOffset(years=years)-pd.Timedelta(days=1);dd=days[(days>=start)&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])]
                for execution,band in [('严格调仓',0.),('过滤被动500',BAND)]:
                    def wrapped(prices,targets,calendar,dividends):return eng.ledger({c:types.SimpleNamespace(at=lookup[c]) for c in prices},targets,calendar,dividends,passive_band=band)
                    r,nav,tr,missing=account(types.SimpleNamespace(ledger=wrapped),close,rc,by,hh,dd,div,F.market,rates,f'{years}年_{start:%Y%m%d}');assert missing.empty
                    r.update(pool=pool,rule=rule,execution=execution,years=years,requested_start=str(start.date()),requested_end=str(stop.date()),capital=10000)
                    results.append(r)
        print('QUARTER_START_CHECK',pool,rule,len(results),flush=True)
    pd.DataFrame(results).to_csv(OUT/'quarterly_old_start_accounts.csv',index=False)
    size=[];parity=[]
    previous=pd.read_csv(OUT/'account_metrics.csv')
    for capital in [10000,30000,100000]:
        text=source.replace('cash=10000.',f'cash={capital}.').replace('lastvalue=10000.',f'lastvalue={capital}.');engine=types.ModuleType(f'size_{capital}');exec(compile(text,f'size_{capital}.py','exec'),engine.__dict__)
        for (pool,rule),g in t.groupby(['pool','rule']):
            for label,start,stop in [('2020至2025','2020-01-01','2025-12-31'),('近3年','2023-11-13',str(END.date())),('2026年内','2026-01-01',str(END.date()))]:
                dd=days[(days>=start)&(days<=stop)];hh=g[g.entry.between(dd[0],dd[-1])];codes=sorted(hh.code.unique())
                for execution,band in [('严格调仓',0.),('过滤被动500',BAND)]:
                    nav,tr,p,pos=engine.ledger({c:types.SimpleNamespace(at=lookup[c]) for c in codes},hh,dd,div,passive_band=band)
                    assert np.isclose(p.pnl.sum(),nav.value.iloc[-1]-capital,atol=1e-6)
                    if tr.empty:tr=pd.DataFrame(columns=['date','code','shares','price','amount','fee','side','terminal']);tr.date=pd.to_datetime(tr.date);tr.terminal=tr.terminal.astype(bool)
                    assert np.allclose(tr.fee,np.maximum(5.,tr.amount*.0005));assert all(pd.notna(rc.at[d,c]) and by[c].at[d,'vol']>0 for d,c in zip(tr.date,tr.code))
                    # Normalize both NAV and cash turnover/fees solely for shared return statistics.
                    # Raw fees/final are restored below; this does not assume fractional tradability.
                    normalized=nav.copy();normalized['value']*=10000/capital;scaled=tr.copy()
                    for c in ['amount','fee']:scaled[c]=pd.to_numeric(scaled[c])*10000/capital
                    r=metrics(normalized,scaled,F.market,rates,label);r.update(pool=pool,rule=rule,execution=execution,capital=capital,final=float(nav.value.iloc[-1]),fees=float(tr.fee.sum()),requested_start=start,requested_end=stop)
                    size.append(r)
                    if capital==10000:
                        ref=previous[previous.pool.eq(pool)&previous.rule.eq(rule)&previous.execution.eq(execution)&previous.account.eq(label)&previous.fee_case.eq('标准费用')].iloc[0]
                        assert np.isclose(ref.final,r['final'],atol=1e-6);parity.append(dict(pool=pool,rule=rule,execution=execution,account=label,difference=r['final']-ref.final))
        print('CAPITAL_CHECK',capital,len(size),flush=True)
    pd.DataFrame(size).to_csv(OUT/'capital_sensitivity_accounts.csv',index=False);pd.DataFrame(parity).to_csv(OUT/'capital_normalization_parity.csv',index=False);print('START_AND_CAPITAL_CHECK_READY',len(results),len(size),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
