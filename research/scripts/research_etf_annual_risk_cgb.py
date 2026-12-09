"""Build yearly dashboard risk metrics using published ChinaBond 1-year yields."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
from io import StringIO
import argparse
import numpy as np
import pandas as pd
import requests

ROOT = PROJECT_ROOT
OUT = ROOT / 'research/results/research_etf_tilt_grid_annual_results_10000'
YIELDS = ROOT / 'data' / 'china_cgb_1y.parquet'
URL = 'https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery'


def download(start, end):
    frames = []
    with requests.Session() as session:
        session.trust_env = False
        for begin in pd.date_range(start.normalize(), end, freq='90D'):
            stop = min(begin + pd.Timedelta(days=89), end)
            response = session.get(URL, params=dict(startDate=str(begin.date()),endDate=str(stop.date()),
                                   gjqx='1',qxId='hzsylqx',locale='cn_ZH'), timeout=30)
            response.raise_for_status()
            table = pd.read_html(StringIO(response.text))[-1]
            table = table[table.iloc[:,0].eq('中债国债收益率曲线')]
            rates = pd.DataFrame({'date':pd.to_datetime(table.iloc[:,1]),'yield_pct':pd.to_numeric(table.iloc[:,4])})
            if rates.empty or not rates.date.between(begin,stop).all() or rates.yield_pct.isna().any():
                raise ValueError(f'Invalid ChinaBond data for {begin.date()} to {stop.date()}')
            frames.append(rates)
    result = pd.concat(frames).sort_values('date')
    assert result.date.is_unique
    result.to_parquet(YIELDS,index=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    summary=pd.read_parquet(OUT/'summary.parquet').query("rule=='tilt_500'").set_index('years')
    nav=pd.read_parquet(OUT/'daily_nav.parquet').query("rule=='tilt_500'")
    trades=pd.read_parquet(OUT/'trades.parquet').query("rule=='tilt_500' and event=='trade'")
    market=pd.read_parquet(ROOT/'data/etf_broad_validation/research_ready.parquet',
            columns=['date','ts_code','adj_close']).query("ts_code=='510300.SH'").set_index('date').adj_close
    if args.download:
        download(nav.date.min()-pd.Timedelta(days=15),nav.date.max())
    rates=pd.read_parquet(YIELDS).set_index('date').yield_pct.sort_index()
    rows=[]
    for year,g in nav.groupby('years'):
        values=g.set_index('date').value.sort_index()
        # Strict lag avoids assuming same-day publication at the interval start close.
        known=pd.merge_asof(pd.DataFrame({'date':values.index}), rates.reset_index(),
                            on='date',direction='backward',allow_exact_matches=False,
                            tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
        daily=(1+known.shift()/100)**(1/252)-1
        returns=pd.DataFrame(dict(strategy=values.pct_change(fill_method=None),
            market=market.reindex(values.index).pct_change(fill_method=None),rf=daily))
        clean=returns.dropna()
        strategy=clean.strategy-clean.rf
        benchmark=clean.market-clean.rf
        beta,alpha=(np.polyfit(benchmark,strategy,1) if len(clean)>=2 and benchmark.std()>0
                    else (np.nan,np.nan))
        v=np.r_[10000.,values.to_numpy()]
        dd=v/np.maximum.accumulate(v)-1
        trough=int(dd.argmin())
        peak=int(np.flatnonzero(v[:trough+1]==v[:trough+1].max())[-1])
        hits=np.flatnonzero(v[trough+1:]>=v[peak])
        recovery=(f'谷至修复 {hits[0]+1}日 · 峰至修复 {trough-peak+hits[0]+1}日'
                  if len(hits) else f'未修复 · 谷底后观察{len(v)-1-trough}日')
        orders=trades[trades.years.eq(year)]
        turnover=(orders.signed_shares.abs()*orders.price_or_action_cash).sum()/(2*values.mean())
        rebalance_days=orders.loc[orders.date.gt(values.index[0]) & orders.date.lt(values.index[-1]),'date'].nunique()
        rows.append(dict(year=str(year),observations=len(clean),expected=len(values)-1,
            cagr=summary.at[year,'cagr'],volatility=returns.strategy.std()*np.sqrt(252),
            sharpe=strategy.mean()/strategy.std()*np.sqrt(252),alpha=252*alpha,beta=beta,
            drawdown=dd[trough],recovery=recovery,turnover=turnover,rebalance_days=rebalance_days))
    report=pd.DataFrame(rows)
    report.to_parquet(OUT/'annual_risk_cgb.parquet',index=False)
    print(report.round(4).to_string(index=False))


if __name__=='__main__':
    main()
