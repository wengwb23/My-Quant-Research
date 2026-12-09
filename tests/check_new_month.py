"""Check only the pre-existing low-vol20/top5 rule on newly completed October."""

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
import numpy as np
import pandas as pd

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_alpha_results'


def main():
    old=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    extra=pd.read_parquet(ROOT/'data/monthly_increment_20261103/adjusted_increment.parquet')
    p=pd.concat([old,extra],ignore_index=True)
    assert not p.duplicated(['date','ts_code']).any()
    oldcal=pd.read_parquet(ROOT/'data/benchmark.parquet').date
    newcal=pd.to_datetime(pd.read_parquet(ROOT/'data/monthly_increment_20261103/market.parquet').trade_date)
    calendar=pd.DatetimeIndex(sorted(set(oldcal)|set(newcal)))
    obs=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    px=obs.ffill(limit=5)
    amount=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
    signal=calendar[calendar.to_period('M')==pd.Period('2026-09')][-1]
    entry=calendar[calendar.to_period('M')==pd.Period('2026-10')][0]
    exit_date=calendar[calendar.to_period('M')==pd.Period('2026-11')][0]
    eligible=obs.notna().rolling(252,min_periods=252).sum().ge(240)&obs.notna()&amount.rolling(20,min_periods=19).mean().ge(5000)
    codes=px.columns[eligible.loc[signal]]
    vol=np.log(px/px.shift(1)).rolling(20,min_periods=20).std().loc[signal,codes]
    selected=vol.sort_values(kind='stable').index[:5]
    assert obs.loc[[entry,exit_date],codes].notna().all().all()
    results=[];holdings=[]
    for name,assets in [('equal_all',codes),('low_vol5',selected)]:
        gross=(px.loc[exit_date,assets]/px.loc[entry,assets]-1).mean()
        for fee in [0,5,10]:results.append([signal,entry,exit_date,name,len(assets),fee,gross,(1-fee/10000)**2*(1+gross)-1])
        for code in assets:holdings.append([signal,entry,exit_date,name,code,1/len(assets)])
    out=pd.DataFrame(results,columns=['signal','entry','exit','strategy','n','cost_bps','gross_ret','net_ret'])
    out.to_csv(OUT/'new_october_cohort.csv',index=False)
    pd.DataFrame(holdings,columns=['signal','entry','exit','strategy','etf','weight']).to_csv(OUT/'new_october_weights.csv',index=False)
    print(out[out.cost_bps.eq(5)].to_string(index=False))


if __name__=='__main__':main()
