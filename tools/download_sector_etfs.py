"""Fixed thematic/sector ETF universe for allocation and pair diagnostics."""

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
import os
import time
import json
import pandas as pd
from tushare.pro.client import DataApi

ROOT=PROJECT_ROOT
DATA=ROOT/'data/sector_etfs'
UNIVERSE={
    '512800.SH':'bank','512880.SH':'securities','512010.SH':'medicine',
    '512200.SH':'real_estate','512660.SH':'defense','512400.SH':'nonferrous',
    '515220.SH':'coal','515210.SH':'steel','516020.SH':'chemicals',
    '516110.SH':'auto','159611.SZ':'power_utilities','512480.SH':'semiconductor',
    '512690.SH':'liquor',
}


def main():
    DATA.mkdir(exist_ok=True)
    cache=DATA/'raw'; cache.mkdir(exist_ok=True)
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip()
    api=DataApi(token,timeout=25)
    log=[]; frames=[]; metadata=[]
    for code,sector in UNIVERSE.items():
        collected={}
        for kind,endpoint in [('basic','fund_basic'),('daily','fund_daily'),('adj','fund_adj')]:
            dest=cache/f'{code}_{kind}.parquet'
            old=ROOT/'data/industry/etf_raw'/dest.name
            if dest.exists(): df=pd.read_parquet(dest)
            elif old.exists():
                df=pd.read_parquet(old); df.to_parquet(dest,index=False)
            else:
                params={'ts_code':code,'market':'E'} if kind=='basic' else {'ts_code':code,'start_date':'20150101','end_date':'20261021'}
                df=None
                for attempt in range(3):
                    try:
                        df=api.query(endpoint,**params)
                        if df.empty: raise ValueError('Empty response')
                        if len(df)>=5000: raise ValueError('Possible API row truncation')
                        df.to_parquet(dest,index=False)
                        time.sleep(.4)
                        break
                    except Exception as exc:
                        msg=str(exc).replace(token,'[REDACTED]')[:250]
                        if attempt==2 or '权限' in msg:
                            log.append({'etf':code,'api':endpoint,'error':msg}); break
                        time.sleep(3*(attempt+1))
            collected[kind]=df
            if kind=='adj' and df is not None and len(df)>=2000:
                yearly=[]
                for year in range(2015,2027):
                    part=cache/f'{code}_adj_{year}.parquet'
                    if part.exists(): piece=pd.read_parquet(part)
                    else:
                        piece=api.query('fund_adj',ts_code=code,start_date=f'{year}0101',end_date=min(f'{year}1231','20261021'))
                        piece.to_parquet(part,index=False)
                        time.sleep(.4)
                    yearly.append(piece)
                df=pd.concat(yearly,ignore_index=True).drop_duplicates(['ts_code','trade_date'])
                df.to_parquet(dest,index=False)
                collected[kind]=df
        if any(collected[k] is None or collected[k].empty for k in collected):
            print(f'{code}: incomplete, excluded',flush=True); continue
        daily=collected['daily']; adj=collected['adj']
        df=daily.merge(adj[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],how='left',validate='one_to_one')
        if df.adj_factor.isna().any():
            missing=df.loc[df.adj_factor.isna(),'trade_date']
            # Some fund_adj responses omit early history. Exclude, never backfill.
            if (missing >= adj.trade_date.min()).any():
                raise ValueError(f'{code}: internal gaps in adjustment factors')
            log.append({'etf':code,'excluded_early_rows_without_adj':int(len(missing))})
            df=df[df.adj_factor.notna()].copy()
        df['date']=pd.to_datetime(df.trade_date); df['adj_close']=df.close*df.adj_factor; df['sector']=sector
        frames.append(df)
        info=collected['basic'].copy(); info['sector_proxy']=sector; metadata.append(info)
        print(f'{code} {sector}: {len(df)} adjusted observations',flush=True)
    if frames:
        p=pd.concat(frames,ignore_index=True).sort_values(['date','ts_code'])
        assert not p.duplicated(['date','ts_code']).any()
        p.to_parquet(DATA/'adjusted.parquet',index=False)
        pd.concat(metadata,ignore_index=True).to_parquet(DATA/'metadata.parquet',index=False)
    (DATA/'download_log.json').write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__=='__main__': main()
