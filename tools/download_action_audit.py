"""Small, isolated data supplement for identified deferred exits, not a universe refresh."""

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
import os,json,time,hashlib
import pandas as pd
import tushare as ts
import requests

ROOT=PROJECT_ROOT
OUT=ROOT/'data/corporate_action_audit_20261104'

def main():
    OUT.mkdir(exist_ok=True)
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    pro=ts.pro_api(token);log={}
    for api in ['daily','stk_limit']:
        p=OUT/f'601995.SH_{api}.parquet'
        if not p.exists():
            for attempt in range(3):
                try:
                    a=getattr(pro,api)(ts_code='601995.SH',start_date='20260901',end_date='20261103')
                    if a is None or a.empty or len(a)>=5000:raise RuntimeError('Empty/truncated response')
                    a.to_parquet(p,index=False);break
                except Exception as exc:
                    if attempt==2:raise RuntimeError(str(exc).replace(token,'[REDACTED]')[:200]) from None
                    time.sleep(1)
        log[api]=len(pd.read_parquet(p))
    for code in ['000063.SZ','002142.SZ','600340.SH','601059.SH']:
        p=OUT/f'{code}_suspend_d.parquet'
        try:
            if not p.exists():
                a=pro.suspend_d(ts_code=code,start_date='20200101',end_date='20261103')
                if a is None or len(a)>=5000:raise RuntimeError('Invalid/truncated suspend response')
                a.to_parquet(p,index=False)
            log[code+'_suspend']=len(pd.read_parquet(p))
        except Exception as exc:log[code+'_suspend_error']=str(exc).replace(token,'[REDACTED]')[:200]
    sources={
       'cicc_listing_20261027.pdf':'https://static.cninfo.com.cn/finalpage/2026-10-27/1225627350.PDF',
       'cinda_exchange_20261015.pdf':'https://static.cninfo.com.cn/finalpage/2026-10-15/1225604670.PDF',
       'nbcb_rights_20211119.pdf':'https://disc.static.szse.cn/download/disc/disk02/finalpage/2021-11-19/4607a770-aa01-41c1-b5f6-530905add884.PDF'}
    for name,url in sources.items():
        p=OUT/name
        try:
            if not p.exists():
                r=requests.get(url,timeout=25);r.raise_for_status()
                if not r.content.startswith(b'%PDF'):raise RuntimeError('Not PDF')
                p.write_bytes(r.content)
            log[name]={'url':url,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        except Exception as exc:log[name]={'url':url,'error':str(exc)[:200]}
    (OUT/'download_manifest.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(log,ensure_ascii=True),flush=True)

if __name__=='__main__':main()
