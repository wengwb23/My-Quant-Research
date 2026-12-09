"""Download index reference catalog, then exact-match broad ETF benchmark text. No credentials logged."""
from pathlib import Path
import os,json,sys,re
from datetime import datetime
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/etf_index_reference_20261120'

def main():
    OUT.mkdir(exist_ok=True)
    token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip()
    session=requests.Session();session.trust_env=False;frames=[];audit=[]
    for market in ['CSI','SSE','SZSE']:
        file=OUT/f'index_basic_full_{market}.parquet'
        if file.exists():z=pd.read_parquet(file)
        else:
            parts=[];seen=set()
            try:
                for offset in range(0,50000,5000):
                    r=session.post('https://api.tushare.pro',json=dict(api_name='index_basic',token=token,
                        params=dict(market=market,offset=offset,limit=5000),fields='ts_code,name,fullname,market,publisher,category,base_date,list_date,exp_date'),timeout=15)
                    r.raise_for_status();v=r.json()
                    if v.get('code')!=0:raise ValueError(str(v.get('msg','API error')))
                    q=pd.DataFrame(v['data']['items'],columns=v['data']['fields'])
                    if q.empty:break
                    if q.ts_code.duplicated().any() or set(q.ts_code)&seen:raise ValueError('Duplicate or ignored pagination response')
                    seen.update(q.ts_code);parts.append(q)
                    if len(q)<5000:break
                else:raise ValueError('Pagination safety cap reached')
                z=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
                if not z.empty:z.to_parquet(file,index=False)
            except Exception as e:
                audit.append(dict(market=market,status='unavailable',error=str(e).replace(token,'[REDACTED]')[:240]));continue
        audit.append(dict(market=market,status='downloaded_or_cached',rows=len(z)))
        if not z.empty:frames.append(z)
    (OUT/'download_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    if not frames:print('REFERENCE_UNAVAILABLE',json.dumps(audit,ensure_ascii=False));return
    cat=pd.concat(frames,ignore_index=True).drop_duplicates('ts_code');cat.to_parquet(OUT/'index_catalog.parquet',index=False)
    keys=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet',columns=['key']).key.unique()
    clean=lambda x:re.sub(r'\s+','',str(x))
    rows=[]
    full=cat['fullname'] if 'fullname' in cat else pd.Series('',index=cat.index)
    cleanfull=full.map(clean);cleanname=cat.name.map(clean)
    for key in sorted(keys):
        hit=cat[cleanfull.eq(clean(key))|cleanname.eq(clean(key))]
        rows.append(dict(key=key,status='unique_exact_match' if len(hit)==1 else ('ambiguous_exact_match' if len(hit)>1 else 'no_exact_match'),
            index_codes=';'.join(hit.ts_code),index_names=';'.join(hit['fullname'].fillna(hit.name) if 'fullname' in hit else hit.name)))
    result=pd.DataFrame(rows);result.to_csv(OUT/'ETF_index_exact_name_mapping.csv',index=False,encoding='utf-8-sig')
    (OUT/'manifest.json').write_text(json.dumps(dict(retrieved_at=datetime.now().astimezone().isoformat(),
        indexes=len(cat),ETF_text_groups=len(result),mapping_status=result.status.value_counts().to_dict(),
        exact_name_reference_only=True,not_historical_membership_or_publication_vintage=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print('REFERENCE',len(cat),result.status.value_counts().to_dict())

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
