"""Auditable multi-asset ETF expansion, including every dated delisted catalog ETF.

Resumable four-year requests, no future metadata silently used as historical classification.
"""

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
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,json,os,re,time
import numpy as np
import pandas as pd
from tushare.pro.client import DataApi

ROOT=PROJECT_ROOT
DEST=ROOT/'data/etf_broad_validation'
GROUPS=[('us_equity','纳斯达克|纳指|标普|美国|美股'),('hk_equity','恒生|港股|香港|中概'),
 ('japan_equity','日经|日本'),('overseas_other','德国|法国|全球|海外|亚太|欧洲|东南亚|沙特'),
 ('convertible_bond','可转债|转债'),('rates_bond','国债|国开|政金|政策性金融债'),('credit_bond','债券|信用债|公司债|城投债|短债'),
 ('cash','货币|保证金|现金'),('gold','黄金'),('commodity','豆粕|原油|商品|有色金属期货|能源化工期货'),
 ('dividend','红利|股息'),('value','价值|基本面'),('growth','成长'),('lowvol_quality','低波|质量|ESG'),
 ('csi300','沪深300'),('csi500','中证500'),('csi1000','中证1000'),('csi2000','中证2000|国证2000'),
 ('sse50','上证50|上证180'),('star','科创'),('chinext','创业板'),('broad_other','深证100|中证100|深证成指|中证800|中证A|上证综指'),
 ('bank','银行'),('securities','证券|券商'),('insurance_finance','保险|金融'),
 ('healthcare','医药|医疗|生物|疫苗|创新药|中药'),('consumer','消费|食品|饮料|酒'),
 ('semiconductor','半导体|芯片'),('electronics','电子'),('software','计算机|软件|信息技术|大数据|云计算|人工智能'),
 ('telecom','通信|5G'),('media','传媒|游戏|文化'),('defense','军工|国防|航空航天'),
 ('clean_energy','新能源|光伏|风电|储能|电池|碳中和'),('auto','汽车|车联网'),
 ('metals','有色|金属|黄金股'),('coal','煤炭'),('steel','钢铁'),('chemicals','化工'),
 ('oil_gas','石油|石化|油气|能源'),('utilities','电力|公用|水务'),('realestate','地产|房地产'),
 ('construction','建筑|建材|基建'),('transport','交通|运输|物流|航运'),('agriculture','农业|养殖|畜牧|农牧'),
 ('appliances','家电'),('retail_tourism','商贸|零售|旅游'),('environment','环保'),('industry_machinery','工业|机械|制造|机器人'),
 ('materials','材料'),('textile','纺织|服装'),('other_equity','')]


def classify(row):
    text=str(row['name'])+' '+str(row['benchmark'])
    for name,pattern in GROUPS:
        if not pattern or re.search(pattern,text):return name


def prepare():
    DEST.mkdir(exist_ok=True);(DEST/'raw').mkdir(exist_ok=True)
    frames=[pd.read_parquet(ROOT/f'data/etf_catalog_20261104/fund_{status}.parquet') for status in ['L','D']]
    allfunds=pd.concat(frames,ignore_index=True)
    catalog=allfunds[allfunds.name.fillna('').str.contains('ETF',case=False)&~allfunds.name.fillna('').str.contains('联接')].copy()
    catalog['category_proxy']=catalog.apply(classify,axis=1)
    catalog['listed']=pd.to_datetime(catalog.list_date,errors='coerce')
    catalog['ended']=pd.to_datetime(catalog.delist_date,errors='coerce')
    catalog.to_parquet(DEST/'catalog.parquet',index=False)
    dated=catalog[catalog.listed.notna()&catalog.listed.le(pd.Timestamp('2026-11-03'))].copy()
    cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
    old=pd.read_parquet(ROOT/'data/etf_expanded_20261103/selected_metadata.parquet')
    selected=pd.concat([old,dated[dated.fund_type.eq('股票型')&dated.category_proxy.isin(cats)]])
    selected=selected.drop_duplicates('ts_code').sort_values(['status','listed','ts_code'])
    selected.to_parquet(DEST/'selected_metadata.parquet',index=False)
    selected[['ts_code','name','status','list_date','delist_date','category_proxy','benchmark']].to_csv(DEST/'selected_metadata.csv',index=False,encoding='utf-8-sig')
    return selected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
    selected=prepare();print('Selected',len(selected),'by status',selected.status.value_counts().to_dict(),flush=True)
    if args.prepare_only:return
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    api=DataApi(token,timeout=30)
    def query(endpoint,code,start,end):
        path=DEST/'raw'/f'{code}_{endpoint}_{start}_{end}.parquet'
        if path.exists():return pd.read_parquet(path)
        for attempt in range(4):
            try:
                z=api.query(endpoint,ts_code=code,start_date=start,end_date=end)
                if z is None:raise RuntimeError('None response')
                if len(z)>=1900:raise RuntimeError('Unexpected row cap risk in four-year block')
                z.to_parquet(path,index=False);time.sleep(.2);return z
            except Exception as e:
                message=str(e).replace(token,'[REDACTED]')[:220]
                if '权限' in message or '积分' in message or attempt==3:raise RuntimeError(f'{endpoint}: {message}') from None
                time.sleep(2*(attempt+1))
    def fetch(row):
        output=DEST/'raw'/f'{row.ts_code}_merged.parquet'
        cached=ROOT/'data/etf_expanded_20261103/raw'/output.name
        if cached.exists() and not output.exists():
            import shutil
            for suffix in ['merged','fund_share']:
                name=f'{row.ts_code}_{suffix}.parquet'
                shutil.copyfile(cached.parent/name,DEST/'raw'/name)
        if output.exists():return {'code':row.ts_code,'cached':True}
        start=max(pd.Timestamp('2004-01-01'),row.listed)
        end=min(pd.Timestamp('2026-11-03'),row.ended) if pd.notna(row.ended) else pd.Timestamp('2026-11-03')
        pieces={'fund_daily':[],'fund_adj':[],'fund_share':[]};issues=[]
        cursor=start
        while cursor<=end:
            stop=min(cursor+pd.DateOffset(years=4)-pd.Timedelta(days=1),end)
            for endpoint in pieces:
                try:pieces[endpoint].append(query(endpoint,row.ts_code,cursor.strftime('%Y%m%d'),stop.strftime('%Y%m%d')))
                except RuntimeError as e:
                    issues.append(str(e))
                    if endpoint!='fund_share':raise
            cursor=stop+pd.Timedelta(days=1)
        tables={}
        for endpoint,parts in pieces.items():
            z=pd.concat([v for v in parts if not v.empty],ignore_index=True) if any(not v.empty for v in parts) else pd.DataFrame()
            if not z.empty:z=z.drop_duplicates(['ts_code','trade_date']).sort_values('trade_date')
            tables[endpoint]=z
            z.to_parquet(DEST/'raw'/f'{row.ts_code}_{endpoint}.parquet',index=False)
        daily=tables['fund_daily']
        if daily.empty:
            # Persist unavailable codes distinctly; never fabricate rows or regard them as complete.
            return {'code':row.ts_code,'rows':0,'issues':issues+['No historical daily response']}
        adj=tables['fund_adj']
        if adj.empty:
            daily['adj_factor']=np.nan;issues.append('No adjustment factors')
        else:daily=daily.merge(adj[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],how='left',validate='one_to_one')
        daily['date']=pd.to_datetime(daily.trade_date);daily['adj_close']=daily.close*daily.adj_factor
        daily['category_proxy']=row.category_proxy;daily['catalog_status']=row.status
        share=tables['fund_share']
        if not share.empty:
            share['date']=pd.to_datetime(share.trade_date)
            # Keep exact-date shares only here; no backfill of unknown historical shares.
            daily=daily.merge(share[['date','fd_share']],on='date',how='left',validate='one_to_one')
        else:daily['fd_share']=np.nan
        # vol is lots of100 shares; fund_share is ten-thousand shares, so turnover percent = vol/fd_share.
        daily['turnover_same_date_pct']=daily.vol/daily.fd_share.where(daily.fd_share.gt(0))
        daily.to_parquet(output,index=False)
        return {'code':row.ts_code,'rows':len(daily),'adj_missing':int(daily.adj_factor.isna().sum()),'share_rows':int(daily.fd_share.notna().sum()),'issues':issues}
    rows=list(selected.head(args.limit).itertuples() if args.limit else selected.itertuples());results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(fetch,row):row.ts_code for row in rows}
        for i,future in enumerate(as_completed(futures),1):
            try:results.append(future.result())
            except Exception as e:results.append({'code':futures[future],'error':str(e).replace(token,'[REDACTED]')[:240]})
            if i%10==0 or args.limit:print(f'{i}/{len(rows)}',flush=True)
    (DEST/'download_attempt.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    if not args.limit:
        frames=[]
        for row in selected.itertuples():
            path=DEST/'raw'/f'{row.ts_code}_merged.parquet'
            if path.exists():frames.append(pd.read_parquet(path))
        if frames:
            combined=pd.concat(frames,ignore_index=True).sort_values(['date','ts_code'])
            assert not combined.duplicated(['date','ts_code']).any()
            combined.to_parquet(DEST/'daily.parquet',index=False)
        print('Downloaded datasets',len(frames),'of',len(selected),flush=True)

if __name__=='__main__':main()
