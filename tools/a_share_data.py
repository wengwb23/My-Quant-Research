"""One entry for local A-share store build, status, export and incremental update."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import sys,json,hashlib,argparse,subprocess,shutil,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from a_share_store import AShareStore
STORE=ROOT/'data/a_share_store'
RAW=ROOT/'data/limitup_flow'

def atomic_json(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

def atomic_parquet(path,z):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');z.to_parquet(temp,index=False);temp.replace(path)

def build():
 STORE.mkdir(exist_ok=True);metadata_info=json.loads((ROOT/'data/a_share_foundation/metadata_latest.json').read_text(encoding='utf-8'));metadata=ROOT/metadata_info['snapshot']
 dayfiles=sorted((RAW/'daily').glob('????????.parquet'));assert dayfiles,'No daily raw files'
 bymonth={}
 for f in dayfiles:bymonth.setdefault(f.stem[:6],[]).append(f)
 old=json.loads((STORE/'latest.json').read_text(encoding='utf-8')) if (STORE/'latest.json').exists() else {};months=[];field_sources={};rebuilt=0
 generation=STORE/'generations'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');barsroot=generation/'bars';barsroot.mkdir(parents=True)
 for month,files in bymonth.items():
  inputs=[]
  for f in files:
   for p in [f,RAW/'daily_basic'/f.name,ROOT/'data/a_share_foundation/raw/adj_factor'/f.name,RAW/'stk_limit'/f.name,RAW/'moneyflow'/f.name]:
    if not p.exists():raise FileNotFoundError(f'Missing required raw input: {p}; download or repair first')
    st=p.stat();inputs.append((p.relative_to(ROOT).as_posix(),st.st_size,st.st_mtime_ns))
  signature=hashlib.sha256(json.dumps(inputs).encode()).hexdigest();relative=Path(f'year={month[:4]}/month={month[4:]}/part.parquet');target=barsroot/relative
  prior=next((r for r in old.get('months',[]) if r['month']==month),None)
  oldpart=ROOT/old['tables']['bars']/relative if old else None
  if prior and prior['source_stat_signature']==signature and oldpart.exists():
   assert hashlib.sha256(oldpart.read_bytes()).hexdigest()==prior['output_sha256'],'Existing derived partition changed'
   target.parent.mkdir(parents=True,exist_ok=True)
   try:os.link(oldpart,target)
   except OSError:shutil.copyfile(oldpart,target)
   months.append(prior);continue
  frames=[]
  for f in files:
   day=f.stem;d=pd.read_parquet(f)
   assert d.trade_date.eq(day).all() and not d.ts_code.duplicated().any()
   d=d.drop(columns=['trade_date']).assign(date=pd.Timestamp(day))
   field_sources.update({col:'daily' for col in d if col not in ['ts_code','date']})
   for name,path,prefix,rename in [
    ('basic',RAW/'daily_basic'/f.name,'',{'close':'basic_close'}),
    ('adj',ROOT/'data/a_share_foundation/raw/adj_factor'/f.name,'',{}),
    ('limit',RAW/'stk_limit'/f.name,'',{'pre_close':'limit_pre_close'}),
    ('flow',RAW/'moneyflow'/f.name,'flow_',{})]:
    s=pd.read_parquet(path);assert s.trade_date.eq(day).all() and not s.ts_code.duplicated().any()
    s=s.drop(columns=['trade_date']).rename(columns=rename)
    if prefix:s=s.rename(columns={c:prefix+c for c in s if c!='ts_code'})
    field_sources.update({col:name for col in s if col!='ts_code'})
    s['has_'+name]=True;d=d.merge(s,on='ts_code',how='left',validate='one_to_one')
    d['has_'+name]=d['has_'+name].eq(True)
   # No forward fill or implicit suspended-stock return. Keep unknowns visible.
   for col in d:
    if col not in ['ts_code','date'] and not col.startswith('has_'):d[col]=pd.to_numeric(d[col],errors='raise').astype(float)
   invalid=d[['open','high','low','close']].isna().any(axis=1)|d.close.le(0)|d.vol.lt(0)|d.amount.lt(0)|(d.high+1e-8<d[['open','close','low']].max(axis=1))|(d.low-1e-8>d[['open','close','high']].min(axis=1))
   if invalid.any():raise ValueError(f'Invalid prices at{day}; derived month not published')
   frames.append(d)
  z=pd.concat(frames,ignore_index=True).sort_values(['date','ts_code']);assert not z.duplicated(['date','ts_code']).any()
  atomic_parquet(target,z);rebuilt+=1
  info=dict(month=month,source_stat_signature=signature,rows=len(z),days=z.date.nunique(),codes=z.ts_code.nunique(),first=str(z.date.min().date()),last=str(z.date.max().date()),missing_basic=int((~z.has_basic).sum()),missing_adj=int((~z.has_adj|z.adj_factor.isna()).sum()),missing_limit=int((~z.has_limit).sum()),missing_flow=int((~z.has_flow).sum()),output_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
  months.append(info)
  if rebuilt%6==0:print('STORE_BUILD',month,'rebuilt',rebuilt,'rows',sum(r['rows'] for r in months),flush=True)
 # Count physical files. No recomputation of historic research results.
 field_inventory=[]
 for p in sorted(barsroot.glob('year=*/month=*/part.parquet')):
  for field in pq.read_schema(p):
   if field.name not in {r['field'] for r in field_inventory}:field_inventory.append(dict(field=field.name,type=str(field.type),source=field_sources.get(field.name,'availability_flag' if field.name.startswith('has_') else 'key' if field.name in ['date','ts_code'] else 'see_prior_build_dictionary')))
 old_dictionary=STORE/'field_dictionary.csv'
 if old_dictionary.exists():
  prior=pd.read_csv(old_dictionary).set_index('field').source.to_dict()
  for r in field_inventory:
   if r['source']=='see_prior_build_dictionary':r['source']=prior.get(r['field'],r['source'])
 pd.DataFrame(field_inventory).to_csv(old_dictionary,index=False)
 tables=dict(bars=barsroot.relative_to(ROOT).as_posix())
 for key,source in dict(securities=metadata/'securities.parquet',calendar=metadata/'calendar.parquet',industry=ROOT/'data/industry/membership_history.parquet',financials=ROOT/'data/constituent_financial_history_2010_20261113/financial_indicators.parquet',guidance=ROOT/'data/constituent_guidance_history_2010_20261113/issuer_guidance.parquet').items():
  target=generation/(key+'.parquet');shutil.copyfile(source,target);tables[key]=target.relative_to(ROOT).as_posix()
 for key,path in tables.items():assert (ROOT/path).exists(),f'Missing{key}'
 manifest=dict(built_at=datetime.now().astimezone().isoformat(),tables=tables,months=months,rows=sum(r['rows'] for r in months),first=min(r['first'] for r in months),last=max(r['last'] for r in months),days=sum(r['days'] for r in months),months_rebuilt=rebuilt,metadata_snapshot=metadata_info['date'],fundamental_cutoff='2026-11-13',
  limitations=['Core bars all receivedAshare records2020+, not fullmarket2010+.','Security master is current snapshot; listing dates do not recover old names/oldSTstatus.','Industry and financial sources are archived proxies and may be revised.','Adjusted price factors do not replace a cash dividend ledger or guarantee original historical vintages.','Incremental source signature hashes file path/size/mtime; output content hasSHA256.','Store publishes current derived partitions; archive raw inputs externally to reproduce historic vendor revisions.'],
  units={'OHLC':'CNY/share','vol':'100share lots','amount':'1000CNY','daily_basic shares':'10000shares','total_mv/circ_mv':'10000CNY','turnover_rate':'percent','flow amounts':'10000CNY; see source schema','adj_factor':'vendor cumulative factor, dimensionless'})
 atomic_json(generation/'manifest.json',manifest);atomic_json(STORE/'latest.json',manifest);pd.DataFrame(months).to_csv(STORE/'coverage_monthly.csv',index=False)
 print('STORE_READY',manifest['rows'],manifest['days'],manifest['first'],manifest['last'],'rebuilt',rebuilt,flush=True)
 return manifest

def main():
 parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
 sub.add_parser('build');sub.add_parser('status')
 up=sub.add_parser('update');up.add_argument('--end');up.add_argument('--start',default='20200101')
 exp=sub.add_parser('export');exp.add_argument('--codes',nargs='+');exp.add_argument('--start');exp.add_argument('--end');exp.add_argument('--output',required=True)
 args=parser.parse_args()
 if args.action=='build':build()
 elif args.action=='status':
  m=AShareStore().manifest();print(json.dumps({k:v for k,v in m.items() if k!='months'},ensure_ascii=False,indent=2))
 elif args.action=='update':
  now=datetime.now(timezone(timedelta(hours=8)));cutoff=now.date() if now.hour>=16 else now.date()-timedelta(days=1)
  end=pd.Timestamp(args.end).strftime('%Y%m%d') if args.end else cutoff.strftime('%Y%m%d')
  if pd.Timestamp(end).date()>now.date():raise ValueError('Future cutoff not allowed')
  if (STORE/'latest.json').exists() and pd.Timestamp(args.start)>pd.Timestamp(AShareStore().manifest()['first']):raise ValueError('Do not narrow established history start during update')
  # Update only authorized core daily data; no background scheduler or broker action.
  for script in ['download_limitup_history.py','download_a_share_foundation.py']:
   subprocess.run([sys.executable,str(ROOT/'run.py'),script,'--start',args.start,'--end',end,'--workers','3'],cwd=ROOT,check=True)
  build()
 else:
  target=Path(args.output).resolve()
  if not target.is_relative_to(ROOT):raise ValueError('Export must stay within project workspace')
  z=AShareStore().bars(args.codes,args.start,args.end);target.parent.mkdir(parents=True,exist_ok=True)
  if target.suffix=='.parquet':z.to_parquet(target,index=False)
  elif target.suffix=='.csv':z.to_csv(target,index=False,encoding='utf-8-sig')
  else:raise ValueError('Choose .parquet or .csv')
  print('EXPORTED',len(z),str(target))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
