"""Long-range resumable download; preserve original45-session research manifest."""
from pathlib import Path
import sys,json,time,re,threading,argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
import requests
from download_etf_full_history import Client

STORE=ROOT/'data/limitup_flow'
CAP={'daily':6000,'stk_limit':5800,'daily_basic':6000,'top_list':10000,'top_inst':10000,'moneyflow':6000}
KEYS=['trade_date','ts_code']

def atomic(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

class Download:
    def __init__(self):
        self.token=Client().token;self.local=threading.local();self.lock=threading.Lock()
        self.last={};self.interval={api:.4 for api in CAP};self.disabled={};self.rate_events=[]
    def query(self,api,day):
        if not hasattr(self.local,'session'):
            self.local.session=requests.Session();self.local.session.trust_env=False
        for attempt in range(5):
            if api in self.disabled:raise RuntimeError(self.disabled[api])
            with self.lock:
                delay=max(0,self.last.get(api,0)+self.interval[api]-time.monotonic())
                self.last[api]=time.monotonic()+delay
            if delay:time.sleep(delay)
            try:
                response=self.local.session.post('https://api.tushare.pro',json=dict(api_name=api,token=self.token,params=dict(trade_date=day),fields=''),timeout=35)
                response.raise_for_status();payload=response.json()
                if payload.get('code')!=0:
                    msg=str(payload.get('msg','API error')).replace(self.token,'[REDACTED]')[:250]
                    if any(v in msg for v in ['权限','积分','次/天','次/小时','每天','每日','每小时']):
                        with self.lock:self.disabled[api]=msg
                        raise RuntimeError(msg)
                    if '频率' in msg or '最多访问' in msg or '次/分钟' in msg:
                        match=re.search(r'(\d+)\s*次/分钟|每分钟[^\d]*(\d+)',msg)
                        with self.lock:
                            if match:
                                number=int(next(v for v in match.groups() if v));self.interval[api]=max(self.interval[api],60/max(1,number)+.1)
                            else:self.interval[api]=max(self.interval[api]*2,1.25)
                            self.rate_events.append(dict(api=api,message=msg,interval=self.interval[api]))
                        time.sleep(62);continue
                    raise RuntimeError(msg)
                data=payload['data'];return pd.DataFrame(data['items'],columns=data['fields'])
            except Exception as exc:
                if api in self.disabled or attempt==4:raise RuntimeError(str(exc).replace(self.token,'[REDACTED]')[:250]) from None
                time.sleep(min(10,2**attempt))
        raise RuntimeError('Rate retries exhausted; cache retained')

def validate(z,api,day):
    if len(z)>=CAP[api]:raise ValueError('Row cap reached; not certified complete')
    if api in ['daily','stk_limit','daily_basic','moneyflow'] and z.empty:raise ValueError('Mandatory response empty')
    if len(z):
        if not set(KEYS).issubset(z):raise ValueError('Key columns missing')
        if not z.trade_date.eq(day).all():raise ValueError('Wrong response date')
        if api not in ['top_list','top_inst'] and z.ts_code.duplicated().any():raise ValueError('Duplicate stock/date')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--start',default='20200101');ap.add_argument('--end',default='20261112');ap.add_argument('--workers',type=int,default=10);args=ap.parse_args()
    STORE.mkdir(exist_ok=True);calendar=STORE/'historical_calendar';calendar.mkdir(exist_ok=True)
    c=Client();parts=[]
    for year in range(int(args.start[:4]),int(args.end[:4])+1):
        a=max(args.start,f'{year}0101');b=min(args.end,f'{year}1231');path=calendar/f'{a}_{b}.parquet'
        z=pd.read_parquet(path) if path.exists() else c.query('trade_cal',exchange='SSE',start_date=a,end_date=b)
        assert len(z)<=366 and not z.cal_date.duplicated().any();assert z.cal_date.between(a,b).all()
        if not path.exists():z.to_parquet(path,index=False)
        parts.append(z)
    dates=sorted(pd.concat(parts,ignore_index=True).query('is_open==1').cal_date.unique())
    assert dates and dates[-1]<=args.end
    downloader=Download();results=[];started=datetime.now().astimezone().isoformat()
    # Descending years supply recent data first; cache is shared with the45-session study.
    jobs=[(api,day) for day in reversed(dates) for api in CAP]
    def worker(job):
        api,day=job;path=STORE/api/f'{day}.parquet';path.parent.mkdir(exist_ok=True)
        try:
            cached=path.exists()
            if cached:z=pd.read_parquet(path)
            else:
                if api in downloader.disabled:return dict(api=api,date=day,status='blocked',error=downloader.disabled[api])
                z=downloader.query(api,day)
            validate(z,api,day)
            if not cached:
                tmp=path.with_suffix('.parquet.tmp');z.to_parquet(tmp,index=False);tmp.replace(path)
            return dict(api=api,date=day,status='complete',rows=len(z),bytes=path.stat().st_size,cached=cached)
        except Exception as exc:return dict(api=api,date=day,status='error',error=str(exc).replace(downloader.token,'[REDACTED]')[:250])
    def checkpoint(final=False):
        frame=pd.DataFrame(results);good=frame[frame.status.eq('complete')]
        years={}
        for year in sorted({d[:4] for d in dates}):
            per={}
            expected=[d for d in dates if d.startswith(year)]
            for api in CAP:
                g=good[good.api.eq(api)&good.date.str.startswith(year)]
                per[api]=dict(days=len(g),expected_days=len(expected),rows=int(g.rows.sum()) if len(g) else 0)
            years[year]=per
        manifest=dict(start=dates[0],end=dates[-1],started=started,updated=datetime.now().astimezone().isoformat(),finished=final,dates=dates,requested=len(jobs),processed=len(results),complete=len(good),years=years,
            disabled=downloader.disabled,rate_events=downloader.rate_events,results=results,
            notes=['Original manifest.json and45-session study remain unchanged.','Current industry metadata is not historical PIT classification.','Moneyflow uses vendor order-size/active-trade classification, not investor identity.','Complete=validated under documented row cap, valid date and unique keys where appropriate; not independent vendor coverage certification.'])
        atomic(STORE/'history_manifest.json',manifest)
        return manifest
    print('TARGET',dates[0],dates[-1],len(dates),'sessions',len(jobs),'requests',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,job) for job in jobs]):
            results.append(future.result())
            if len(results)%100==0:
                m=checkpoint();print('PROGRESS',m['processed'],m['requested'],'complete',m['complete'],'disabled',list(downloader.disabled),flush=True)
    m=checkpoint(True);print('FINAL',m['complete'],m['requested'],flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
