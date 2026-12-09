"""Freeze paired S003 trigger-only industry choices and audit two influential switches."""
import json
from datetime import datetime,time
from functools import partial
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

import research_s003_weak_style_mechanism as m
from etf_dividend_shadow import CHINA, exposure, publish_snapshot, read_snapshot
from etf_dividend_paper import evaluate_month, load_dividends, QUOTE_COLUMNS


FORWARD=m.OUT/'同触发前向'
RULE={'name':'S003 同触发行业选品','parent':'S003 V1-B','weights':'past month index snapshots, max 70 days',
      'score':'four industry active weights times independent peer 20-session excess returns',
      'sectors':m.SECTORS,'codes':m.ETF,'minimum_peers':5,
      'choice':'higher score, SH on tie; otherwise original if data or eligibility unavailable',
      'entry':'original monthly execution close','exit':'same residual double-weak on each product',
      'capital':[10000,100000]}
STRESS_DATES=(pd.Timestamp('2021-04-30'),pd.Timestamp('2021-08-31'))


def inputs():
    store,base,gold,calendar,latest=m.load_data()
    panel,original,_,_,_=m.build_pair(store,base,latest)
    calendar=calendar.union(pd.DatetimeIndex(base.date.unique())).sort_values()
    return panel,original,gold,calendar,latest


def stress():
    panel,original,gold,calendar,latest=inputs()
    by_date=pd.read_csv(m.OUT/'现金月事前信号与事后差异.csv',parse_dates=['signal']).query(
        'status=="ok"').set_index('signal').to_dict('index')
    saved={day:by_date.pop(day) for day in STRESS_DATES}
    assert all(r['trigger'] and r['leader']==m.ETF['SH'] and r['score_gap']>0 for r in saved.values())
    adj=panel[panel.ts_code.isin(set(m.ETF.values())|set(m.PROXIES))].pivot(
        index='date',columns='ts_code',values='adj_close')
    beta={(d,k):dict(code=c,target_weight=1.,**exposure(adj.loc[:d].tail(253),c))
          for d in by_date for k,c in m.ETF.items()}
    model=partial(m.allocate,rule='fit_trigger_only',original=original,by_date=by_date,beta=beta,book={})
    results,signals=[],{}
    start=pd.Timestamp('2020-01-01')
    for bps in (0,15):
        for capital in (10000,100000):
            path=m.OUT/'ledgers'/f'同触发两贡献月换回龙头_{capital}_{bps}'
            stats=m.ensure(panel,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                           signals=signals,research_output=path,target_transform=model,slippage_bps=bps)
            h=pd.read_parquet(path/'holdings.parquet')
            assert h[h.signal.isin(STRESS_DATES)].sort_values('signal').code.tolist()==[m.ETF['SH']]*2
            row,_=m.performance_files('2020起',start,capital,'原触发两大贡献月换回龙头',1,stats,path)
            results.append(dict(row,bps=bps,source=str(path.relative_to(m.ROOT))))
            m.save(results,'同触发两大贡献月重算.csv')
            print(capital,bps,stats['net_return'],flush=True)


def monitor():
    FORWARD.mkdir(exist_ok=True)
    now=datetime.now(CHINA)
    registration=FORWARD/'规则登记.json'
    if not registration.exists():
        publish_snapshot(registration,{'rule':RULE,'registered_at':now.isoformat()})
    registered=read_snapshot(registration)
    if registered['rule']!=RULE:
        raise ValueError('Registered forward policy differs')
    locked=FORWARD/'冻结信号'
    locked.mkdir(exist_ok=True)
    source=m.ROOT/'etf_daily_output/dividend_shadow'
    parts=None
    past=pd.Timestamp(registered['registered_at'])
    for f in sorted(source.glob('[0-9]'*8+'.json')):
        s=read_snapshot(f)
        close=pd.Timestamp(f'{s["signal_date"]} 15:00',tz=CHINA)
        deadline=pd.Timestamp(datetime.combine(pd.Timestamp(s['planned_entry']).date(),time(9,15)),tz=CHINA)
        now=pd.Timestamp(datetime.now(CHINA))
        if (locked/f.name).exists() or not max(close,past)<=now<deadline:
            continue
        if not close<=pd.Timestamp(s['recorded_at'])<deadline:
            continue
        original=s['tracks'].get('V1',{}).get('B') if s['regime']=='cash' else None
        chosen=original
        row=None
        status='no_s003_trigger'
        if original is not None:
            parts=parts or inputs()
            panel,_,_,cal,latest=parts
            eligible={r['code'] for r in s['pool'] if r['eligible']}
            stamp=pd.Timestamp(s['signal_date'])
            status='insufficient_independent_quotes_or_eligibility'
            if stamp<=latest and set(m.ETF.values())<=eligible:
                hist=pd.DataFrame([dict(original=True,leader=original['code'],benchmarks=len(eligible))],
                                  index=pd.DatetimeIndex([stamp],name='signal'))
                # Cut off data at the signal close before constructing the snapshot.
                result,adj,_=m.diagnostics(panel[panel.date.le(stamp)],cal,stamp,hist,output=False)
                if result.iloc[0].status=='ok' and original['code'] in m.ETF.values():
                    row=result[['score_sh','score_lv','score_gap']].iloc[0].to_dict()
                    code=m.ETF['LV'] if row['score_gap']>0 else m.ETF['SH']
                    chosen=dict(code=code,**exposure(adj.tail(253),code))
                    status='paired_signal'
        now=pd.Timestamp(datetime.now(CHINA))
        if now<deadline:
            publish_snapshot(locked/f.name,dict(signal_date=s['signal_date'],planned_entry=s['planned_entry'],
                recorded_at=now.isoformat(),parent_recorded_at=s['recorded_at'],scores=row,status=status,
                tracks={'comparison':{'original':original or 'CASH','industry':chosen or 'CASH'}}))
    decisions=[]
    for f in sorted(locked.glob('*.json')):
        rec=read_snapshot(f)
        t=rec['tracks']['comparison']
        codes=[x['code'] if isinstance(x,dict) else x for x in t.values()]
        row=dict(signal=rec['signal_date'],entry=rec['planned_entry'],status=rec['status'],
                 original=codes[0],industry=codes[1],different=codes[0]!=codes[1],settled=False)
        if row['different']:
            parts=parts or inputs()
            panel,_,_,cal,latest=parts
            quotes=panel[panel.ts_code.isin(set(codes)|set(m.PROXIES))][QUOTE_COLUMNS]
            try:
                r=evaluate_month(rec,quotes,cal,latest,load_dividends(m.ROOT))
                row['settled']=r.get('closed',False)
                for a in r.get('accounts',[]):
                    row[f'{a["track"]}_{a["capital"]}']=a['net_return']
            except (ValueError,KeyError,StopIteration) as exc:
                row['pending_quotes']=str(exc)
        decisions.append(row)
    rows=pd.DataFrame(decisions,columns=None if decisions else
                      ['signal','entry','status','original','industry','different','settled'])
    rows.to_csv(FORWARD/'双轨跟踪.csv',index=False,encoding='utf-8-sig')
    result=dict(registered_at=registered['registered_at'],frozen=len(rows),
                disagreements=int(rows.different.sum()),settled_disagreements=int((rows.different&rows.settled).sum()))
    (FORWARD/'状态.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(result)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        if '--stress' in sys.argv:
            stress()
        else:
            monitor()
