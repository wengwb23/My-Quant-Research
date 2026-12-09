"""Track S003's original volume trigger against buying the same leader every cash month."""
import argparse
from datetime import datetime, time, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd
from tushare.pro.client import DataApi

PROJECT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PROJECT),str(PROJECT/'src')]

from etf_dividend_paper import QUOTE_COLUMNS, evaluate_month, load_dividends
from etf_dividend_shadow import PROXIES, exposure, publish_snapshot, read_snapshot
from research_current_gold_defense import ROOT


OUTPUT=ROOT/'research/results/research_s003_cash_month_forward_results'
STORE=ROOT/'data/etf_full_history_2010'
UPDATES=ROOT/'data/etf_daily_updates'
ORIGINAL='原放量择时'
CONTROL='每个现金月买龙头'
TOP_TWO='仅成交额前两名触发'
TOP_OUTPUT=OUTPUT.parent/'research_s003_top2_forward_results'
CHINA=timezone(timedelta(hours=8))
PROTOCOL={
    'version':1,
    'rules':{ORIGINAL:'原信号快照的 V1-B',CONTROL:'S002 现金时，取当时合格的近20日均成交额第一指数代表'},
    'fill':'月初首个交易日收盘；原周度残差双弱则下一交易日收盘退出；否则次月首日收盘结算',
    'laboratory':'每月分别以10000、100000元现金起步；佣金每边万五最低5元，100份整手，印花税零',
    'primary':'只在两轨计划不同的月份识别放量择时增量',
}


def latest_calendar(api, now, start):
    history=pd.read_parquet(STORE/'trade_calendar.parquet')
    start=max(start-pd.Timedelta(days=45),pd.Timestamp('2026-11-01'))
    end=pd.Timestamp(now.date())+pd.Timedelta(days=45)
    recent=api.query('trade_cal',exchange='SSE',start_date=start.strftime('%Y%m%d'),end_date=end.strftime('%Y%m%d'))
    days=pd.DatetimeIndex(pd.to_datetime(recent.cal_date,format='%Y%m%d'))
    if not days.is_unique or not days.sort_values().equals(pd.date_range(start,end)):
        raise ValueError('交易日历缺失或重复')
    both=pd.concat([history,recent],ignore_index=True).drop_duplicates('cal_date',keep='last')
    opens=pd.DatetimeIndex(pd.to_datetime(both.loc[both.is_open.astype(int).eq(1),'cal_date'],format='%Y%m%d')).sort_values()
    eligible=opens[opens<=pd.Timestamp(now.date()-timedelta(days=int(now.time()<time(15))))]
    return opens,eligible[-1]


def official_day(api, day, required):
    stamp=day.strftime('%Y%m%d')
    parts=[]
    for endpoint, fields in [('fund_daily',['ts_code','trade_date','close','vol']),
                             ('fund_adj',['ts_code','trade_date','adj_factor'])]:
        raw=api.query(endpoint,trade_date=stamp,fields=','.join(fields))
        if raw.empty:
            return None
        found=raw[raw.ts_code.isin(required)]
        if not found.trade_date.astype(str).eq(stamp).all() or found.ts_code.duplicated().any():
            raise ValueError(f'{stamp} 行情日期或标的有重复')
        if set(found.ts_code)!=required:
            return None
        parts.append(found)
    result=parts[0].merge(parts[1],on=['ts_code','trade_date'],validate='one_to_one')
    if not (result.close.gt(0)&result.adj_factor.gt(0)&result.vol.gt(0)).all():
        return None
    result['date']=day
    result['adj_close']=result.close*result.adj_factor
    return result[QUOTE_COLUMNS]


def quotes_through(api, calendar, latest, signal, entry, required):
    history=[STORE/'daily'/f'{code}.parquet' for code in sorted(required)]
    for folder in ('expanded_cash','dividend_shadow_quotes','dividend_product_research'):
        history.extend(sorted((UPDATES/folder).glob('*.parquet')))
    history.extend(sorted(UPDATES.glob('*_prices.parquet')))
    history.extend(sorted((OUTPUT/'行情').glob('*.parquet')))
    frames=[]
    for path in history:
        if path.is_file():
            q=pd.read_parquet(path,columns=QUOTE_COLUMNS)
            frames.append(q[q.ts_code.isin(required)&q.date.le(latest)])
    combined=pd.concat(frames,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    calendar=(calendar[calendar<=signal][-253:]).union(calendar[(calendar>=entry)&(calendar<=latest)])
    # Exposure estimation tolerates historical suspensions. Execution and recent missing sessions are verified.
    archive_end=pd.Timestamp('2026-11-13')
    through=latest
    for day in calendar[calendar>archive_end]:
        q=combined[combined.date.eq(day)]
        present=set(q.loc[q.close.gt(0)&q.adj_factor.gt(0),'ts_code'])
        if required<=present:
            continue
        fresh=official_day(api,day,required)
        if fresh is None:
            if day==latest and day>=entry:
                through=calendar[calendar<day][-1]
                break
            if day<signal:
                # The frozen ranked pool guarantees the 61 relevant closes. Older
                # gaps are treated as missing by the existing exposure regression.
                continue
            raise ValueError(f'{day.date()} 缺少可核验的共同报价')
        combined=pd.concat([combined,fresh],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
        path=OUTPUT/'行情'/f'{day:%Y%m%d}_{"_".join(sorted(required))}.parquet'
        tmp=path.with_suffix('.tmp')
        fresh.to_parquet(tmp,index=False)
        tmp.replace(path)
    return combined[combined.date.le(through)].sort_values('date'),through


def current_distributions(api, quotes, code, entry, dividends):
    factors=quotes.loc[quotes.ts_code.eq(code)].set_index('date').adj_factor.sort_index()
    changed=factors.diff().abs().gt(1e-9)&(factors.index>entry)
    missing=set(factors.index[changed])-set(dividends.loc[dividends.ts_code.eq(code),'ex'])
    if not missing:
        return dividends
    query=api.query('fund_div',ts_code=code,fields='ts_code,ex_date,pay_date,div_cash')
    query=query[query.ts_code.eq(code)].copy()
    for field,raw in [('ex','ex_date'),('pay','pay_date')]:
        query[field]=pd.to_datetime(query[raw],format='%Y%m%d',errors='coerce')
    extra=query.loc[query.ex.isin(missing),['ts_code','ex','pay','div_cash']].dropna().drop_duplicates()
    if set(extra.ex)!=missing or extra.ex.duplicated().any() or not extra.div_cash.gt(0).all():
        raise ValueError(f'{code} 存在待核对的公司行动，暂停更新该月账本')
    return pd.concat([dividends,extra],ignore_index=True)


def historical_replay():
    from research_s003_product_attribution import market_inputs

    panel,_,calendar,latest,adjusted,audit=market_inputs()
    calendar=calendar.union(adjusted.index).sort_values()
    dividends=load_dividends(ROOT)
    records=[]
    for signal,event in audit[~audit.original].iterrows():
        entry=calendar[calendar.get_loc(signal)+1]
        stop=next(day for day in calendar if day.to_period('M')>entry.to_period('M'))
        if stop>latest:
            continue
        leader=event.leader
        control=dict(code=leader,**exposure(adjusted.loc[:signal].tail(253),leader))
        month={'planned_entry':str(entry.date()),'tracks':{'时机对照':{ORIGINAL:'CASH',CONTROL:control}}}
        dates=calendar[(calendar>=entry-pd.Timedelta(days=100))&(calendar<=stop)]
        quotes=panel.loc[panel.date.isin(dates)&panel.ts_code.isin({leader,*PROXIES}),QUOTE_COLUMNS]
        result=evaluate_month(month,quotes,calendar,stop,dividends)
        for r in result['accounts']:
            if r['track']==CONTROL:
                records.append(dict(signal=signal,entry=entry,stop=stop,capital=r['capital'],code=leader,
                                    final=r['final'],net_return=r['net_return'],
                                    commission=sum(x['commission'] for x in r['trades']),
                                    sold=r['trades'][-1]['date'] if r['trades'] else None))
    out=pd.DataFrame(records)
    out.to_csv(OUTPUT/'历史分歧月独立复核.csv',index=False,encoding='utf-8-sig')
    print(out.to_string(index=False))


def top_two_signal(ranked):
    """Use the same archived benchmark representatives and inclusive ratio band."""
    candidates=[{'code':r['code'],'ratio':r['vol_ratio'],
                 'accepted':r['vol_ratio'] is not None and 1.2<=r['vol_ratio']<=2.0}
                for r in ranked[:2]]
    hits=[r['accepted'] for r in candidates]
    first=hits[0]
    second=len(hits)>1 and hits[1]
    source=('两只均达标' if first and second else '仅第一名达标' if first else
            '仅第二名达标' if second else '前两名均未达标')
    return candidates,source,first or second


def publish_event_evidence(paired, out):
    """Keep paper replays visible while counting only completed forward events."""
    columns = ['signal', 'latest', 'capital', 'closed', 'prospective']
    records = []
    definitions = [
        ('仅后排达标：空仓对原轨', paired.differs_from_original, '前两名减原轨'),
        ('仅第二名达标：买入对空仓', paired.second_only, '第二名独立增量'),
    ]
    for label, mask, metric in definitions:
        events = paired.loc[mask, columns + [metric]].rename(columns={metric: 'net_difference'})
        events = events.assign(event=label, eligible=events.closed & events.prospective)
        records.append(events)
    events = pd.concat(records, ignore_index=True)
    events.to_csv(out/'两类分歧事件.csv', index=False, encoding='utf-8-sig')
    rows = []
    for event, _, _ in definitions:
        for capital in sorted(paired.capital.unique()):
            group = events.loc[(events.event == event) & (events.capital == capital)]
            qualified = group.loc[group.eligible, 'net_difference']
            rows.append(dict(event=event, capital=capital, observed=len(group),
                             eligible=len(qualified), wins=int(qualified.gt(0).sum()),
                             losses=int(qualified.lt(0).sum()),
                             cumulative_pp=100 * qualified.sum(min_count=1),
                             average_pp=100 * qualified.mean()))
    pd.DataFrame(rows).to_csv(out/'两类前向证据汇总.csv', index=False, encoding='utf-8-sig')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical',action='store_true',help='Offline replay of completed divergent months')
    parser.add_argument('--top-two',action='store_true',help='Register and run the separate three-track study')
    args=parser.parse_args()
    if args.historical and args.top_two:
        parser.error('--historical and --top-two are mutually exclusive')
    if args.historical:
        OUTPUT.mkdir(exist_ok=True)
        historical_replay()
        return
    out=TOP_OUTPUT if args.top_two else OUTPUT
    out.mkdir(exist_ok=True)
    (out/'冻结对照').mkdir(exist_ok=True)
    (OUTPUT/'行情').mkdir(exist_ok=True)
    now=datetime.now(CHINA)
    protocol=PROTOCOL if not args.top_two else {**PROTOCOL,'version':2,'rules':{
        **PROTOCOL['rules'],TOP_TWO:'近20日均成交额前两名去重代表中至少一只5日/60日成交额比在[1.2,2.0]时买龙头'},
        'primary':'仅已完成的前向分歧月纳入各配对；单列仅第二名达标的月份，与龙头自身达标分开观察'}
    plan_path=out/'对照规则.json'
    publish_snapshot(plan_path,dict(rule=protocol,registered_at=now.isoformat()))
    plan=read_snapshot(plan_path)
    if plan['rule']!=protocol:
        raise ValueError('冻结规则与当前脚本不一致')
    source_dir=ROOT/'etf_daily_output/dividend_shadow'
    paths=sorted(source_dir.glob('[0-9]'*8+'.json'))
    if not paths:
        raise ValueError('暂无可核验的红利原始快照')
    token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    api=DataApi(token,timeout=20)
    calendar,latest=latest_calendar(api,now,pd.Timestamp(paths[-1].stem))
    dividends=load_dividends(ROOT)
    book,portfolio,daily,signals=[],[],[],[]
    for path in paths:
        snap=read_snapshot(path)
        signal,entry=map(pd.Timestamp,[snap['signal_date'],snap['planned_entry']])
        if snap['regime']!='cash':
            continue
        stop=next(day for day in calendar if day.to_period('M')>entry.to_period('M'))
        rows=sorted((row for row in snap['pool'] if row['eligible'] and row['representative']),
                    key=lambda row:(-row['amount20'],row['code']))
        leader=rows[0]
        original=snap['tracks']['V1']['B']
        if original!='CASH' and original['code']!=leader['code']:
            raise ValueError('原轨与同规则流动性排序不一致')
        need={leader['code'],*PROXIES}
        quotes,through=quotes_through(api,calendar,min(latest,stop),signal,entry,need)
        output=out/'冻结对照'/path.name
        source_hash=json.loads(path.read_text(encoding='utf8'))['sha256']
        rule_hash=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        if output.exists():
            saved=read_snapshot(output)
            if (saved['source_hash'],saved['rule_hash'])!=(source_hash,rule_hash):
                raise ValueError('冻结输入有变动，保留原始记录并中止')
            control=saved['control']
        elif original=='CASH':
            date_window=calendar[calendar<=signal][-253:]
            known=quotes[quotes.date.le(signal)].pivot(index='date',columns='ts_code',values='adj_close')
            control=dict(code=leader['code'],**exposure(known.reindex(date_window),leader['code']))
        else:
            control=original
        deadline=datetime.combine(entry.date(),time(9,30),CHINA)
        body=dict(source_hash=source_hash,rule_hash=rule_hash,
                  signal_date=snap['signal_date'],planned_entry=snap['planned_entry'],
                  source_recorded=snap['recorded_at'],research_registered=plan['registered_at'],
                  prospective=(datetime.fromisoformat(plan['registered_at'])<deadline and
                               datetime.fromisoformat(snap['recorded_at'])<deadline),
                  recorded_at=now.isoformat(),breadth=snap['breadth'],original=original,
                  control=control,signal_levels=len(rows),different=original=='CASH')
        tracks={ORIGINAL:original,CONTROL:control}
        key_fields=['source_hash','rule_hash','control','original']
        details={}
        if args.top_two:
            candidates,source,trigger=top_two_signal(rows)
            if trigger and original=='CASH':
                raise ValueError('前两名触发与原全池档案冲突')
            selected=control if trigger else 'CASH'
            tracks[TOP_TWO]=selected
            details=dict(signal_source=source,top_two_code=leader['code'] if trigger else 'CASH',
                         differs_from_original=trigger!=(original!='CASH'),differs_from_control=not trigger,
                         second_only=source=='仅第二名达标')
            body.update(details,candidates=candidates)
            key_fields+=['candidates','signal_source','top_two_code']
        publish_snapshot(output,body)
        saved=read_snapshot(output)
        if any(saved[key]!=body[key] for key in key_fields):
            raise ValueError('冻结输入有变动，保留原始记录并中止')
        signals.append({key:value for key,value in saved.items() if key not in ['original','control','candidates']}|
                       {'original':original if original=='CASH' else original['code'],'control':control['code']}|
                       ({f'candidate_{i}_{key}':value for i,item in enumerate(saved['candidates'],1)
                         for key,value in item.items()} if args.top_two else {}))
        month={**snap,'tracks':{'时机对照':tracks}}
        distributions=current_distributions(api,quotes,leader['code'],entry,dividends)
        result=evaluate_month(month,quotes,calendar,through,distributions)
        for leg in result.get('accounts',[]):
            summary={k:v for k,v in leg.items() if k not in ['trades','nav']}
            summary.update(signal=snap['signal_date'],latest=result['date'],closed=result['closed'],
                           prospective=saved['prospective'],different=saved['different'])
            summary.update(details)
            book.append(summary)
            daily.extend(dict(signal=snap['signal_date'],track=leg['track'],capital=leg['capital'],**r)
                         for r in leg['nav'])
            portfolio.extend(dict(signal=snap['signal_date'],track=leg['track'],capital=leg['capital'],**r)
                             for r in leg['trades'])
    pd.DataFrame(signals).to_csv(out/'配对信号登记.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(book).to_csv(out/'模拟账户.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(daily).to_csv(out/'模拟逐日净值.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(portfolio).to_csv(out/'模拟成交.csv',index=False,encoding='utf-8-sig')
    if book:
        accounts=pd.DataFrame(book)
        paired=accounts.pivot(index=['signal','latest','capital','closed','prospective','different'],
                         columns='track',values='net_return').reset_index()
        paired['原轨减对照']=paired[ORIGINAL]-paired[CONTROL]
        if args.top_two:
            paired=paired.merge(accounts[['signal','signal_source','differs_from_original','differs_from_control',
                                          'second_only']].drop_duplicates(),on='signal',validate='many_to_one')
            paired['前两名减原轨']=paired[TOP_TWO]-paired[ORIGINAL]
            paired['前两名减对照']=paired[TOP_TWO]-paired[CONTROL]
            # In a monthly cash-start account, disabling a second-only entry leaves cash at par.
            paired['第二名独立增量']=paired[TOP_TWO].where(paired.second_only,0.)
            qualified=paired.closed&paired.prospective
            paired['计入前两名对原轨']=qualified&paired.differs_from_original
            paired['计入前两名对每月买']=qualified&paired.differs_from_control
            paired['计入第二名增量']=qualified&paired.second_only
            publish_event_evidence(paired, out)
        paired.to_csv(out/'月度净收益差.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(book).to_string(index=False))


if __name__=='__main__':
    main()
