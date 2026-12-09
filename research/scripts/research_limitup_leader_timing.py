"""Check opening repricing, first/consecutive limits and seasoned leaders."""
from pathlib import Path
from collections import Counter,deque
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_flow import classify,a_share
from research_limitup_flow_history import read_members
from research_limitup_leaders import inference,BASE,OUT,STORE

def main():
    panel=pd.read_parquet(BASE/'sector_peer_panel.parquet');panel=panel[panel.date.dt.year.ge(2022)&panel.band.eq('10%')].copy()
    ref=pd.read_parquet(OUT/'cohort_components.parquet');byday={d:g for d,g in panel.groupby('date')}
    dates=pd.DatetimeIndex(pd.to_datetime(json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))['dates']))
    begin=np.searchsorted(dates,np.datetime64('2022-01-01'));dates=dates[max(0,begin-20):]
    members=read_members();history=deque();count=Counter();prev_up=set();prev_eligible=set();prev_cap=pd.Series(dtype=float);pending=[];records=[]
    for t,day in enumerate(dates):
        q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet').set_index('ts_code');keep=[]
        for state in pending:
            state['age']+=1;p=q.reindex(state['codes']);ratio=p.close/p.open if state['age']==1 else p.close/p.pre_close
            ratio=ratio.where(np.isfinite(ratio)&ratio.gt(0));state['growth']*=ratio.to_numpy()
            if state['age']==1:
                state['gap']=(p.open/p.pre_close-1).to_numpy();state['intraday']=(p.close/p.open-1).to_numpy()
                state['full']=(p.close/p.pre_close).to_numpy()
            else:state['full']*=(p.close/p.pre_close).to_numpy()
            if state['age']==5:
                for lo,hi,row in state['groups']:
                    future=state['growth'][lo:hi]-1;gap=state['gap'][lo:hi];full=state['full'][lo:hi]-1
                    valid=np.isfinite(future);assert np.allclose((1+gap[valid])*(1+future[valid])-1,full[valid],atol=1e-12)
                    mean=future[valid].mean() if valid.any() else np.nan
                    assert np.isclose(mean,ref.at[row,'leader_next5'],equal_nan=True,atol=1e-12)
                    seasoned=state['seasoned'][lo:hi];first=state['first'][lo:hi];continued=state['continued'][lo:hi]
                    for kind,mask in [('all',np.ones(len(future),dtype=bool)),('seasoned',seasoned),('first_seasoned',seasoned&first),('continued_seasoned',seasoned&continued)]:
                        good=mask&valid
                        if not good.any():continue
                        records.append(dict(row=int(row),kind=kind,count=int(mask.sum()),coverage=good.sum()/mask.sum(),
                            gap=float(gap[good].mean()),intraday=float(state['intraday'][lo:hi][good].mean()),
                            open5=float(future[good].mean()),full5=float(full[good].mean())))
            else:keep.append(state)
        pending=keep
        d=q.reset_index();d=d[a_share(d.ts_code)]
        z=classify(d.merge(pd.read_parquet(STORE/'stk_limit'/f'{day:%Y%m%d}.parquet'),on=['trade_date','ts_code'],validate='one_to_one',how='left')).set_index('ts_code')
        if day in byday:
            m=members[members.start.lt(day)&(members.end.isna()|members.end.gt(day))].copy();n=m.groupby('ts_code').l1_code.nunique();m=m[~m.ts_code.isin(n[n.gt(1)].index)].sort_values('start').drop_duplicates('ts_code',keep='last').set_index('ts_code')
            z['sector']=z.index.map(m.l1_code);leaders=z[z.close_up&z.limit_band.eq('10%')]
            codes=[];groups=[]
            for row,r in byday[day].iterrows():
                c=leaders.index[leaders.sector.eq(r.sector)].tolist();assert len(c)==r.up
                if c:lo=len(codes);codes+=c;groups.append((lo,len(codes),row))
            if codes:
                mature=np.array([count[c]==20 and prev_cap.get(c,0)>0 for c in codes])
                pending.append(dict(codes=codes,groups=groups,age=0,growth=np.ones(len(codes)),seasoned=mature,
                    first=np.array([c in prev_eligible and c not in prev_up for c in codes]),continued=np.array([c in prev_up for c in codes])))
        valid=q.index[(q.close/q.pre_close).replace([np.inf,-np.inf],np.nan).gt(0)].tolist()
        history.append(valid);count.update(valid)
        if len(history)>20:count.subtract(history.popleft())
        prev_up=set(z.index[z.close_up]);prev_eligible=set(z.index[z.limit_eligible])
        prev_cap=pd.read_parquet(STORE/'daily_basic'/f'{day:%Y%m%d}.parquet',columns=['ts_code','circ_mv']).set_index('ts_code').circ_mv
        if t%250==0:print('TIMING',t+1,len(dates),flush=True)
    extra=pd.DataFrame(records);extra.to_parquet(OUT/'leader_timing.parquet',index=False)
    z=extra.merge(panel[['date','sector','heat','peer_next5']],left_on='row',right_index=True,validate='many_to_one');ci=inference(panel.date);results=[]
    for scope,s in [('all_years',z)]+[(str(y),g) for y,g in z.groupby(z.date.dt.year)]:
        hot=s[s.heat.eq('hot')]
        for kind,g in hot.groupby('kind'):
            for metric in ['gap','intraday','open5','full5','minus_peer']:
                if metric=='minus_peer':g=g.assign(minus_peer=g.open5-g.peer_next5)
                v=g.groupby('date')[metric].mean().dropna();lo,hi=ci(v)
                results.append(dict(scope=scope,kind=kind,metric=metric,days=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
    results=pd.DataFrame(results);results.to_csv(OUT/'leader_timing_summary.csv',index=False)
    lines=['# 涨停股的收益发生在什么时段？','','沿用2022—2026年10%组固定行业及名单，仅讨论涨停密集行业。原始价格再次重放，并逐行业逐日核对涨停股次日开盘后五日均值与上一检验一致。',
    'all为全部收盘涨停股票；seasoned要求此前20个市场交易日收益均有效、上一日流通市值为正；first_seasoned进一步要求前一市场交易日有效限价且未收盘涨停；continued_seasoned要求前一市场交易日也收盘涨停。首次只是相邻两日定义，不是历史首次涨停。',
    'gap=次日开盘/官方昨收−1；intraday=次日收盘/开盘−1；open5从次日开盘至第五交易日收盘；full5以次日官方昨收为起点连乘五日。逐只股票满足1+full5=(1+gap)(1+open5)，但跨股票平均后不可把均值简单相加或相乘。',
    'full5与gap包含信号收盘后、次日开盘前的价格变化，不意味着能在信号收盘价成交。五日目标缺报价仍保留缺失；统计仅使用各类别完整目标报价的原始股票，类别间组成不同，不能用非配对均值推断首次优于连板的因果效应。','',
    '| 年份 | 类别 | 时段 | 有效日 | 均值 | 95%区间 |','|---|---|---|---:|---:|---|']
    for r in results.itertuples():lines.append(f'| {r.scope} | {r.kind} | {r.metric} | {r.days} | {r.mean:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','区间为5000次6个月分块；仍是同一批已探索历史，不是样本外。涨停后负收益不等于已确认出货，开盘跳空也不等于可捕捉套利。未模拟可成交性、分红现金及费用，不是净收益账户。原ETF策略不变。']
    (OUT/'涨停股隔夜与开盘后路径.md').write_text('\n'.join(lines),encoding='utf-8')
    print(results[results.scope.eq('all_years')].round(6).to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
