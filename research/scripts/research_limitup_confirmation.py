"""Delay decisions until turnover/price confirmation, then start future labels."""
from pathlib import Path
import sys,json,hashlib,inspect
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_acceptance import OUT as ACCEPT,STORE
from research_limitup_leaders import inference
from research_limitup_spillover import two_way_within
OUT=ROOT/'research/results/research_limitup_confirmation_results'

def confirmation_stats(price_growth,turn_log_sum,horizon):
    valid=np.isfinite(price_growth)&np.isfinite(turn_log_sum)
    coverage=float(valid.mean());result=dict(confirm_coverage=coverage,confirm_price=np.nan,confirm_turn=np.nan,category='unknown')
    if coverage>=.8 and valid.sum()>=5:
        p=float((price_growth[valid]-1).mean());k=float(turn_log_sum[valid].mean()/horizon)
        category=('shrink_' if k<0 else 'grow_')+('hold' if p>=0 else 'break')
        result.update(confirm_price=p,confirm_turn=k,category=category)
    return result

def replay(panel,dates):
    byday={d:g for d,g in panel.groupby('origin_date')};pending=[];records=[];baseline_checks=0
    for t,day in enumerate(dates):
        q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet',columns=['ts_code','open','close','pre_close']).set_index('ts_code')
        turn=pd.read_parquet(STORE/'daily_basic'/f'{day:%Y%m%d}.parquet',columns=['ts_code','turnover_rate']).set_index('ts_code').turnover_rate
        keep=[]
        for state in pending:
            state['age']+=1;age=state['age'];p=q.reindex(state['codes'])
            step=(p.close/p.pre_close).where(p.close.gt(0)&p.pre_close.gt(0)).to_numpy()
            intraday=(p.close/p.open).where(p.close.gt(0)&p.open.gt(0)).to_numpy()
            if age<=2:
                state['price']*=step
                ratio=turn.reindex(state['codes']).to_numpy()/state['turn0']
                ratio=np.where(np.isfinite(ratio)&(ratio>0),ratio,np.nan)
                state['log_turn']+=np.log(ratio)
                for lo,hi,row,recs in state['groups']:
                    r=recs[age];r['confirm_date']=day
                    r.update(confirmation_stats(state['price'][lo:hi],state['log_turn'][lo:hi],age))
            if age<=5:state['baseline']*=intraday if age==1 else step
            if age==5:
                for lo,hi,row,recs in state['groups']:
                    a=state['baseline'][lo:hi]-1;a=a[np.isfinite(a)];mean=a.mean() if len(a) else np.nan
                    assert np.isclose(mean,panel.at[row,'peer_next5'],atol=1e-12,equal_nan=True)
                    baseline_checks+=1
            for h in [1,2]:
                if age==h+1:
                    state['future'][h]*=intraday
                    for lo,hi,row,recs in state['groups']:recs[h]['entry_date']=day
                elif h+1<age<=h+5:state['future'][h]*=step
                if age==h+5:
                    for lo,hi,row,recs in state['groups']:
                        a=state['future'][h][lo:hi]-1;valid=np.isfinite(a);r=recs[h]
                        r.update(exit_date=day,future_coverage=float(valid.mean()),next5=float(a[valid].mean()) if valid.any() else np.nan,median5=float(np.median(a[valid])) if valid.any() else np.nan)
            if age<7:keep.append(state)
        pending=keep
        if day in byday:
            codes=[];groups=[]
            for row,r in byday[day].iterrows():
                c=r.peer_codes.split(',');recs={}
                for h in [1,2]:
                    rec=dict(row=int(row),horizon=h,confirm_date=pd.NaT,entry_date=pd.NaT,exit_date=pd.NaT,category='unknown',confirm_price=np.nan,confirm_turn=np.nan,confirm_coverage=np.nan,next5=np.nan,median5=np.nan,future_coverage=np.nan)
                    recs[h]=rec;records.append(rec)
                lo=len(codes);codes+=c;groups.append((lo,len(codes),row,recs))
            t0=turn.reindex(codes).to_numpy();t0=np.where(np.isfinite(t0)&(t0>0),t0,np.nan)
            pending.append(dict(codes=codes,groups=groups,turn0=t0,price=np.ones(len(codes)),log_turn=np.zeros(len(codes)),baseline=np.ones(len(codes)),future={1:np.ones(len(codes)),2:np.ones(len(codes))},age=0))
        if t%250==0:print('CONFIRMATION',t+1,len(dates),flush=True)
    (OUT/'replay_checks.json').write_text(json.dumps(dict(original_next_open_five_day_rows_matched=baseline_checks,fixed_original_peers=True,confirmation_precedes_entry=True)),encoding='utf-8')
    return pd.DataFrame(records)

def compare(z,metric,a,b,minimum):
    left=z[z.category.isin(a)].groupby('confirm_date')[metric].agg(['mean','count'])
    right=z[z.category.isin(b)].groupby('confirm_date')[metric].agg(['mean','count'])
    d=left.join(right,lsuffix='_a',rsuffix='_b',how='inner');d=d[d.count_a.ge(minimum)&d.count_b.ge(minimum)]
    return d.mean_a-d.mean_b

def analyze(z,dates):
    ci=inference(dates);rows=[];reg=[]
    tests=[('shrink_hold_minus_grow_hold',['grow_hold']),('shrink_hold_minus_shrink_break',['shrink_break']),('shrink_hold_minus_other',['grow_hold','grow_break','shrink_break'])]
    z=z[z.category.ne('unknown')].copy()
    for h,hs in z.groupby('horizon'):
        for universe,s in [('high_turn_up',hs[hs.high_turn&hs.peer_today.gt(0)]),('positive_abnormal_turn_up',hs[hs.high_turn&hs.v.gt(0)&hs.peer_today.gt(0)])]:
            counts=s.groupby('category').size().rename('industry_days').reset_index();counts['horizon']=h;counts['universe']=universe;counts.to_csv(OUT/f'counts_{h}_{universe}.csv',index=False)
            scopes=[('all',s)]+[(str(y),g) for y,g in s.groupby(s.confirm_date.dt.year)]+[('2022_2024',s[s.confirm_date.dt.year.le(2024)]),('2025_2026',s[s.confirm_date.dt.year.ge(2025)])]
            for scope,q in scopes:
                for name,b in tests:
                    for minimum in [2,1]:
                        for coverage in ['available','all_peers_observed']:
                            r=q.copy()
                            if coverage=='all_peers_observed':r.loc[~(r.confirm_coverage.eq(1)&r.future_coverage.eq(1)),['next5','median5']]=np.nan
                            for metric in ['next5','median5']:
                                v=compare(r,metric,['shrink_hold'],b,minimum);lo,hi=ci(v)
                                rows.append(dict(horizon=h,universe=universe,scope=scope,test=name,minimum=minimum,coverage=coverage,metric=metric,days=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
            if universe=='high_turn_up':reg.extend(regress(s,h))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False);reg=pd.DataFrame(reg);reg.to_csv(OUT/'regressions.csv',index=False)
    return summary,reg

def regress(z,horizon):
    import statsmodels.api as sm
    s=z[z.category.isin(['shrink_hold','grow_hold'])].copy();s['shrink']=s.category.eq('shrink_hold').astype(float);s['confirm_price2']=s.confirm_price**2;s['date']=s.confirm_date
    controls=['confirm_price','confirm_price2','v','c','peer_today','peer_prior20','peer_vol20','peer_logcap','peer_large']
    s=s.dropna(subset=['next5','shrink']+controls);w,iterations=two_way_within(s,['next5','shrink']+controls)
    groups=np.column_stack([pd.factorize(s.date)[0],pd.factorize(s.sector)[0]]);rows=[]
    for name,cols in [('price_held_only',['shrink']),('price_confirmation_origin_controls',['shrink']+controls)]:
        fit=sm.OLS(w.next5,w[cols]).fit(cov_type='cluster',cov_kwds={'groups':groups});lo,hi=fit.conf_int().loc['shrink']
        rows.append(dict(horizon=horizon,model=name,coef=fit.params['shrink'],ci_low=lo,ci_high=hi,rows=len(s),dates=s.date.nunique(),iterations=iterations))
    return rows

def report(summary,reg):
    lines=['# 等待换手与价格确认后，收益能否延续？','','研究日期2026-11-14，行情截至2026-11-12。沿用2022—2026年10%组固定未涨停同业名单。主候选为信号日行业异常换手V排名上三分位、同业平均收益为正；敏感性进一步要求V>0，区分相对高换手与高于历史基准。','',
    '## 时间线与严格定义','','起点t为信号日收盘。主确认长度h=1，h=2为预设敏感性。固定原始同业名单，直到t+h收盘才判断确认；进入价格目标的起点是t+h+1开盘，终点为t+h+5收盘。不同h有不同进入日期，不把等待前的收益记入确认后的收益。','',
    r'$$P_{i,h}=\prod_{j=1}^{h}\frac{C_{i,t+j}}{D_{i,t+j}}-1,\qquad K_{i,h}=\frac1h\sum_{j=1}^{h}\log\frac{T_{i,t+j}}{T_{i,t}}.$$','',
    'C为收盘价，D为官方参考昨收，T为换手率。价格与换手两者完整且T为正的原始同业构成确认可观察交集，要求至少80%、且至少5只；在此交集内股票等权平均得到P_h、K_h。P_h>=0称守住，K_h<0称缩量（严格说是换手回落），其余分别为跌破、放量。这个守住只指确认终点的同业平均价格，**不是每只股票、每天或日内都未跌破**。','',
    '四组为缩量守住、放量守住、缩量跌破、放量跌破。缺失不填0、不换成分、不把不满足完整度的未知样本当确认失败。后续目标在原始全部同业中计算，报告价格覆盖；严格敏感性要求原始同业的确认与未来目标全可观察。特征有效交集与目标原始名单仍可能有覆盖差异。','',
    '主机制问题是缩量守住减放量守住，避免把守住价格本身的影响直接归功于缩量；另比较缩量跌破及全部其他类别。按相同确认日、相同h比较，每边至少2个行业，至少1行业作敏感性。价格中位数用于检查参与面。5000次6个月循环分块区间；逐年按**确认年份**分组。','',
    '## 全样本主候选、均值目标、每边至少2行业','','| 等待天数 | 比较 | 报价 | 配对日 | 五日差值 | 95%区间 |','|---|---|---|---:|---:|---|']
    s=summary[summary.universe.eq('high_turn_up')&summary.scope.eq('all')&summary.minimum.eq(2)&summary.metric.eq('next5')]
    for r in s.itertuples():lines.append(f'| {r.horizon} | {r.test} | {r.coverage} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐年与近期历史主比较','','| 等待 | 范围 | 配对日 | 缩量守住减放量守住 | 95%区间 |','|---|---|---:|---:|---|']
    s=summary[summary.universe.eq('high_turn_up')&summary.scope.ne('all')&summary.minimum.eq(2)&summary.metric.eq('next5')&summary.coverage.eq('available')&summary.test.eq('shrink_hold_minus_grow_hold')]
    for r in s.itertuples():lines.append(f'| {r.horizon} | {r.scope} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 确认收益幅度控制后的缩量关联','','仅在价格守住的两组内，控制日期/行业固定效应；在同一完整样本上加入确认期收益及其平方、信号日V与收盘位置、信号当日涨幅、历史涨幅/波动、滞后规模和大单代理。误差按确认日期/行业双向聚类。缩量是条件关联，不是因果效果。','','| 等待 | 模型 | 行业日 | 缩量系数 | 95%区间 |','|---|---|---:|---:|---|']
    for r in reg.itertuples():lines.append(f'| {r.horizon} | {r.model} | {r.rows} | {r.coef:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 边界','','80%完整度、三分位、20日基准、1/2日确认及五日目标都是事前固定的研究口径，不是理论最优。0的价格/换手变化边界有直接含义，但也不保证最优。平均换手下降可能只是异常成交均值回归，不能自动解释为卖压枯竭。','',
    '原始固定名单的五日价格目标另从原次日开盘独立重放，并与前轮结果逐行核对，防止确认时点错位。确认后的目标不包含等待收益。行业不等于题材，档案可回填，日线无订单簿/主体意图；多重探索未校正，近期历史不是样本外。没有可成交、分红与费用账本，不把价差当账户净收益，不报告策略夏普/Alpha/Beta/回撤等。原ETF执行策略不变。']
    (OUT/'等待确认后的机制验证.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    protocol=dict(date='2026-11-14',cutoff='2026-11-12',primary_wait=1,sensitivity_wait=2,primary='shrink_hold minus grow_hold among original high-turnover up sectors; wait h sessions then enter next open and measure5 sessions',confirmation='mean close-to-confirmation price>=0; mean daily log turnover relative to origin<0; >=80pct original peers and>=5 jointly complete',inference='5000 circular6month blocks, years by confirmation date,>=2 industries each primary; exploratory not OOS',live='unchanged')
    if not (OUT/'protocol.json').exists():(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    p=pd.read_parquet(ACCEPT/'acceptance_panel.parquet').set_index('row',drop=False).rename(columns={'date':'origin_date','median5':'origin_next5_median'})
    p['high_turn']=p.groupby('origin_date').v.rank(pct=True,method='average').ge(2/3)
    dates=pd.DatetimeIndex(pd.to_datetime(json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))['dates']));dates=dates[dates.year>=2022]
    fingerprint=hashlib.sha256(inspect.getsource(replay).encode()+inspect.getsource(confirmation_stats).encode()+pd.util.hash_pandas_object(p[['origin_date','peer_codes']],index=True).to_numpy().tobytes()).hexdigest()
    cache=OUT/'confirmation_labels.parquet';meta=OUT/'cache.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['fingerprint']==fingerprint:labels=pd.read_parquet(cache)
    else:labels=replay(p,dates);labels.to_parquet(cache,index=False);meta.write_text(json.dumps(dict(fingerprint=fingerprint)))
    z=labels.merge(p.drop(columns=['row','peer_codes']),left_on='row',right_index=True,validate='many_to_one');z.to_parquet(OUT/'confirmation_panel.parquet',index=False)
    summary,reg=analyze(z,dates);report(summary,reg)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in protected.items())
    checks=dict(original_sector_days=len(p),horizons=[1,2],target_starts_after_confirmation=True,missing_not_replaced=True,live_hashes_unchanged=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(summary[summary.universe.eq('high_turn_up')&summary.scope.eq('all')&summary.minimum.eq(2)&summary.metric.eq('next5')&summary.coverage.eq('available')].round(6).to_string(index=False));print(reg.round(6).to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
