"""Abnormal turnover and daily close location: price-path mechanism diagnostics."""
from pathlib import Path
from collections import deque
import sys,json,hashlib,inspect
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_leaders import inference
from research_limitup_spillover import two_way_within
STORE=ROOT/'data/limitup_flow';BASE=ROOT/'research/results/research_limitup_spillover_results'
OUT=ROOT/'research/results/research_limitup_acceptance_results'

def price_features(q,current_turn,prior_sum,prior_count):
    baseline=(prior_sum/prior_count).where(prior_count.eq(20)&prior_sum.gt(0))
    ratio=current_turn/baseline
    ratio=ratio.where(np.isfinite(ratio)&ratio.gt(0))
    span=q.high-q.low
    valid=span.gt(0)&q.close.between(q.low,q.high)&q.open.between(q.low,q.high)&q.pre_close.gt(0)
    f=pd.DataFrame(index=q.index)
    f['log_turn']=np.log(ratio.reindex(q.index))
    f['close_location']=((q.close-q.low)/span).where(valid)
    f['upper_wick']=((q.high-q[['open','close']].max(axis=1))/span).where(valid)
    f['day_range']=(span/q.pre_close).where(valid)
    return f

def extract(panel,dates):
    byday={day:g for day,g in panel.groupby('date')};history=deque();sums=pd.Series(dtype=float);counts=pd.Series(dtype=float);records=[]
    for t,day in enumerate(dates):
        b=pd.read_parquet(STORE/'daily_basic'/f'{day:%Y%m%d}.parquet',columns=['ts_code','turnover_rate']).set_index('ts_code').turnover_rate
        b=b.where(np.isfinite(b)&b.ge(0))
        if day in byday:
            q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet',columns=['ts_code','open','high','low','close','pre_close']).set_index('ts_code')
            f=price_features(q,b,sums,counts)
            for row,r in byday[day].iterrows():
                p=f.reindex(r.peer_codes.split(','));good=p.dropna();coverage=len(good)/len(p)
                out=dict(row=int(row),feature_coverage=coverage,feature_count=len(good),v=np.nan,c=np.nan,wick=np.nan,day_range=np.nan)
                if coverage>=.8 and len(good)>=5:
                    out.update(v=float(good.log_turn.mean()),c=float(good.close_location.mean()),wick=float(good.upper_wick.mean()),day_range=float(good.day_range.mean()))
                records.append(out)
        sums=sums.add(b.fillna(0),fill_value=0);counts=counts.add(b.notna().astype(float),fill_value=0);history.append(b)
        if len(history)>20:
            old=history.popleft();sums=sums.sub(old.fillna(0),fill_value=0);counts=counts.sub(old.notna().astype(float),fill_value=0)
        if t%250==0:print('ACCEPTANCE',t+1,len(dates),flush=True)
    return pd.DataFrame(records).set_index('row')

def pairs(z,metric,minimum):
    rank=z.groupby('date').c.rank(method='average',pct=True)
    groups=np.select([rank.ge(2/3),rank.le(1/3)],['high','low'],default='middle')
    a=z.assign(group=groups).groupby(['date','group'])[metric].agg(['mean','count']).unstack('group')
    if 'high' not in a['mean'] or 'low' not in a['mean']:return pd.Series(dtype=float)
    ok=a['count']['high'].ge(minimum)&a['count']['low'].ge(minimum)
    return (a['mean']['high']-a['mean']['low'])[ok].dropna()

def analyze(z,dates):
    ci=inference(dates);rows=[]
    # Turnover ranks formed before observing future quotes or splitting current return signs.
    rank=z.groupby('date').v.rank(pct=True,method='average');z=z.assign(high_turn=rank.ge(2/3),low_turn=rank.le(1/3))
    scopes=[('all',z)]+[(str(y),g) for y,g in z.groupby(z.date.dt.year)]+[('2022_2024',z[z.date.dt.year.le(2024)]),('2025_2026',z[z.date.dt.year.ge(2025)])]
    for scope,s in scopes:
        conditions=[('high_turn_up',s[s.high_turn&s.peer_today.gt(0)]),('high_turn_down',s[s.high_turn&s.peer_today.lt(0)]),('all_high_turn',s[s.high_turn]),('low_turn',s[s.low_turn]),('expanding',s[s.phase.eq('expanding')])]
        for condition,q in conditions:
            for metric in ['peer_next5','peer_gap','median5']:
                for minimum in [2,1]:
                    for coverage in ['available','all_peers_quoted']:
                        # Labels are based on all signal-date candidates; quote sensitivity must not re-rank.
                        r=q.copy();r['c_rank']=r.groupby('date').c.rank(pct=True,method='average')
                        if coverage=='all_peers_quoted':r.loc[~r.coverage5.eq(1),metric]=np.nan
                        a=r.assign(group=np.select([r.c_rank.ge(2/3),r.c_rank.le(1/3)],['high','low'],default='middle')).groupby(['date','group'])[metric].agg(['mean','count']).unstack('group')
                        if 'high' not in a['mean'] or 'low' not in a['mean']:continue
                        good=a['count']['high'].ge(minimum)&a['count']['low'].ge(minimum)
                        v=(a['mean']['high']-a['mean']['low'])[good].dropna();lo,hi=ci(v)
                        rows.append(dict(scope=scope,condition=condition,metric=metric,min_sectors=minimum,coverage=coverage,days=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    import statsmodels.api as sm
    z=z.copy();z['v_x_c']=z.v*(z.c-.5)
    basic=['v','c','v_x_c'];controls=['peer_today','peer_prior20','peer_vol20','peer_logcap','peer_large','density','peer_up0','day_range']
    r=z.dropna(subset=['peer_next5']+basic+controls);w,iterations=two_way_within(r,['peer_next5']+basic+controls)
    groups=np.column_stack([pd.factorize(r.date)[0],pd.factorize(r.sector)[0]]);reg=[]
    for name,cols in [('price_location_turnover',basic),('price_flow_controls',basic+controls)]:
        fit=sm.OLS(w.peer_next5,w[cols]).fit(cov_type='cluster',cov_kwds={'groups':groups})
        for term in basic:
            lo,hi=fit.conf_int().loc[term];reg.append(dict(model=name,term=term,coef=fit.params[term],ci_low=lo,ci_high=hi,rows=len(r),iterations=iterations))
    reg=pd.DataFrame(reg);reg.to_csv(OUT/'regressions.csv',index=False)
    return summary,reg

def report(summary,reg,z):
    lines=['# 异常换手后的收盘位置：是否有后续信息？','','研究日期2026-11-14，数据截至2026-11-12。2022—2026近似10%限幅组、31个行业，沿用信号日固定未收盘涨停的同业名单。研究的是日线价格位置代理，不是订单簿承接、真实买卖意愿或资金身份。','',
    '## 因子与时点','','对股票i，T为daily_basic.turnover_rate，H/L/O/C/D为daily中的最高/最低/开盘/收盘/官方参考昨收：','',
    r'$$V_{i,t}=\log\!\left(\frac{T_{i,t}}{\frac1{20}\sum_{j=1}^{20}T_{i,t-j}}\right),\qquad CLoc_{i,t}=\frac{C_{i,t}-L_{i,t}}{H_{i,t}-L_{i,t}}.$$','',
    '前20个市场日换手数据必须全部有效，基准均值及当日换手须为正；当日高于低且开收在区间内才计算位置，不把一字板强填为高位。原始同业中至少80%、且至少5只同时具备所有特征时，行业V、C均在这些股票上等权平均。行业V大于0不代表每只股票异常放量；称高换手仅指同日行业V排名上三分位，不是成交量本身或净流入。',
    '上影线比例为(H−max(O,C))/(H−L)，保存供诊断，不按其历史收益选阈值。日内振幅(H−L)/D用于回归控制。因子均在信号日收盘后可得，历史均值严格滞后。','',
    '## 预设比较','','主比较：先按同日V分位筛选高换手行业，再分当日同业平均收益为正/为负；在各组内按行业C的平均百分位排名，比较上、下三分位的后续五日同业均值。每边至少2个行业为主，至少1个为敏感性。另列所有高换手、低换手和已有热度扩散组。并列不强拆，不按未来收益选成员。',
    '主要目标从次日开盘至第五日收盘，原名单不换股；中位数、次日跳空用于机制补充。标签先形成，再进行全原始同业报价齐全的敏感性，不能先删缺失收益再重排标签。价格均值对应原始全体同业，特征均值可能只覆盖其有效特征子集，该覆盖差异仍是限制。','',
    '每日行业等权价差，5000次6个月循环分块区间；属于同一批已探索历史，2025—2026只是近期历史拆分，不是真正样本外。多个分组未作多重校正，不选择收益最好的一格做交易。','','## 全样本五日主比较：高位收盘组减低位收盘组','','| 条件 | 最少行业 | 报价口径 | 有效日 | 五日价差 | 95%区间 |','|---|---:|---|---:|---:|---|']
    for r in summary[summary.scope.eq('all')&summary.metric.eq('peer_next5')].itertuples():lines.append(f'| {r.condition} | {r.min_sectors} | {r.coverage} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐年主口径','','| 年份 | 条件 | 有效日 | 五日价差 | 95%区间 |','|---|---|---:|---:|---|']
    selected=summary[summary.scope.ne('all')&summary.metric.eq('peer_next5')&summary.min_sectors.eq(2)&summary.coverage.eq('available')&summary.condition.isin(['high_turn_up','high_turn_down'])]
    for r in selected.itertuples():lines.append(f'| {r.scope} | {r.condition} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 当前价格控制后的连续关系','','日期和行业固定效应，同一完整样本；按日期和行业双向聚类。V×(C−0.5)用于区分换手条件下的位置关联。C介于0和1，系数解释0.1的位置变化需乘0.1。加入当前涨幅、历史涨幅/波动、滞后规模、大单代理、涨停密度、同业上涨比例及日内振幅；控制后是增量关联，不是因果识别。','','| 模型 | 变量 | 系数 | 95%区间 |','|---|---|---:|---|']
    for r in reg.itertuples():lines.append(f'| {r.model} | {r.term} | {r.coef:.5f} | [{r.ci_low:.5f}, {r.ci_high:.5f}] |')
    lines+=['','## 边界','','收盘靠近高位不等于已确认买盘承接；上影线不等于出货。数据无逐笔方向、撤单、订单簿或交易者标签，不能判断主体目的。换手不等于新增资金；日线不能确定同日谁先带动谁。历史行业归属可能回填。',
    '没有账户、可成交价格、分红现金和费用模拟，不将日均价差当作净收益，不报告夏普、年化、Alpha/Beta、回撤和换手率。原ETF策略及看板保持不变。']
    (OUT/'异常换手与价格位置验证.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    live={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    protocol=dict(date='2026-11-14',cutoff='2026-11-12',primary='daily high-turnover sectors, up/down current peer return separately, high-minus-low close location, next open to fifth close,>=2 sectors each',history='20 strictly prior market sessions; current excluded; joint signal-feature coverage>=80pct and>=5 original peers',sensitivity='>=1 sector, all original peers quoted, years,2022-24/2025-26 historical splits',inference='5000 circular6month blocks; date/sector FE two-way cluster; exploratory not OOS or causal',live='unchanged')
    if not (OUT/'protocol.json').exists():(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    p=pd.read_parquet(BASE/'sector_peer_panel.parquet');p=p[p.date.dt.year.ge(2022)&p.band.eq('10%')].copy();p['row']=p.index
    manifest=json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'));all_dates=pd.DatetimeIndex(pd.to_datetime(manifest['dates']));start=np.searchsorted(all_dates,np.datetime64('2022-01-01'));dates=all_dates[max(0,start-20):]
    fingerprint=hashlib.sha256(inspect.getsource(extract).encode()+inspect.getsource(price_features).encode()+pd.util.hash_pandas_object(p[['date','peer_codes']],index=True).to_numpy().tobytes()+(STORE/'history_manifest.json').read_bytes()).hexdigest()
    cache=OUT/'acceptance_features.parquet';info=OUT/'cache.json'
    if cache.exists() and info.exists() and json.loads(info.read_text())['fingerprint']==fingerprint:f=pd.read_parquet(cache)
    else:f=extract(p,dates);f.to_parquet(cache);info.write_text(json.dumps(dict(fingerprint=fingerprint)))
    z=p.join(f);z=z.join(pd.read_parquet(BASE/'peer_distribution.parquet')[['gap','median5']].rename(columns={'gap':'peer_gap'}))
    phase=pd.read_parquet(ROOT/'research/results/research_limitup_phases_results/phase_panel.parquet').set_index('row').phase
    z['phase']=z.index.map(phase).fillna('unknown');z['peer_up0']=z.index.map(pd.read_parquet(ROOT/'research/results/research_limitup_leaders_results/cohort_components.parquet').peer_up0)
    z=z.dropna(subset=['v','c','wick','day_range']);z.to_parquet(OUT/'acceptance_panel.parquet',index=False)
    summary,reg=analyze(z,all_dates[all_dates.year>=2022]);report(summary,reg,z)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in live.items())
    checks=dict(original_rows=len(p),usable_rows=len(z),feature_coverage_median=float(z.feature_coverage.median()),live_hashes_unchanged=True,strictly_prior20_turnover=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(summary[summary.scope.eq('all')&summary.metric.eq('peer_next5')&summary.min_sectors.eq(2)&summary.coverage.eq('available')].round(6).to_string(index=False));print(reg.round(6).to_string(index=False));print(checks)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
