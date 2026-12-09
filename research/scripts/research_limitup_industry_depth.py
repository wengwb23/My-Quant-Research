"""Frozen nested-industry event comparison, fixed peers and next-open outcomes."""
from pathlib import Path
from collections import deque
import sys,json,hashlib,inspect
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_flow import classify,a_share
from research_limitup_flow_history import read_members
from research_limitup_leaders import inference
STORE=ROOT/'data/limitup_flow';BASE=ROOT/'research/results/research_limitup_spillover_results'
OUT=ROOT/'research/results/research_limitup_industry_depth_results'

def make_pair(pool,level,code):
    a=pool[pool[level].eq(code)];b=pool[pool[level].ne(code)]
    if len(a)<5 or len(b)<5:return None
    assert not set(a.index).intersection(b.index)
    return a,b

def advance(pending,q,day):
    keep=[]
    for state in pending:
        state['age']+=1;age=state['age'];p=q.reindex(state['codes'])
        step=p.close/p.open if age==1 else p.close/p.pre_close
        step=step.where(np.isfinite(step)&step.gt(0));state['growth']*=step.to_numpy()
        if age==1:
            gap=(p.open/p.pre_close-1).where(p.open.gt(0)&p.pre_close.gt(0)).to_numpy()
            for lo,mid,hi,r in state['groups']:
                r['entry_date']=day;r['gap_diff']=float(np.nanmean(gap[lo:mid])-np.nanmean(gap[mid:hi]))
        if age==5:
            for lo,mid,hi,r in state['groups']:
                a=state['growth'][lo:mid]-1;b=state['growth'][mid:hi]-1
                va=a[np.isfinite(a)];vb=b[np.isfinite(b)]
                r.update(exit_date=day,near_coverage=len(va)/len(a),far_coverage=len(vb)/len(b))
                if len(va) and len(vb):r.update(near5=float(va.mean()),far5=float(vb.mean()),next5_diff=float(va.mean()-vb.mean()),median5_diff=float(np.median(va)-np.median(vb)))
        else:keep.append(state)
    return keep

def build(parent,dates):
    byday={d:g.set_index('sector') for d,g in parent.groupby('date')};members=read_members();history=deque(maxlen=20);prev=None;prev_cap=pd.Series(dtype=float);pending=[];records=[];audit=[]
    for t,day in enumerate(dates):
        q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet');q=q[a_share(q.ts_code)]
        q=classify(q.merge(pd.read_parquet(STORE/'stk_limit'/f'{day:%Y%m%d}.parquet'),on=['trade_date','ts_code'],how='left',validate='one_to_one')).set_index('ts_code')
        q['ret']=q.close/q.pre_close-1;pending=advance(pending,q,day)
        if day in byday and prev is not None:
            m=members[members.start.lt(day)&(members.end.isna()|members.end.gt(day))].copy()
            bad=m.groupby('ts_code')[['l1_code','l2_code','l3_code']].nunique(dropna=False).max(axis=1).gt(1)
            m=m[~m.ts_code.isin(bad[bad].index)].sort_values('start').drop_duplicates('ts_code',keep='last').set_index('ts_code')
            for col in ['l1_code','l2_code','l3_code']:q[col]=q.index.map(m[col])
            old_ok=prev.index[prev.limit_eligible&prev.close.gt(0)&~prev.close_up]
            first=q[q.close_up&q.limit_band.eq('10%')&q.index.isin(old_ok)]
            logs=pd.concat(list(history),axis=1)
            q['prior20']=np.expm1(logs.sum(axis=1,min_count=20));q['prior5']=np.expm1(logs.iloc[:,-5:].sum(axis=1,min_count=5));q['vol20']=np.expm1(logs).std(axis=1).where(logs.count(axis=1).ge(15));q['logcap']=np.log(prev_cap.where(prev_cap.gt(0)))
            day_records=[];common_units=0
            def add(kind,l1,unit,pair,events):
                a,b=pair
                r=dict(date=day,kind=kind,l1=l1,unit=unit,event_codes=','.join(events),event_count=len(events),near_codes=','.join(a.index),far_codes=','.join(b.index),near_count=len(a),far_count=len(b),entry_date=pd.NaT,exit_date=pd.NaT,gap_diff=np.nan,next5_diff=np.nan,median5_diff=np.nan,near5=np.nan,far5=np.nan,near_coverage=np.nan,far_coverage=np.nan)
                for col in ['ret','prior5','prior20','vol20','logcap']:r[col+'_diff']=float(a[col].mean()-b[col].mean())
                records.append(r);day_records.append((a.index.tolist(),b.index.tolist(),r))
            for (l1,l2),events in first.dropna(subset=['l1_code','l2_code']).groupby(['l1_code','l2_code']):
                if l1 not in byday[day].index:continue
                codes=byday[day].at[l1,'peer_codes'].split(',');pool=q.reindex(codes)
                pool=pool[pool.l1_code.eq(l1)&pool.l2_code.notna()&~pool.close_up.fillna(False)].dropna(subset=['prior20','vol20','logcap'])
                pair=make_pair(pool,'l2_code',l2)
                if pair is None:continue
                add('primary_l2',l1,l2,pair,events.index.tolist())
                common_pool=pool.dropna(subset=['l3_code']);l2pair=make_pair(common_pool,'l2_code',l2)
                if l2pair is None:continue
                for l3,ev in events.dropna(subset=['l3_code']).groupby('l3_code'):
                    l3pair=make_pair(common_pool,'l3_code',l3)
                    if l3pair is None:continue
                    add('common_l2',l1,l3,l2pair,ev.index.tolist());add('common_l3',l1,l3,l3pair,ev.index.tolist());common_units+=1
            audit.append(dict(date=day,first_events=len(first),known_l2_events=len(first.dropna(subset=['l1_code','l2_code'])),active_l2_groups=len(first.dropna(subset=['l1_code','l2_code']).groupby(['l1_code','l2_code'])),primary_l2_pairs=sum(r[2]['kind']=='primary_l2' for r in day_records),common_l3_units=common_units))
            if day_records:
                codes=[];groups=[]
                for a,b,r in day_records:
                    lo=len(codes);codes+=a;mid=len(codes);codes+=b;groups.append((lo,mid,len(codes),r))
                pending.append(dict(codes=codes,groups=groups,growth=np.ones(len(codes)),age=0))
        history.append(np.log1p(q.ret.where(q.ret.gt(-1))).rename(day));prev=q
        prev_cap=pd.read_parquet(STORE/'daily_basic'/f'{day:%Y%m%d}.parquet',columns=['ts_code','circ_mv']).set_index('ts_code').circ_mv
        if t%250==0:print('INDUSTRY DEPTH',t+1,len(dates),'pairs',len(records),flush=True)
    pd.DataFrame(audit).to_csv(OUT/'event_coverage.csv',index=False)
    return pd.DataFrame(records)

def daily_mean(s,col):return s.groupby(['date','l1'])[col].mean().groupby('date').mean().dropna()

def analyze(p,dates):
    ci=inference(dates);rows=[]
    # Common hierarchy results use exactly the same signal units and observable outcomes.
    common=p[p.kind.isin(['common_l2','common_l3'])].copy()
    key=['date','l1','unit'];available=common.groupby(key).next5_diff.transform('count').eq(2)
    common.loc[~available,['next5_diff','median5_diff']]=np.nan
    common['strict_common']=common.assign(ok=common.near_coverage.eq(1)&common.far_coverage.eq(1)).groupby(key).ok.transform('all')
    p=pd.concat([p[p.kind.eq('primary_l2')],common],ignore_index=True)
    for kind,s in p.groupby('kind'):
        scopes=[('all',s)]+[(str(y),g) for y,g in s.groupby(s.date.dt.year)]+[('2022_2024',s[s.date.dt.year.le(2024)]),('2025_2026',s[s.date.dt.year.ge(2025)])]
        for scope,z in scopes:
            for coverage in ['available','all_original_quotes']:
                q=z.copy()
                if coverage=='all_original_quotes':
                    ok=q.strict_common.eq(True) if kind.startswith('common') else q.near_coverage.eq(1)&q.far_coverage.eq(1)
                    q=q[ok]
                for metric in ['prior5_diff','ret_diff','gap_diff','next5_diff','median5_diff']:
                    v=daily_mean(q,metric);lo,hi=ci(v);rows.append(dict(kind=kind,scope=scope,coverage=coverage,metric=metric,pair_rows=int(q[metric].notna().sum()),days=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
    result=pd.DataFrame(rows);result.to_csv(OUT/'summary.csv',index=False)
    import statsmodels.api as sm
    s=p[p.kind.eq('primary_l2')].dropna(subset=['next5_diff','ret_diff','prior20_diff','vol20_diff','logcap_diff']).copy()
    weights=1/s.groupby(['date','l1']).unit.transform('size')/s.groupby('date').l1.transform('nunique')
    groups=np.column_stack([pd.factorize(s.date)[0],pd.factorize(s.l1)[0]]);reg=[]
    for name,cols in [('paired_mean',[]),('prior_controls',['prior20_diff','vol20_diff','logcap_diff']),('current_price_and_prior',['ret_diff','prior20_diff','vol20_diff','logcap_diff'])]:
        x=sm.add_constant(s[cols],has_constant='add');fit=sm.WLS(s.next5_diff,x,weights=weights).fit(cov_type='cluster',cov_kwds={'groups':groups});lo,hi=fit.conf_int().loc['const']
        reg.append(dict(model=name,adjusted_difference=fit.params['const'],ci_low=lo,ci_high=hi,rows=len(s),dates=s.date.nunique(),l1_groups=s.l1.nunique()))
    regression=pd.DataFrame(reg);regression.to_csv(OUT/'controls.csv',index=False)
    return result,regression

def report(summary,reg,p):
    lines=['# 二级行业是否比一级行业更有补涨信息？','','研究日期2026-11-14，行情截至2026-11-12。执行上一轮冻结的行业粒度协议；2022—2026近似10%组。使用历史存续区间匹配行业，冲突归属排除，缺少不可修订的原始发布档案。','',
    '首次收盘涨停要求前一个市场日有有效报价及限价、且未收盘涨停。同日同二级行业的多个事件合成一个日期/二级行业单位，不按涨停数量复制样本。','',
    '主比较：同二级行业未涨停同业，减同一级其他二级行业未涨停同业。原始同业资格沿用先前固定名单；过去20日收益、历史波动及上一日规模必须可用，两边各至少5只。全部排除信号日收盘涨停股票，名单在信号收盘固定。其他二级行业当天也可能有涨停事件，比较是关联远近，不是完全无事件对照。','',
    '价格从下一开盘至第五交易日收盘，后续按官方昨收连乘，缺失不换股不填0。先在各一级行业内平均有效配对差，再跨一级行业等权，最后日期等权；同一控制股票可能被复用，不能把每个事件当独立观测。5000次6个月分块区间，未校正此前研究的多重探索。','',
    '三级为次要分析。只有同一个三级事件组、同一个全层级已知股票池同时满足二级和三级两种配对，才进入common_l2/common_l3。两层级使用相同事件单位，未来可观察目标也在两者都有效时比较。其样本不同于全部二级主样本，不能直接把全样本二级均值和三级均值相减。','',
    '## 全样本主要价格路径','','| 分组 | 报价 | 指标 | 配对行 | 日期 | 差值 | 95%区间 |','|---|---|---|---:|---:|---:|---|']
    for r in summary[summary.scope.eq('all')].itertuples():lines.append(f'| {r.kind} | {r.coverage} | {r.metric} | {r.pair_rows} | {r.days} | {r.mean:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐年与近期历史：五日均值','','| 分组 | 范围 | 日期 | 差值 | 95%区间 |','|---|---|---:|---:|---|']
    for r in summary[summary.scope.ne('all')&summary.metric.eq('next5_diff')&summary.coverage.eq('available')].itertuples():lines.append(f'| {r.kind} | {r.scope} | {r.days} | {r.mean:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 控制差异后的主比较','','把同日同一级行业配对收益差回归于两侧历史涨幅、波动及规模差，并补充当前涨幅差。权重与主统计的日期/一级行业等权一致，在同一完整样本比较模型；误差按日期/一级行业双向聚类。截距代表这些差异为0时的线性模型对比，不是因果效应。控制当前涨幅只检验增量预测，可能同时控制了传播过程的一部分。','','| 模型 | 配对行 | 模型对比 | 95%区间 |','|---|---:|---:|---|']
    for r in reg.itertuples():lines.append(f'| {r.model} | {r.rows} | {r.adjusted_difference:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','缺失覆盖、事件资格和层级共同样本见event_coverage.csv及pair_panel.parquet。行业分类仍不等于真实共同题材，结果不能识别资金迁移、投资者意图或订单方向。历史已被探索，近期拆分不是真正样本外。没有可成交、分红和费用账本，所有数字为价格关系，不当作策略净收益、夏普或Alpha。原ETF执行规则不变。']
    (OUT/'行业粒度与补涨验证.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    protocol=dict(date='2026-11-14',source_protocol='research/results/research_turnover_identification_audit_results/研究评估与下一步协议.md',primary='first limit-up date/l2 deduplicated; fixed non-limit l2 peers minus same-l1 other-l2 peers; >=5 both; next open through fifth close',weighting='within active l1 average pairs, across l1 equal, across dates equal',secondary='same l3-event units and same all-hierarchy-known pool for l2 vs l3 comparisons',limits='historical taxonomy revisions, other-l2 control can also have limit-up events, exploratory historical not genuine OOS')
    if not (OUT/'protocol.json').exists():(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    parent=pd.read_parquet(BASE/'sector_peer_panel.parquet');parent=parent[parent.band.eq('10%')&parent.date.dt.year.ge(2022)]
    dates=pd.DatetimeIndex(pd.to_datetime(json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))['dates']));start=dates.searchsorted(pd.Timestamp('2022-01-01'));dates=dates[max(0,start-20):]
    fingerprint=hashlib.sha256(inspect.getsource(build).encode()+inspect.getsource(advance).encode()+inspect.getsource(make_pair).encode()+pd.util.hash_pandas_object(parent[['date','sector','peer_codes']],index=True).to_numpy().tobytes()).hexdigest()
    cache=OUT/'pair_panel.parquet';meta=OUT/'cache.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['fingerprint']==fingerprint:p=pd.read_parquet(cache)
    else:p=build(parent,dates);p.to_parquet(cache,index=False);meta.write_text(json.dumps(dict(fingerprint=fingerprint)))
    assert not p.duplicated(['date','kind','l1','unit']).any()
    summary,reg=analyze(p,dates[dates.year>=2022]);report(summary,reg,p)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in protected.items())
    checks=dict(pair_rows=len(p),primary_rows=int(p.kind.eq('primary_l2').sum()),live_hashes_unchanged=True,deduplicated_date_industry_units=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(summary[summary.scope.eq('all')&summary.coverage.eq('available')].round(6).to_string(index=False));print(reg.round(6).to_string(index=False));print(checks)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
