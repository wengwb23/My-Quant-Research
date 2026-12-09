"""Separate closing-limit leaders, fixed peers and signal-day participation."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_flow import classify,a_share
from research_limitup_flow_history import read_members
from research_limitup_spillover import two_way_within
STORE=ROOT/'data/limitup_flow'
BASE=ROOT/'research/results/research_limitup_spillover_results'
OUT=ROOT/'research/results/research_limitup_leaders_results'

def cohort_stats(values,leader):
    """All cohorts fixed at signal. Missing returns never turn into zero returns."""
    peer=values[~leader];lead=values[leader]
    p=peer[np.isfinite(peer)];l=lead[np.isfinite(lead)]
    result=dict(peer_next5=p.mean() if len(p) else np.nan,
                leader_next5=l.mean() if len(l) else np.nan,
                peer_coverage=len(p)/len(peer),
                leader_coverage=len(l)/len(lead) if len(lead) else 1.,
                leader_count=len(lead))
    # Removing subsequent winners is an ex-post tail diagnostic, never a signal.
    k=int(np.ceil(.2*len(p)))
    result['peer_ex_top20']=np.sort(p)[:-k].mean() if len(p)>k else np.nan
    if len(p)==len(peer) and len(l)==len(lead):
        n=len(values);result.update(all_next5=values.mean(),leader_contribution=l.sum()/n,
            peer_contribution=p.sum()/n,leader_weight=len(lead)/n)
        assert np.isclose(result['all_next5'],result['leader_contribution']+result['peer_contribution'])
    else:
        result.update({c:np.nan for c in ['all_next5','leader_contribution','peer_contribution','leader_weight']})
    return result

def replay(panel,dates):
    members=read_members();byday={d:g for d,g in panel.groupby('date')};pending=[];records=[]
    for t,day in enumerate(dates):
        q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet').set_index('ts_code')
        keep=[]
        for state in pending:
            state['age']+=1;prices=q.reindex(state['codes'])
            ratio=prices.close/prices.open if state['age']==1 else prices.close/prices.pre_close
            ratio=ratio.where(np.isfinite(ratio)&ratio.gt(0));state['growth']*=ratio.to_numpy()
            if state['age']==1:
                lim=pd.read_parquet(STORE/'stk_limit'/f'{day:%Y%m%d}.parquet').set_index('ts_code').up_limit.reindex(state['codes'])
                at_limit=(prices.open*100).round().eq((lim*100).round()).to_numpy()
                for lo,hi,r in state['groups']:
                    tag=state['leader'][lo:hi]
                    r['leader_entry_at_limit']=at_limit[lo:hi][tag].mean() if tag.any() else np.nan
            if state['age']==5:
                for lo,hi,r in state['groups']:
                    r.update(cohort_stats(state['growth'][lo:hi]-1,state['leader'][lo:hi]))
                    expected=panel.at[r['row'],'peer_next5']
                    assert np.isclose(r['peer_next5'],expected,atol=1e-12,equal_nan=True)
                    assert np.isclose(r['peer_coverage'],panel.at[r['row'],'coverage5'])
            else:keep.append(state)
        pending=keep
        if day in byday:
            d=q.reset_index();d=d[a_share(d.ts_code)]
            z=classify(d.merge(pd.read_parquet(STORE/'stk_limit'/f'{day:%Y%m%d}.parquet'),on=['trade_date','ts_code'],validate='one_to_one',how='left')).set_index('ts_code')
            m=members[members.start.lt(day)&(members.end.isna()|members.end.gt(day))].copy()
            n=m.groupby('ts_code').l1_code.nunique();m=m[~m.ts_code.isin(n[n.gt(1)].index)].sort_values('start').drop_duplicates('ts_code',keep='last').set_index('ts_code')
            z['sector']=z.index.map(m.l1_code);z=z[z.close_up&z.limit_band.eq('10%')]
            codes=[];tags=[];groups=[]
            for i,row in byday[day].iterrows():
                peers=row.peer_codes.split(',');leaders=z.index[z.sector.eq(row.sector)].tolist()
                assert len(leaders)==row.up and not set(peers).intersection(leaders)
                p=q.reindex(peers);today=p.close/p.pre_close-1
                r=dict(row=int(i),peer_up0=float(today.gt(0).mean()),leader_count=len(leaders),
                    leader_next5=np.nan,peer_next5=np.nan,peer_coverage=np.nan,leader_coverage=np.nan,
                    peer_ex_top20=np.nan,all_next5=np.nan,leader_contribution=np.nan,peer_contribution=np.nan,leader_weight=np.nan,leader_entry_at_limit=np.nan)
                records.append(r);lo=len(codes);codes+=peers+leaders;tags += [False]*len(peers)+[True]*len(leaders)
                groups.append((lo,len(codes),r))
            pending.append(dict(codes=codes,leader=np.array(tags,dtype=bool),growth=np.ones(len(codes)),groups=groups,age=0))
        if t%200==0:print('LEADERS',t+1,len(dates),flush=True)
    return pd.DataFrame(records).set_index('row')

def inference(dates):
    calendar=pd.period_range(dates.min(),dates.max(),freq='M');n=len(calendar)
    rng=np.random.default_rng(2026111501)
    ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(v):
        v=v.dropna()
        if len(v)<2:return np.nan,np.nan
        a=pd.DataFrame(dict(month=v.index.to_period('M'),v=v.to_numpy())).groupby('month').v.agg(['sum','count']).reindex(calendar,fill_value=0)
        den=a['count'].to_numpy()[ix].sum(1);boot=a['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
        return np.quantile(boot[den>0],[.025,.975])
    return ci

def analyze(panel,dates):
    ci=inference(dates);rows=[]
    def add(scope,test,v):
        v=v.dropna();lo,hi=ci(v);rows.append(dict(scope=scope,test=test,days=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
    scopes=[('all',panel)]+[(str(y),g) for y,g in panel.groupby(panel.date.dt.year)]+[('market20_up',panel[panel.market20.ge(0)]),('market20_down',panel[panel.market20.lt(0)])]
    for scope,s in scopes:
        hot=s[s.heat.eq('hot')]
        paired=hot.dropna(subset=['leader_next5','peer_next5'])
        add(scope,'hot_leader_minus_peer',paired.assign(v=paired.leader_next5-paired.peer_next5).groupby('date').v.mean())
        for c in ['leader_next5','peer_next5','leader_entry_at_limit']:
            add(scope,'hot_'+c,paired.groupby('date')[c].mean())
        # Identity holds in an exactly common, complete-coverage panel.
        complete=s.dropna(subset=['all_next5'])
        for c in ['all_next5','leader_contribution','peer_contribution','peer_ex_top20']:
            daily=complete.groupby(['date','heat'])[c].mean().unstack('heat')
            add(scope,'hot_minus_cold_'+c,daily.get('hot',pd.Series(dtype=float))-daily.get('cold',pd.Series(dtype=float)))
        for mode,z in [('hot',hot),('all_sectors',s)]:
            rank=z.groupby('date').peer_up0.rank(pct=True,method='average')
            z=z.assign(participation=np.select([rank.ge(2/3),rank.le(1/3)],['broad','narrow'],default='middle'))
            for c in ['peer_next5','all_next5']:
                d=z.groupby(['date','participation'])[c].mean().unstack('participation')
                add(scope,mode+'_broad_minus_narrow_'+c,d.get('broad',pd.Series(dtype=float))-d.get('narrow',pd.Series(dtype=float)))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    import statsmodels.api as sm
    controls=['density','peer_up0','peer_today','peer_prior20','peer_vol20','peer_logcap','peer_large']
    z=panel.dropna(subset=['peer_next5']+controls).copy();z['density_x_breadth']=z.density*z.peer_up0
    cols=controls+['density_x_breadth'];values,iterations=two_way_within(z,['peer_next5']+cols)
    clusters=np.column_stack([pd.factorize(z.date)[0],pd.factorize(z.sector)[0]])
    reg=[]
    for name,x in [('participation_only',['peer_up0']),('price_flow_controls',controls),('interaction',cols)]:
        fit=sm.OLS(values.peer_next5,values[x]).fit(cov_type='cluster',cov_kwds={'groups':clusters})
        for c in ['density','peer_up0','density_x_breadth']:
            if c not in x:continue
            lo,hi=fit.conf_int().loc[c];reg.append(dict(model=name,term=c,coef=fit.params[c],ci_low=lo,ci_high=hi,rows=len(z),dates=z.date.nunique(),sectors=z.sector.nunique(),iterations=iterations))
    regression=pd.DataFrame(reg);regression.to_csv(OUT/'regressions.csv',index=False)
    return summary,regression

def report(panel,summary,regression):
    labels={'hot_leader_minus_peer':'热行业：涨停股减未涨停同业','hot_leader_next5':'热行业：涨停股五日均值','hot_peer_next5':'热行业：未涨停同业五日均值','hot_leader_entry_at_limit':'热行业：涨停股次日开盘仍涨停占比','hot_minus_cold_all_next5':'热减冷：合并等权篮子','hot_minus_cold_leader_contribution':'热减冷：涨停股加权贡献','hot_minus_cold_peer_contribution':'热减冷：其余同业加权贡献','hot_minus_cold_peer_ex_top20':'热减冷：事后剔除同业收益前20%','hot_broad_minus_narrow_peer_next5':'热行业内：广泛上涨减集中上涨，未涨停同业','hot_broad_minus_narrow_all_next5':'热行业内：广泛上涨减集中上涨，合并篮子','all_sectors_broad_minus_narrow_peer_next5':'所有行业：广泛上涨减集中上涨，未涨停同业','all_sectors_broad_minus_narrow_all_next5':'所有行业：广泛上涨减集中上涨，合并篮子'}
    lines=['# 涨停龙头、同业参与面与后续收益','','## 本次问题与样本','','使用已缓存2020—2026数据中的2022—2026年近似10%限幅组，截至2026-11-12。主面板沿用上一轮行业及固定未涨停名单，新增同日收盘涨停股票；不因未来结果更换成分。行业归属为历史区间代理，未取得不可回写的发布版本。此前已探索这些历史，不能称独立样本外。',
    '涨停股是事件标签，并不保证它们是经济意义上的龙头。合并篮子=原有具备历史数据的未涨停同业+当日该行业10%组全部收盘涨停股；不是全部行业股票，不是ETF实际持仓或市值加权指数。涨停股未额外要求20日历史，与原有密度分母定义一致，上市年龄差异仍可能影响对比。',
    '未来收益从下一交易日开盘至第五交易日收盘，后续按官方昨收连乘；缺失持续保留。涨停股和同业之差未做风险特征配对，不能归因于涨停本身。合并及贡献分解严格要求两组原始股票全有完整报价，使用信号日股票数固定权重：R_all=(n_L R_L+n_P R_P)/(n_L+n_P)。冷行业可能没有涨停股，其贡献为0。','',
    '参与面U=信号日未涨停同业中close/pre_close−1>0的股票比例。分别在同日热行业内部、全行业内部按U分为上下三分位，平均排名处理并列，不强行拆分；没有按未来收益找阈值。所有条件均收盘后可计算，但每日分组及五日重叠收益不构成可交易账户。',
    '事后剔除未来五日收益前20%的股票仅用于诊断右尾依赖，未来收益不参与信号。用ceil(20%×有效股票数)剔除；不能把剩余篮子当成当时可选策略，也不能通过删赢家证明其有事前可识别特征。','',
    '## 主结果','','以下为每日行业等权平均及5000次6个月分块区间；占比行表示比例，其他行是价格变化/贡献，单位均用百分数展示。贡献不是占总收益百分比，不对接近零的收益计算贡献率。','','| 检验 | 日期数 | 均值/差值 | 95%区间 |','|---|---:|---:|---|']
    for r in summary[summary.scope.eq('all')].itertuples():lines.append(f'| {labels[r.test]} | {r.days} | {r.mean:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐年参与面验证','','| 年份 | 检验 | 日数 | 差值 | 95%区间 |','|---|---|---:|---:|---|']
    selected=summary[summary.scope.str.fullmatch(r'\d{4}')&summary.test.isin(['hot_leader_minus_peer','hot_broad_minus_narrow_peer_next5','all_sectors_broad_minus_narrow_peer_next5'])]
    for r in selected.itertuples():lines.append(f'| {r.scope} | {labels[r.test]} | {r.days} | {r.mean:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 连续关系与控制','','日期和行业双向固定效应，同一完整样本依次加入价格、历史波动/规模及大单代理，再加入密度×参与面；误差按日期和行业双向聚类。当前收益与参与面高度相关，控制后只回答增量关联，不是因果识别。比例自变量增加10个百分点，系数需乘0.1。','','| 模型 | 变量 | 系数 | 95%区间 |','|---|---|---:|---|']
    for r in regression.itertuples():lines.append(f'| {r.model} | {r.term} | {r.coef:.5f} | [{r.ci_low:.5f}, {r.ci_high:.5f}] |')
    lines+=['','## 解释边界','','价格正均值不代表大多数股票上涨，行业涨停密集也不是已经证明的资金净流入。无法从日线判断主力身份或吸筹、洗盘、出货意图。涨停开盘未必买到，五日样本有重叠，行业只有31个，多个历史检验没有多重校正。',
    '这是一项机制诊断，未建立可执行持仓、成交与费用账本，因此不报告账户收益、年化、夏普、Alpha/Beta、换手与回撤；原有ETF策略和每日看板不变。逐年及市场20日涨跌分组详见summary.csv，非原策略行业广度B。']
    (OUT/'涨停龙头与同业参与面验证.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    protocol=dict(created=datetime.now().astimezone().isoformat(),primary='2022+ approximate10pct band, same fixed industry peer cohorts; next open to fifth close',
        primary_questions=['Do closing-limit stocks or non-limit peers contribute subsequent equal-weight basket returns?','Does signal-day non-limit participation add future peer information?'],
        participation='positive daily return share among original non-limit peers, top/bottom daily terciles, hot-sector and all-sector scopes',
        tail='Ex-post removal of top20pct future peer winners is a distribution diagnostic, NOT a feasible signal',
        coverage='Missing quotes propagate; decomposition requires every original leader and peer observed. Not ETF weights.',
        inference='5000 circular6month blocks; annual, market20sign; date/sector FE, two-way clustered inference; historical exploratory not causal or OOS',
        execution='Diagnostic only, no cost-free portfolio claims; preserve live strategy')
    if not (OUT/'protocol.json').exists():(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    panel=pd.read_parquet(BASE/'sector_peer_panel.parquet');panel=panel[panel.date.dt.year.ge(2022)&panel.band.eq('10%')].copy()
    manifest=json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'));dates=pd.DatetimeIndex(pd.to_datetime([d for d in manifest['dates'] if d>='20220101']))
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(panel[['date','peer_codes','up','peer_next5']],index=True).to_numpy().tobytes()+Path(__file__).read_bytes()).hexdigest()
    cache=OUT/'cohort_components.parquet';meta=OUT/'cache.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['fingerprint']==fingerprint:extra=pd.read_parquet(cache)
    else:
        extra=replay(panel,dates);extra.to_parquet(cache);meta.write_text(json.dumps(dict(fingerprint=fingerprint)))
    # Replay peer_next5 matches the existing result; keep original labels for rows without a complete future horizon.
    extra=extra.rename(columns={'peer_next5':'replay_peer_next5'})
    panel=panel.join(extra);summary,regression=analyze(panel,dates);report(panel,summary,regression)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in protected.items())
    check=dict(rows=len(panel),dates=panel.date.nunique(),sectors=panel.sector.nunique(),complete_component_rows=int(panel.all_next5.notna().sum()),peer_replay_matches=True,contribution_identity=True,live_hashes_unchanged=True)
    (OUT/'checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    print(summary[summary.scope.eq('all')].round(6).to_string(index=False));print(regression.round(6).to_string(index=False));print(check)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
