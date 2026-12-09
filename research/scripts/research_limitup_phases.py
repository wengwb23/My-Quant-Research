"""Past-only heat transitions, sector participation changes and fixed-peer outcomes."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_leaders import inference
from research_limitup_spillover import two_way_within
BASE=ROOT/'research/results/research_limitup_spillover_results'
LEAD=ROOT/'research/results/research_limitup_leaders_results'
OUT=ROOT/'research/results/research_limitup_phases_results'

def phases(panel,dates,window):
    records=[]
    for sector,s in panel.groupby('sector'):
        z=s.set_index('date').reindex(dates)
        prior_q=z.density.shift(1).rolling(window,min_periods=window).mean()
        prior_u=z.peer_up0.shift(1).rolling(window,min_periods=window).mean()
        hot=z.heat.eq('hot').astype(float).where(z.heat.notna())
        prior_hot=hot.shift(1).rolling(window,min_periods=window).sum()
        z['delta_q']=z.density-prior_q;z['delta_u']=z.peer_up0-prior_u
        known=prior_hot.notna()&prior_q.notna()&prior_u.notna()&z.peer_up0.notna()
        fresh=hot.eq(1)&prior_hot.eq(0)&z.delta_q.gt(0)
        expanding=prior_hot.gt(0)&hot.eq(1)&z.delta_q.gt(0)&z.delta_u.gt(0)
        fading=prior_hot.gt(0)&z.delta_q.lt(0)&z.delta_u.lt(0)
        z['phase']=np.select([fresh,expanding,fading],['new_heat','expanding','fading'],default='other')
        z.loc[~known,'phase']='unknown';z['sector']=sector
        records.append(z[z['row'].notna()].reset_index(names='date'))
    return pd.concat(records,ignore_index=True)

def summarize(z,dates,window):
    ci=inference(dates);rows=[]
    scopes=[('all',z)]+[(str(y),g) for y,g in z.groupby(z.date.dt.year)]+[('2022_2024',z[z.date.dt.year.le(2024)]),('2025_2026',z[z.date.dt.year.ge(2025)]),('market20_up',z[z.market20.ge(0)]),('market20_down',z[z.market20.lt(0)])]
    for scope,s in scopes:
        for phase in ['new_heat','expanding','fading']:
            for target in ['peer_next5','leader_next5','all_next5']:
                for benchmark in ['other_sectors','other_hot']:
                    if benchmark=='other_hot' and phase=='fading':continue
                    mask=s.phase.ne(phase)
                    if benchmark=='other_hot':mask &= s.heat.eq('hot')
                    a=s[s.phase.eq(phase)].groupby('date')[target].agg(['mean','count'])
                    b=s[mask].groupby('date')[target].agg(['mean','count'])
                    paired=a.join(b,lsuffix='_phase',rsuffix='_reference',how='inner')
                    for minimum in [2,1]:
                        d=paired[paired.count_phase.ge(minimum)&paired.count_reference.ge(minimum)][['mean_phase','mean_reference']].rename(columns={'mean_phase':'phase','mean_reference':'reference'})
                        v=d.phase-d.reference;lo,hi=ci(v)
                        rows.append(dict(window=window,scope=scope,phase=phase,target=target,benchmark=benchmark,min_sectors=minimum,days=len(v),phase_mean=d.phase.mean(),reference_mean=d.reference.mean(),spread=v.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)

def regress(z):
    import statsmodels.api as sm
    controls=['density','peer_up0','peer_today','peer_prior20','peer_vol20','peer_logcap','peer_large']
    cols=['delta_q','delta_u']+controls;s=z.dropna(subset=['peer_next5']+cols).copy()
    values,iterations=two_way_within(s,['peer_next5']+cols)
    groups=np.column_stack([pd.factorize(s.date)[0],pd.factorize(s.sector)[0]])
    rows=[]
    for name,x in [('changes_only',['delta_q','delta_u']),('levels_price_flow',cols)]:
        fit=sm.OLS(values.peer_next5,values[x]).fit(cov_type='cluster',cov_kwds={'groups':groups})
        for c in ['delta_q','delta_u']:
            lo,hi=fit.conf_int().loc[c];rows.append(dict(model=name,term=c,coef=fit.params[c],ci_low=lo,ci_high=hi,rows=len(s),iterations=iterations))
    return pd.DataFrame(rows)

def report(summary,regression,counts):
    labels={'new_heat':'新进入热组','expanding':'已有热度继续扩散','fading':'已有热度开始回落'}
    lines=['# 行业热度的启动、扩散与回落','','研究日期：2026-11-14，行情截至2026-11-12。主样本2022—2026、近似10%限幅组、31个申万一级行业；沿用既有固定股票名单与价格目标。未新增策略交易，未改ETF执行规则。','',
    '## 收盘可知的定义','','Q为当日行业收盘涨停股票占有效限价股票比例；U为原始未涨停同业中当日收益为正的比例。热组仍为同日Q平均百分位排名上三分位，并列不强拆。对k个此前市场交易日计算：','',
    r'$$\Delta Q_{g,t}=Q_{g,t}-\frac1k\sum_{j=1}^{k}Q_{g,t-j},\qquad\Delta U_{g,t}=U_{g,t}-\frac1k\sum_{j=1}^{k}U_{g,t-j}.$$','',
    '主窗口k=5，并完整展示k=3、10敏感性；这些是固定研究尺度，不是理论最优值。必须有完整前k个市场交易日，不跨缺失日拼窗口，也不把缺失当作不热。','',
    '- 新进入热组：今天为热组，前k天从未为热组，并且ΔQ>0。',
    '- 已有热度继续扩散：前k天至少一天为热组，今天仍为热组，且ΔQ>0、ΔU>0。',
    '- 已有热度开始回落：前k天至少一天为热组，且ΔQ<0、ΔU<0；今天可以仍在热组，也可以已退出。',
    '- 其余为其他；缺少完整历史为未知，排除比较。以上只是可观测标签，不保证是经济意义的启动或退潮。','',
    '下一期目标从次日开盘至第五个交易日收盘。主目标是信号日固定的未涨停同业；涨停股票和合并等权篮子作为补充。all_next5严格要求原始两组股票全有报价，不能与缺失覆盖不同的均值直接相加。每日每组至少2个可观察行业，比较阶段组与同日其他已知阶段行业（不含阶段自身）；启动/扩散另比较同日其他热行业。至少1行业的宽松结果也全部保留。',
    '比较后按日期等权，5000次6个月循环分块区间。不是按股票数量加权；比较日不同不能直接把各阶段均值排名。未来缺失不填充，不因为后续涨停或行业变更替换信号名单。U在不同信号日的名单可变化，因此ΔU是当时行业参与面的近似变化，不是同一固定跨日股票集合的严格差。','',
    '## 主检验：五日未涨停同业，阶段减其他行业','','| 阶段 | 配对日 | 阶段组均值 | 其他行业均值 | 差值 | 95%区间 |','|---|---:|---:|---:|---:|---|']
    main=summary[(summary.window.eq(5))&summary.scope.eq('all')&summary.target.eq('peer_next5')&summary.benchmark.eq('other_sectors')&summary.min_sectors.eq(2)]
    for r in main.itertuples():lines.append(f'| {labels[r.phase]} | {r.days} | {r.phase_mean:.3%} | {r.reference_mean:.3%} | {r.spread*100:+.3f}个百分点 | [{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}] |')
    lines+=['','## 逐年、子时期与窗口敏感性','','| 窗口 | 年份/子时期 | 阶段 | 配对日 | 五日价差 | 95%区间 |','|---|---|---|---:|---:|---|']
    selected=summary[summary.target.eq('peer_next5')&summary.benchmark.eq('other_sectors')&summary.min_sectors.eq(2)&((summary.window.eq(5))|summary.scope.eq('all'))]
    for r in selected.itertuples():lines.append(f'| {r.window} | {r.scope} | {labels[r.phase]} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 连续增量关系','','使用同一完整样本、日期及行业固定效应，误差按日期/行业双向聚类；变化变量先单独检验，再控制Q、U水平、当前同业收益、历史20日收益/波动、滞后流通市值和大单代理。Δ变量增加10个百分点时系数乘0.1。控制当前价格只检验额外信息，不是因果识别。','','| 模型 | 变量 | 系数 | 95%区间 |','|---|---|---:|---|']
    for r in regression.itertuples():lines.append(f'| {r.model} | {r.term} | {r.coef:.5f} | [{r.ci_low:.5f}, {r.ci_high:.5f}] |')
    lines+=['','## 边界','','这是已反复探索历史上的机制筛查，不是真正样本外。2025—2026仅是按时间拆分的近期历史复核，不能冒称在此前冻结过规则。多组比较未作多重检验校正，不从最高收益一格选参数。行业存续档案可能回填，日线及大单标签不能识别投资者、净新增资金或吸筹/洗盘/出货目的。','',
    '没有账户成交、现金、分红和费用模拟，均值价差不能当作净收益或可执行多空组合；不编造夏普、年化、Alpha/Beta、回撤与换手指标。完整数据见summary.csv、regressions.csv、phase_counts.csv。']
    (OUT/'行业热度阶段验证.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    protocol=dict(date='2026-11-14',cutoff='2026-11-12',primary_window=5,sensitivity_windows=[3,10],primary_target='peer_next5',primary_comparison='phase minus other known-phase sectors on same date, minimum2 observable sectors each',history='strictly preceding market-session observations, complete calendar; no future data in classification',inference='5000 circular6month blocks, annual, historical chronological splits; exploratory, no OOS claim',live='unchanged')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    p=pd.read_parquet(BASE/'sector_peer_panel.parquet');p=p[p.band.eq('10%')&p.date.dt.year.ge(2022)].copy();p['row']=p.index
    e=pd.read_parquet(LEAD/'cohort_components.parquet');p=p.join(e[['peer_up0','leader_next5','all_next5']])
    manifest=json.loads((ROOT/'data/limitup_flow/history_manifest.json').read_text(encoding='utf-8'));dates=pd.DatetimeIndex(pd.to_datetime([d for d in manifest['dates'] if d>='20220101']))
    summaries=[];counts=[]
    for window in [5,3,10]:
        z=phases(p,dates,window);z=z[z.phase.ne('unknown')].copy()
        z.groupby('phase').size().rename('sector_days').reset_index().assign(window=window).to_csv(OUT/f'counts_{window}.csv',index=False)
        counts.append(z.groupby('phase').size().rename('sector_days').reset_index().assign(window=window))
        summaries.append(summarize(z,dates,window));print('PHASE WINDOW',window,'rows',len(z),flush=True)
        if window==5:z.to_parquet(OUT/'phase_panel.parquet',index=False);regression=regress(z)
    summary=pd.concat(summaries,ignore_index=True);counts=pd.concat(counts,ignore_index=True)
    summary.to_csv(OUT/'summary.csv',index=False);counts.to_csv(OUT/'phase_counts.csv',index=False);regression.to_csv(OUT/'regressions.csv',index=False);report(summary,regression,counts)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in protected.items())
    (OUT/'checks.json').write_text(json.dumps(dict(live_hashes_unchanged=True,calendar_history_complete=True,windows=[5,3,10],target='next_open_to_fifth_close')),encoding='utf-8')
    main=summary[summary.scope.eq('all')&summary.target.eq('peer_next5')&summary.benchmark.eq('other_sectors')&summary.min_sectors.eq(2)]
    print(main.round(6).to_string(index=False));print(regression.round(6).to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
