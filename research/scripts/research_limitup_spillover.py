"""Do clustered limit-ups precede gains in fixed non-limit industry peers?"""
from pathlib import Path
import sys,json,hashlib
from collections import deque
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_flow import classify,a_share
from research_limitup_flow_history import prior_features,read_members
STORE=ROOT/'data/limitup_flow';OUT=ROOT/'research/results/research_limitup_spillover_results'

def update_cohorts(pending,today):
    remaining=[]
    for state in pending:
        state['age']+=1;age=state['age'];cohort=today.reindex(state['codes'])
        # First day excludes the overnight jump: information is formed after previous close.
        step=cohort.close/cohort.open if age==1 else cohort.close/cohort.pre_close
        step=step.where(np.isfinite(step)&step.gt(0))
        state['growth']*=step.to_numpy(dtype=float)
        record=state['record']
        if age==1:
            open_limit=(cohort.open*100).round().eq((cohort.up_limit*100).round())&cohort.up_limit.gt(0)
            record['entry_open_at_limit_fraction']=float(open_limit.mean())
        if age in [1,5]:
            values=state['growth']-1;valid=np.isfinite(values)
            record[f'peer_next{age}']=float(values[valid].mean()) if valid.any() else np.nan
            record[f'coverage{age}']=float(valid.mean())
        if age<5:remaining.append(state)
    return remaining

def two_way_within(frame,columns,groups=('date','sector'),tol=1e-10):
    """Alternating projections for an unbalanced date/sector panel."""
    values=frame[columns].astype(float).copy()
    for iteration in range(100):
        previous=values.to_numpy(copy=True)
        for group in groups:values-=values.groupby(frame[group]).transform('mean')
        if np.max(np.abs(values.to_numpy()-previous))<tol:return values,iteration+1
    raise ValueError('Fixed effects did not converge')

def market_state(dates):
    p=pd.read_parquet(ROOT/'data/etf_full_history_2010/daily/510300.SH.parquet')[['date','adj_close']]
    extra=ROOT/'data/etf_daily_updates/20261112_prices.parquet'
    if extra.exists():
        q=pd.read_parquet(extra);q=q[q.ts_code.eq('510300.SH')][['date','adj_close']];p=pd.concat([p,q],ignore_index=True)
    s=p.drop_duplicates('date',keep='last').set_index('date').adj_close.sort_index()
    # Use the market calendar, not a last-known quote forward fill.
    all_dates=s.index.union(dates).sort_values();s=s.reindex(all_dates)
    returns=s/s.shift(20)-1
    return returns.reindex(dates)

def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))
    assert manifest['finished'] and manifest['complete']==manifest['requested']
    dates=pd.DatetimeIndex(pd.to_datetime(manifest['dates']));members=read_members();state=market_state(dates)
    protocol=dict(registered=datetime.now().astimezone().isoformat(),scope='2020-2026 cached full market; PRIMARY2022+ due industry classification version,2020-2021 descriptive sensitivity; archival membership intervals are not immutable publication vintages.',
      signal='Same-day closing limit-up count / valid limit-price quoted sector count, separate approximately10/20pct bands. Require>=5 eligible stocks AND>=5 non-limit peers with complete prior20 return and known prior cap/volatility. Hot rank>=2/3, cold<=1/3 within date/band, average ranks for ties; no forced tie splitting. Fixed descriptive terciles, not optimized.',
      peers='Signal-day known sector, not closing at upper limit; past20-history criteria, no future-cohort adjustment. Industry interval effective prior to day, overlapping labels unknown. Peer codes fixed for entire next5-session label.',
      targets='Next-session open to same close and to fifth-session close, later daily returns use official adjusted pre_close. One-day is only intraday diagnostic given A-share T+1. Not executable returns; entry-open limit fractions disclosed; no commission/stamp or Sharpe/Alpha claimed.',
      missing='Missing any required peer quote remains missing for its horizon. Primary mean uses observable original peers, coverage reported; all-original-peers-observable strict sensitivity. Remaining exit observability bias not eliminated.',
      primary_test='Daily hot-minus-cold equal-industry mean peer5 return;5000 circular6calendar-month bootstrap daily equal weight via monthly sum/count. By year, market20 sign, leave-one-year,10-minimum size sensitivity;20pct sensitivity.',
      controls='Date and sector FE via alternating within transforms. Common sample models: density only; +peer today return, prior20 return, prior20 vol, prior-session log circulation cap; +non-limit peer day0 large-order ratio. Covariance two-way clustered date/sector. Observational, not proof of capital intent, multiple historical explorations unadjusted.',
      live='ETF live strategy/dashboard unchanged')
    path=OUT/'protocol.json'
    if not path.exists():path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    protected={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    history=deque(maxlen=20);pending=[];records=[]
    for t,day in enumerate(dates):
        key=day.strftime('%Y%m%d')
        def read(api):return pd.read_parquet(STORE/api/f'{key}.parquet')
        d=read('daily');d=d[a_share(d.ts_code)]
        g=d.merge(read('stk_limit'),on=['trade_date','ts_code'],how='left',validate='one_to_one')
        b=read('daily_basic');g=g.merge(b[['ts_code','trade_date','turnover_rate','circ_mv']],on=['ts_code','trade_date'],how='left',validate='one_to_one')
        f=read('moneyflow');cols=['buy_lg_amount','buy_elg_amount','sell_lg_amount','sell_elg_amount','net_mf_amount'];g=g.merge(f[['ts_code','trade_date']+cols],on=['ts_code','trade_date'],how='left',validate='one_to_one')
        g=classify(g).set_index('ts_code');amount=g.amount.where(g.amount.gt(0))/10
        g['large_ratio']=(g.buy_lg_amount+g.buy_elg_amount-g.sell_lg_amount-g.sell_elg_amount)/amount;g['active_ratio']=g.net_mf_amount/amount
        g['daily_return']=g.close/g.pre_close-1;g['log_return']=np.log1p(g.daily_return.where(g.daily_return.gt(-1)))
        pending=update_cohorts(pending,g)
        m=members[members.start.lt(day)&(members.end.isna()|members.end.gt(day))].copy();n=m.groupby('ts_code').l1_code.nunique();m=m[~m.ts_code.isin(n[n.gt(1)].index)].sort_values('start').drop_duplicates('ts_code',keep='last').set_index('ts_code')
        g['sector']=g.index.map(m.l1_code).fillna('UNKNOWN');g['name']=g.index.map(m.l1_name).fillna('未分类')
        features=prior_features(history)
        if len(features):
            g=g.join(features)
            for band,s in g[g.limit_eligible&g.limit_band.isin(['10%','20%'])].groupby('limit_band'):
                for sector,z in s[s.sector.ne('UNKNOWN')].groupby('sector'):
                    peers=z[~z.close_up].dropna(subset=['return20','vol20','log_cap'])
                    if len(z)<5 or len(peers)<5:continue
                    record=dict(date=day,sector=sector,name=z.iloc[0]['name'],band=band,eligible=len(z),up=int(z.close_up.sum()),density=float(z.close_up.mean()),n_peers=len(peers),peer_codes=','.join(peers.index),peer_today=float(peers.daily_return.mean()),peer_prior20=float(peers.return20.mean()),peer_vol20=float(peers.vol20.mean()),peer_logcap=float(peers.log_cap.mean()),peer_large=float(peers.large_ratio.mean()),peer_pre5_large=float(peers.pre5_large_ratio.mean()),market20=state.at[day],peer_next1=np.nan,peer_next5=np.nan,coverage1=np.nan,coverage5=np.nan,entry_open_at_limit_fraction=np.nan)
                    records.append(record);pending.append(dict(record=record,codes=peers.index.tolist(),growth=np.ones(len(peers)),age=0))
        history.append(g[['daily_return','log_return','turnover_rate','circ_mv','large_ratio','active_ratio','close_up']].copy())
        if t%200==0:print('SPILLOVER',t+1,len(dates),'sector_days',len(records),flush=True)
    panel=pd.DataFrame(records)
    panel['heat_rank']=panel.groupby(['date','band']).density.rank(pct=True,method='average')
    panel['heat']=np.select([panel.heat_rank.ge(2/3),panel.heat_rank.le(1/3)],['hot','cold'],default='middle')
    assert not panel.duplicated(['date','sector','band']).any()
    panel.to_parquet(OUT/'sector_peer_panel.parquet',index=False)
    summaries,daily,leave=summarize(panel,dates);regressions=regress(panel)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in protected.items())
    checks=dict(sessions=len(dates),sector_days=len(panel),primary_2022plus_rows=int(panel.date.dt.year.ge(2022).sum()),fixed_peer_cohorts=True,future_missing_retained=True,live_hashes_unchanged=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    report(panel,summaries,regressions)
    print(summaries.query("scope=='primary_2022plus'").round(5).to_string(index=False));print(regressions.round(5).to_string(index=False))

def summarize(panel,dates):
    calendar=pd.period_range(dates[0],dates[-1],freq='M');n=len(calendar);rng=np.random.default_rng(2026111401);block=min(6,max(1,n//3));ix=((rng.integers(0,n,(5000,int(np.ceil(n/block))))[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
    def interval(values):
        if len(values)<2:return [np.nan,np.nan]
        x=pd.DataFrame({'value':values.to_numpy(),'month':pd.DatetimeIndex(values.index).to_period('M')}).groupby('month').value.agg(['sum','count']).reindex(calendar,fill_value=0)
        den=x['count'].to_numpy()[ix].sum(1);boot=x['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
        return np.quantile(boot[den>0],[.025,.975])
    rows=[];daily=[];leave=[]
    for band,s in panel.groupby('band'):
        primary=s[s.date.dt.year.ge(2022)]
        scopes=[('all_2020plus',s),('primary_2022plus',primary),('early_2020_2021',s[s.date.dt.year.lt(2022)]),('market20_up',primary[primary.market20.ge(0)]),('market20_down',primary[primary.market20.lt(0)])]+[(f'year_{y}',g) for y,g in primary.groupby(primary.date.dt.year)]+[(f'omit_{y}',primary[primary.date.dt.year.ne(y)]) for y in sorted(primary.date.dt.year.unique())]
        for scope,z in scopes:
            for horizon in [1,5]:
                for sample in ['all_available','all_peers_observed','min10_stocks']:
                    q=z.copy()
                    if sample=='all_peers_observed':q=q[q[f'coverage{horizon}'].eq(1)]
                    if sample=='min10_stocks':q=q[q.eligible.ge(10)&q.n_peers.ge(10)]
                    # Size sensitivity re-ranks the eligible sectors using only signal-day information.
                    if sample=='min10_stocks':
                        rank=q.groupby('date').density.rank(pct=True,method='average');q['heat']=np.select([rank.ge(2/3),rank.le(1/3)],['hot','cold'],default='middle')
                    v=pd.Series({day:g.loc[g.heat.eq('hot'),f'peer_next{horizon}'].mean()-g.loc[g.heat.eq('cold'),f'peer_next{horizon}'].mean() for day,g in q.groupby('date') if g.heat.eq('hot').any() and g.heat.eq('cold').any()},dtype=float).dropna()
                    lo,hi=interval(v);record=dict(band=band,scope=scope,horizon=horizon,sample=sample,paired_days=len(v),spread=v.mean(),ci_low=lo,ci_high=hi)
                    rows.append(record)
                    if scope=='primary_2022plus' and sample=='all_available':
                        for day,value in v.items():daily.append(dict(date=day,band=band,horizon=horizon,spread=value))
    result=pd.DataFrame(rows);result.to_csv(OUT/'paired_results.csv',index=False);pd.DataFrame(daily).to_parquet(OUT/'daily_spreads.parquet',index=False)
    return result,daily,leave

def regress(panel):
    import statsmodels.api as sm
    results=[]
    for band,z in panel[panel.date.dt.year.ge(2022)].groupby('band'):
        predictors=['density','peer_today','peer_prior20','peer_vol20','peer_logcap','peer_large']
        for horizon in [1,5]:
            y=f'peer_next{horizon}';s=z.dropna(subset=[y]+predictors).copy()
            values,iterations=two_way_within(s,[y]+predictors)
            groups=np.column_stack([pd.factorize(s.date)[0],pd.factorize(s.sector)[0]])
            for model,cols in [('density_only',['density']),('price_controls',predictors[:-1]),('price_flow_controls',predictors)]:
                fit=sm.OLS(values[y],values[cols]).fit(cov_type='cluster',cov_kwds={'groups':groups})
                for term in ['density','peer_large']:
                    if term not in cols:continue
                    lo,hi=fit.conf_int().loc[term];results.append(dict(band=band,horizon=horizon,model=model,term=term,rows=len(s),dates=s.date.nunique(),sectors=s.sector.nunique(),coef=fit.params[term],ci_low=lo,ci_high=hi,t=fit.tvalues[term],within_iterations=iterations))
    f=pd.DataFrame(results);f.to_csv(OUT/'regressions.csv',index=False);return f

def report(panel,summary,regressions):
    lines=['# 行业涨停聚集后，未涨停同业是否受益？','','## 定义与边界','','主样本2022—2026年，2020—2021仅作行业分类不确定性更高的补充；所有历史均已被探索过，不是真正样本外。行业成员使用存续区间，缺少不可改写的发布时点档案。当前ETF策略与看板不变。',
    '每个信号日，按实际限价区分近似10%/20%组，计算行业收盘涨停家数/行业有效限价股票数。行业至少5只有效股票，且至少5只未收盘涨停、有足够过去20日历史的同业股票；按同日同限幅行业密度平均排名，上1/3为热、下1/3为冷。分位只是固定分组口径，没有按收益优化；并列不强行拆分，部分日期没有可比较的冷热两组。',
    '观察对象只包含信号日未收盘涨停的同业，排除涨停股自身。代码名单在信号日固定，随后不因涨停、行业迁移或报价缺失而重新选股。次日开盘至当日收盘为日内诊断，次日开盘至第五日收盘为主要价格路径；不把信号当日收盘作为可买价。后续复权口径用官方昨收连乘，尚不是含分红与实际交易费用的账户回测。',
    '缺失报价保留，主要均值使用原名单中有完整目标报价的股票并报告覆盖率；严格敏感性要求原名单全有报价。即使保留名单，也不能宣称已消除退出可观测性偏差。次日开盘涨停仍可能买不到，一日日内路径受A股T+1约束不可当日往返交易。','',
    '## 热行业减冷行业：未涨停同业的后续价格差','','单位为每日行业等权价差，不是完整策略净值。95%区间采用5000次6个月分块重采样。','','| 限幅 | 后续窗口 | 覆盖口径 | 配对日数 | 价差 | 95%区间 |','|---|---|---|---:|---:|---|']
    for r in summary[summary.scope.eq('primary_2022plus')].itertuples():lines.append(f'| {r.band} | {r.horizon}日 | {r.sample} | {r.paired_days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐年及市场状态','','市场状态仅按信号日沪深300ETF过去20交易日涨跌分组，不等于原策略行业广度B，也不把单月下跌叫作长期熊市。','','| 限幅 | 状态/年份 | 配对日数 | 五日价差 | 95%区间 |','|---|---|---:|---:|---|']
    selected=summary[summary.horizon.eq(5)&summary['sample'].eq('all_available')&~summary.scope.str.startswith('omit_')]
    for r in selected.itertuples():lines.append(f'| {r.band} | {r.scope} | {r.paired_days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 回归与解释','','回归使用同一完整样本，分别加入价格控制与非涨停同业的大单代理，控制日期和行业固定效应，误差按日期及行业双向聚类；没有用高维固定效应来宣称因果关系。系数及区间见regressions.csv。density系数表示密度增加1.0的线性关联，解释10个百分点变化时需乘0.1。',
    '完整逐年剔除、股票数门槛敏感性和严格报价覆盖见paired_results.csv。基本资料不足、股票涨跌停制度变更、行业归属回填、少量行业聚类及多重探索均限制结论。成交额不等于净流入，大单算法不等于投资者身份，也无法从一次相关性确认吸筹、洗盘或出货。',
    '尚未构造可执行账户，因此不编造含佣金收益、年化、夏普、Alpha/Beta、回撤和换手率；如果这个扩散关系有稳定证据，再进入按统一成本约定的ETF/股票组合研究。']
    (OUT/'行业涨停与未涨停同业扩散.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
