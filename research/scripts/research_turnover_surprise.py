"""Past-only monthly turnover forecasts and after-confirmation price diagnostics."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_leaders import inference
from research_limitup_spillover import two_way_within
BASE=ROOT/'research/results/research_limitup_confirmation_results'
OUT=ROOT/'research/results/research_turnover_surprise_results'
FEATURES=['v','c','peer_today','peer_prior20','peer_vol20','peer_logcap','peer_large']

def fit_predict(train,test):
    """OLS scaling, sector schema and coefficients are fit only on training rows."""
    mu=train[FEATURES].mean();sd=train[FEATURES].std().where(lambda x:x.gt(1e-12),1.)
    sectors=sorted(train.sector.unique());dummy=sectors[1:]
    def matrix(s):
        d=pd.get_dummies(s.sector,dtype=float).reindex(columns=dummy,fill_value=0)
        return np.column_stack([np.ones(len(s)),((s[FEATURES]-mu)/sd).to_numpy(),d.to_numpy()])
    beta=np.linalg.lstsq(matrix(train),train.confirm_turn.to_numpy(),rcond=None)[0]
    prediction=matrix(test)@beta
    means=train.groupby('sector').confirm_turn.mean()
    baseline=test.sector.map(means).fillna(train.confirm_turn.mean()).to_numpy()
    return prediction,baseline,beta

def rolling_forecast(z,calendar,lookback):
    records=[];audit=[]
    for h,hs in z.groupby('horizon'):
        usable=hs.dropna(subset=FEATURES).copy()
        for month,g in usable.groupby(usable.origin_date.dt.to_period('M')):
            asof=month.start_time;idx=calendar.searchsorted(asof);start=calendar[max(0,idx-lookback)]
            train=usable[usable.origin_date.ge(start)&usable.confirm_date.lt(asof)&usable.confirm_turn.notna()].copy()
            if train.origin_date.nunique()<126:continue
            assert train.confirm_date.max()<g.origin_date.min()
            pred,baseline,beta=fit_predict(train,g)
            p=g.copy();p['forecast']=pred;p['sector_baseline']=baseline;p['lookback']=lookback;p['train_asof']=asof;p['train_max_confirmation']=train.confirm_date.max();p['train_rows']=len(train)
            records.append(p)
            audit.append(dict(horizon=h,lookback=lookback,month=str(month),train_start=str(start.date()),train_max_confirmation=str(train.confirm_date.max().date()),first_origin=str(g.origin_date.min().date()),rows=len(train),origin_dates=train.origin_date.nunique()))
    return pd.concat(records,ignore_index=True),pd.DataFrame(audit)

def calibration(z):
    rows=[]
    for (h,w),s in z.dropna(subset=['confirm_turn']).groupby(['horizon','lookback']):
        scopes=[('all',s)]+[(str(y),g) for y,g in s.groupby(s.confirm_date.dt.year)]
        for scope,g in scopes:
            err=g.confirm_turn-g.forecast;ref=g.confirm_turn-g.sector_baseline
            rows.append(dict(horizon=h,lookback=w,scope=scope,rows=len(g),rmse=float(np.sqrt(np.mean(err**2))),sector_baseline_rmse=float(np.sqrt(np.mean(ref**2))),no_change_rmse=float(np.sqrt(np.mean(g.confirm_turn**2))),r2_vs_sector_mean=1-float(np.sum(err**2)/np.sum(ref**2)),mean_error=err.mean(),first_origin=str(g.origin_date.min().date())))
    result=pd.DataFrame(rows);result.to_csv(OUT/'forecast_calibration.csv',index=False);return result

def contrasts(s,metric,minimum):
    a=s[s.signal.lt(0)].groupby('confirm_date')[metric].agg(['mean','count'])
    b=s[s.signal.ge(0)].groupby('confirm_date')[metric].agg(['mean','count'])
    d=a.join(b,lsuffix='_a',rsuffix='_b',how='inner');d=d[d.count_a.ge(minimum)&d.count_b.ge(minimum)]
    return d.mean_a-d.mean_b

def analyze(z,calendar):
    ci=inference(calendar);rows=[];reg=[]
    z=z.copy();z['surprise']=z.confirm_turn-z.forecast
    # Center using all model-covered industries observed on the same confirmation day.
    z['relative_surprise']=z.surprise-z.groupby(['horizon','lookback','confirm_date']).surprise.transform('mean')
    z.to_parquet(OUT/'forecast_panel.parquet',index=False)
    for (h,w),hs in z.groupby(['horizon','lookback']):
        primary=hs[hs.high_turn&hs.peer_today.gt(0)&hs.confirm_price.ge(0)&hs.category.ne('unknown')].copy()
        scopes=[('all',primary)]+[(str(y),g) for y,g in primary.groupby(primary.confirm_date.dt.year)]+[('2022_2024',primary[primary.confirm_date.dt.year.le(2024)]),('2025_2026',primary[primary.confirm_date.dt.year.ge(2025)])]
        for scope,s in scopes:
            for signal in ['relative_surprise','surprise']:
                s=s.assign(signal=s[signal])
                for minimum in [2,1]:
                    for coverage in ['available','all_peers_observed']:
                        q=s.copy()
                        if coverage=='all_peers_observed':q.loc[~(q.confirm_coverage.eq(1)&q.future_coverage.eq(1)),['next5','median5']]=np.nan
                        for metric in ['next5','median5']:
                            v=contrasts(q,metric,minimum);lo,hi=ci(v)
                            rows.append(dict(horizon=h,lookback=w,scope=scope,signal=signal,minimum=minimum,coverage=coverage,metric=metric,days=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
        reg.extend(regress(primary,h,w))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False);reg=pd.DataFrame(reg);reg.to_csv(OUT/'regressions.csv',index=False)
    return summary,reg

def regress(s,h,w):
    import statsmodels.api as sm
    s=s.copy();s['low_surprise']=s.relative_surprise.lt(0).astype(float);s['confirm_price2']=s.confirm_price**2;s['date']=s.confirm_date
    controls=['confirm_price','confirm_price2']+FEATURES
    s=s.dropna(subset=['next5','relative_surprise']+controls)
    values,iterations=two_way_within(s,['next5','low_surprise']+controls)
    groups=np.column_stack([pd.factorize(s.date)[0],pd.factorize(s.sector)[0]]);rows=[]
    for name,cols in [('confirmed_price_held',['low_surprise']),('confirmation_and_origin_controls',['low_surprise']+controls)]:
        fit=sm.OLS(values.next5,values[cols]).fit(cov_type='cluster',cov_kwds={'groups':groups});lo,hi=fit.conf_int().loc['low_surprise']
        rows.append(dict(horizon=h,lookback=w,model=name,coef=fit.params['low_surprise'],ci_low=lo,ci_high=hi,rows=len(s),iterations=iterations))
    return rows

def report(summary,reg,cal,audit):
    lines=['# 换手比正常预期更低，是否有额外收益？','','研究日期2026-11-14；行情截至2026-11-12。沿用2022—2026年10%组固定原始同业与延迟确认价格目标。不下载或修改实盘策略数据。','',
    '## 先预测换手变化，再计算偏离','','K_h为确认期间平均log(T_future/T_origin)，定义同上一轮。每月首日冻结模型，训练只使用确认日期严格早于该月首日的行业日，输入只用起始信号收盘已知的V、收盘位置、当日收益、过去20日收益/波动、滞后规模、大单代理及行业虚拟变量。模型为普通最小二乘线性回归，标准化均值/标准差和行业编码仅在训练样本拟合。',
    '主训练窗口252个市场交易日，504日作敏感性；至少126个不同起始日期才预测。训练不足整窗时使用现有历史，未满足126日则不出信号，因此2022年只覆盖后段。没有用后续价格收益拟合换手模型，也没有据价格收益挑模型参数。','',
    r'$$E_{g,t,h}=K_{g,t,h}-\widehat K_{g,t,h},\qquad E^{rel}_{g,t,h}=E_{g,t,h}-\frac1{G_{t,h}}\sum_{j=1}^{G_{t,h}}E_{j,t,h}.$$','',
    '主信号E_rel在确认收盘后计算，中心化使用同日全体模型覆盖且确认换手已知的行业，而非只用候选组。E_rel<0表示相对同日市场，换手比模型预期更低；它可能仍比起始日更高，不能一概称实际缩量。E原值作敏感性。',
    '这个预测本身不识别资金身份。K与起始V共享当日换手项，负关联不能单独证明经济均值回归；预测误差检验只回答历史上能否预测该定义下的变化。普通回归可能错设，残差只能叫相对这个模型的偏离，不等于真实市场意外。','',
    '## 预测是否优于简单基准','','模型预测与起始时已知的行业训练均值、零变化基准比较；R²相对行业训练均值定义为1−SSE_model/SSE_sector。所有评估为逐月未见标签的滚动历史预测，但规则已经由研究者在探索过的历史上设计，**不是策略真正样本外**。','','| 确认天数 | 训练窗口 | 预测行业日 | RMSE | 行业均值RMSE | 零变化RMSE | 相对行业均值R² | 首个起始日 |','|---|---:|---:|---:|---:|---:|---:|---|']
    for r in cal[cal.scope.eq('all')].itertuples():lines.append(f'| {r.horizon} | {r.lookback} | {r.rows} | {r.rmse:.4f} | {r.sector_baseline_rmse:.4f} | {r.no_change_rmse:.4f} | {r.r2_vs_sector_mean:.3f} | {r.first_origin} |')
    lines+=['','## 主价格检验','','起始仍为高换手上涨，确认时平均价格守住；比较E_rel<0和>=0两组，确认后下一开盘起观察五日。主口径每组至少2个行业，至少1个和确认/目标原始股票全有报价作敏感性。标签先形成再做报价过滤。','','| 等待 | 训练窗 | 配对日 | 较低预期外换手减较高组 | 95%区间 |','|---|---|---:|---:|---|']
    s=summary[summary.scope.eq('all')&summary.signal.eq('relative_surprise')&summary.minimum.eq(2)&summary.metric.eq('next5')&summary.coverage.eq('available')]
    for r in s.itertuples():lines.append(f'| {r.horizon} | {r.lookback} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐年主窗口','','| 等待 | 年份 | 配对日 | 五日价差 | 95%区间 |','|---|---|---:|---:|---|']
    s=summary[summary.scope.ne('all')&summary.lookback.eq(252)&summary.signal.eq('relative_surprise')&summary.minimum.eq(2)&summary.metric.eq('next5')&summary.coverage.eq('available')]
    for r in s.itertuples():lines.append(f'| {r.horizon} | {r.scope} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 控制确认期间涨幅后','','仅比较价格已守住的候选，日期/行业固定效应、日期/行业双向聚类，控制确认收益及其平方和起始特征。生成信号的模型估计不确定性未完整传播到回归区间，系数不是因果效应。','','| 等待 | 训练窗口 | 模型 | 行业日 | 较低偏离组系数 | 95%区间 |','|---|---|---|---:|---:|---|']
    for r in reg.itertuples():lines.append(f'| {r.horizon} | {r.lookback} | {r.model} | {r.rows} | {r.coef:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 边界','','价格比较5000次6个月分块区间，未在每个重采样内重新训练模型，是给定历史预测信号的条件不确定性，非完整建模流程置信区间。训练窗长于分块，历史依赖可能更长；不可过度解读精确区间。多组探索未作校正；2025—2026只是近期历史拆分。','',
    '确认及未来价格从既有固定名单生成，未知不填0，等待收益不计入；行业档案可回填、行业不等于题材，日线没有订单簿和投资者意图。没有可成交、现金分红、费用账本，不编造净收益、年化、夏普、Alpha/Beta、回撤和换手。原ETF策略保持不变。详细预测训练日期见training_audit.csv。']
    (OUT/'换手预期与残差机制验证.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py']}
    protocol=dict(date='2026-11-14',cutoff='2026-11-12',model='OLS, train-only standardization/industry coding, monthly freeze, origin-known features only',primary_lookback=252,sensitivity_lookback=504,minimum_train_dates=126,target='confirmation mean log turnover change',price_test='market-centered surprise<0 vs>=0 among origin high-turn-up and confirmed price held; entry next open, future5',limitations='exploratory historical design, generated-signal uncertainty not fully propagated, not genuine strategy OOS')
    if not (OUT/'protocol.json').exists():(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    z=pd.read_parquet(BASE/'confirmation_panel.parquet')
    calendar=pd.DatetimeIndex(pd.to_datetime(json.loads((ROOT/'data/limitup_flow/history_manifest.json').read_text(encoding='utf-8'))['dates']))
    parts=[];audits=[]
    for window in [252,504]:
        p,a=rolling_forecast(z,calendar,window);parts.append(p);audits.append(a);print('FORECAST WINDOW',window,'rows',len(p),flush=True)
    forecasts=pd.concat(parts,ignore_index=True);audit=pd.concat(audits,ignore_index=True);audit.to_csv(OUT/'training_audit.csv',index=False)
    cal=calibration(forecasts);summary,reg=analyze(forecasts,calendar[calendar.year>=2022]);report(summary,reg,cal,audit)
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in protected.items())
    checks=dict(prediction_rows=len(forecasts),monthly_models=len(audit),strict_past_training=bool(pd.to_datetime(audit.train_max_confirmation).lt(pd.to_datetime(audit.first_origin)).all()),live_hashes_unchanged=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(cal[cal.scope.eq('all')].round(6).to_string(index=False));print(summary[summary.scope.eq('all')&summary.signal.eq('relative_surprise')&summary.minimum.eq(2)&summary.metric.eq('next5')&summary.coverage.eq('available')].round(6).to_string(index=False));print(reg.round(6).to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
