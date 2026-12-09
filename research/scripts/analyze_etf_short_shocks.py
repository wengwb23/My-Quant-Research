"""Daily shock diagnostics and strictly historical H innovations, without strategy tuning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_short_shocks_results'

def main():
    reps=pd.read_parquet(OUT/'benchmark_representatives.parquet');events=pd.read_parquet(OUT/'declustered_events.parquet');coverage=json.loads((OUT/'coverage.json').read_text(encoding='utf-8'))
    counts=reps.groupby('date').size();valid=counts[counts>=10].index;reps=reps[reps.date.isin(valid)];events=events[events.date.isin(valid)]
    cal=pd.period_range(coverage['first'],coverage['last'],freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111908)
    ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        if g[col].notna().sum()<12:return np.nan,np.nan
        t=g.assign(month=g.date.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    daily=[]
    ordinary=reps[reps.ordinary].groupby('date').future_risk_ratio.median()
    for (date,side,active),g in events.groupby(['date','side','unexpected_activity']):
        mature=g[g.market_adjusted.notna()&g.future_risk_ratio.notna()]
        if mature.empty:continue
        base=ordinary.get(date,np.nan)
        daily.append(dict(date=date,side=side,unexpected_activity=active,n=len(mature),continuation=mature.continuation.mean(),risk=mature.future_risk_ratio.median(),risk_minus_ordinary=mature.future_risk_ratio.median()-base))
    d=pd.DataFrame(daily);d.to_csv(OUT/'daily_event_metrics.csv',index=False);ss=[]
    for keys,g in d.groupby(['side','unexpected_activity']):
        for metric in ['continuation','risk','risk_minus_ordinary']:
            lo,hi=ci(g,metric);ss.append(dict(side=keys[0],unexpected_activity=keys[1],metric=metric,days=len(g),events=g.n.sum(),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
    summary=pd.DataFrame(ss);summary.to_csv(OUT/'event_summary.csv',index=False)
    d.assign(year=d.date.dt.year).groupby(['side','unexpected_activity','year']).agg(days=('date','size'),events=('n','sum'),continuation=('continuation','mean'),risk_minus_ordinary=('risk_minus_ordinary','mean')).to_csv(OUT/'event_yearly.csv')
    paired=[]
    for side,g in d.groupby('side'):
        for metric in ['continuation','risk_minus_ordinary']:
            w=g.pivot(index='date',columns='unexpected_activity',values=metric).dropna()
            if True not in w or False not in w:continue
            x=(w[True]-w[False]).rename('difference').reset_index();lo,hi=ci(x,'difference');paired.append(dict(side=side,metric=metric,days=len(x),difference=x.difference.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(paired).to_csv(OUT/'activity_pair_contrasts.csv',index=False)
    ic=[]
    for date,g in reps.groupby('date'):
        g=g.dropna(subset=['market_adjusted','future_risk_ratio'])
        if len(g)<10:continue
        ic.append(dict(date=date,n=len(g),direction_IC=g.z.corr(g.market_adjusted,method='spearman'),risk_IC=g.z.abs().corr(g.future_risk_ratio,method='spearman')))
    ic=pd.DataFrame(ic);ic.to_csv(OUT/'continuous_daily_IC.csv',index=False);isum=[]
    for metric in ['direction_IC','risk_IC']:
        lo,hi=ci(ic,metric);isum.append(dict(metric=metric,days=len(ic),mean=ic[metric].mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(isum).to_csv(OUT/'continuous_IC_summary.csv',index=False)
    # Forecast H from its own known prior value; no return-trained or future-H signal.
    f=pd.read_parquet(ROOT/'research/results/research_heat_memory_mechanism_results/sector_features.parquet').sort_values(['sector','signal']);f['ordinal']=f.period.map(lambda q:pd.Period(q,'W-FRI').ordinal)
    lag=f[['sector','signal','ordinal','H']].copy();lag.ordinal+=1;lag=lag.rename(columns={'signal':'lag_signal','H':'lag_H'});f=f.merge(lag,on=['sector','ordinal'],validate='one_to_one').sort_values(['sector','signal']);pred=[]
    for sector,g in f.groupby('sector'):
        for row in g.itertuples():
            train=g[g.signal.lt(row.signal)&g.signal.ge(row.signal-pd.Timedelta(weeks=52))]
            if len(train)<26:continue
            X=np.column_stack([np.ones(len(train)),train.lag_H]);b=np.linalg.lstsq(X,train.H,rcond=None)[0];res=train.H-X@b;sd=np.sqrt(np.sum(res**2)/(len(train)-2))
            if sd<=1e-9:continue
            expected=b[0]+b[1]*row.lag_H
            pred.append(dict(date=row.signal,sector=sector,H=row.H,expected_H=expected,H_surprise=(row.H-expected)/sd,phi=b[1],train_n=len(train),train_last=train.signal.max()))
    h=pd.DataFrame(pred);rr=pd.read_parquet(ROOT/'research/results/research_coordinates_broad_universe_results/sector_equal_panel.parquet')[['signal','sector','next_return']].rename(columns={'signal':'date'});h=h.merge(rr,on=['date','sector'],validate='one_to_one');assert (h.train_last<h.date).all();h.to_csv(OUT/'H_innovation_panel.csv',index=False)
    hm=[]
    for date,g in h.groupby('date'):
        if len(g)<6:continue
        for m in ['H','expected_H','H_surprise']:hm.append(dict(date=date,measure=m,n=len(g),return_IC=g[m].corr(g.next_return,method='spearman')))
    hm=pd.DataFrame(hm);hm.to_csv(OUT/'H_innovation_weekly.csv',index=False);hs=[]
    for measure,g in hm.groupby('measure'):
        lo,hi=ci(g,'return_IC');hs.append(dict(measure=measure,weeks=len(g),mean=g.return_IC.mean(),ci_low=lo,ci_high=hi))
    hs=pd.DataFrame(hs);hs.to_csv(OUT/'H_innovation_summary.csv',index=False)
    a=hm.pivot(index='date',columns='measure',values='return_IC').dropna();delta=(a.H_surprise-a.H).rename('difference').reset_index();lo,hi=ci(delta,'difference');pd.DataFrame([dict(comparison='H_surprise-H',weeks=len(delta),difference=delta.difference.mean(),ci_low=lo,ci_high=hi)]).to_csv(OUT/'H_innovation_paired.csv',index=False)
    recent=reps[reps.date.ge('2026-06-01')].groupby('date').agg(groups=('key','size'),abnormal_fraction=('abnormal','mean'),activity_fraction=('unexpected_activity','mean'));recent.to_csv(OUT/'recent_market.csv')
    latest=reps[reps.date.eq(reps.date.max())].copy();latest['abs_z']=latest.z.abs();names=pd.read_csv(OUT/'catalog_audit.csv')[['code','name']];latest.nlargest(20,'abs_z').merge(names,on='code',validate='one_to_one').to_csv(OUT/'latest_unusual_examples.csv',index=False)
    (OUT/'inference_coverage.json').write_text(json.dumps(dict(minimum_groups_per_date=10,first_date=str(reps.date.min().date()),last_date=str(reps.date.max().date()),groups=int(reps.key.nunique()),ETF_representatives=int(reps.code.nunique()),eligible_days=len(valid),H_innovation_weeks=int(hm.date.nunique()),H_innovation_first=str(hm.date.min().date())),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    axs[0,0].plot(recent.index,recent.abnormal_fraction*100,lw=.8,label='异常涨跌');axs[0,0].plot(recent.index,recent.activity_fraction*100,lw=.8,label='成交额异常活跃');axs[0,0].legend();axs[0,0].set_ylabel('基准文本代表占比（%）');axs[0,0].set_title('2026年6月以来：异常发生面，不是资金流向')
    for ax,metric,title,factor in [(axs[0,1],'continuation','异常后5日：方向一致的市场调整收益',100),(axs[1,0],'risk_minus_ordinary','异常后5日：波动相对普通日参照的增量',1)]:
        q=summary[summary.metric.eq(metric)].sort_values(['side','unexpected_activity']);xx=np.arange(len(q));ax.errorbar(xx,q['mean']*factor,yerr=[(q['mean']-q.ci_low)*factor,(q.ci_high-q['mean'])*factor],fmt='o',capsize=4);ax.axhline(0,c='gray',lw=1);ax.set_xticks(xx,[('下跌' if r.side=='down' else '上涨')+('\n成交额意外放大' if r.unexpected_activity else '\n其他成交状态') for r in q.itertuples()],fontsize=8);ax.set_title(title,fontsize=10)
    axs[1,1].errorbar(range(len(hs)),hs['mean'],yerr=[hs['mean']-hs.ci_low,hs.ci_high-hs['mean']],fmt='o',capsize=4);axs[1,1].set_xticks(range(len(hs)),hs.measure,fontsize=9);axs[1,1].axhline(0,c='gray',lw=1);axs[1,1].set_title('周度H：可预期部分与意外部分的收益信息',fontsize=10)
    fig.suptitle('日线异常诊断：滞后模型、同指数文本去重、事件间隔5交易日\n区间为6日历月区块；毛收益描述，非账户回测',fontsize=11);fig.savefig(OUT/'short_shock_diagnostics.png',dpi=155);plt.close(fig)
    lines=['# ETF短期异常：方向、波动风险与热度意外','',
        '## 数据与覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '全目录由旧ETF目录及新取交易所基金L/D快照合并；历史保留退市产品；IPO/历史不足不填补。21个候选缺旧历史文件，182个缺足够历史或有效特征，明确排除。市场/日线有效截至2026-11-18，11-19接口未返回有效数据，不声称已验证11-19行情。价格预测模型并非只在原20行业运行。','',
        '统计以同基准文本代表进行，按信号前60日平均成交额选择；文本去重不是认证指数代码去重。宽基、主题和不能唯一映射一级行业的境内股票ETF均保留。每日至少10个有效代表才做截面推断，最古早的小池仍保留在覆盖审计；不把1185产品视为1185个独立市场。',
        '当前目录不是不可修改的历史版本。合并新目录、退市历史、未来端点缺失和跨境文本识别仍有偏差风险。新近3个交易日不足以组成成熟5日真正样本外。','',
        '## 公式与异常定义','',
        '令r_i,t=log(复权收盘_t/复权收盘_t-1)，m_t为沪深300价格指数同日对数收益。仅用t前252个市场交易日、至少120条有效联合观测，估计r_i=a+b*m+epsilon。Z_i,t=(r_i,t-a_hat-b_hat*m_t)/sigma_hat，sigma为训练样本回归残差自由度校正标准差。系数与sigma全部滞后一天。指数是价格收益、ETF为复权价格，分红口径存在差异；残差还包含行业、风格和消息，不能称纯主力或纯ETF错价。',
        'Z>=2定义异常上涨，Z<=-2异常下跌；|Z|<=1为普通参照。2是固定诊断刻度，不是优化的交易阈值，也不假设金融收益正态。另令x=log(ETF成交额)，以前252日估计x_t=c+phi*x_t-1+u_t；U=(x_t-c_hat-phi_hat*x_t-1)/sd_hat，U>2视为成交额意外放大。ETF成交额并非股票换手率，不代表净资金流入，基金规模和交易制度变化仍会影响它。',
        '下一日开盘至第5日收盘对数收益减信号当日beta×沪深300相同持有时段对数收益，称市场调整收益，不是账户alpha；乘Z符号后，正值表示延续、负值表示回吐。未来波动指标是未来5日固定信号系数残差的均方根/训练sigma，不是投资组合波动率。','',
        '## 事件结果','',summary.to_string(index=False),'',
        '事件按基准文本组首次异常后冷却5个交易日，即使未来标签缺失也先执行冷却，防止按可观察收益挑事件。结果先逐日汇总，区块重采样按日期而非把同日ETF当独立事件。risk_minus_ordinary与同日普通代表的未来波动比例中位数比较；这是描述对照，尚未匹配行业、原波动率和beta。',
        '不同成交状态出现日期不同，额外作用用下表同日期直接差值判断，不直接相减不同日期均值。','',pd.DataFrame(paired).to_string(index=False),'',
        '## 全截面连续证据','',pd.DataFrame(isum).to_string(index=False),'',
        '## 继续拆解H：可预期热度与新意外','',
        '行业H使用原同口径股票特征；每个行业在当前信号之前52自然周、至少26对有效相邻周，估计H_t=a+phi*H_t-1+e_t。当前预期值使用上一周H；意外值=(当前H-预期H)/训练残差标准差。不用未来热度构造当前信号，也不用未来收益训练。滚动模型只是统计预期，不识别资金意图。当前H、预期H和意外H严格同周同行业比较。','',hs.to_string(index=False),'',
        '![异常与热度诊断](short_shock_diagnostics.png)','',
        '## ETF价格异常还可能是什么','',
        'ETF场内交易价格可能偏离净值，IOPV也只是参考；日线残差不能区分行业重估、市场风格、短期交易压力和折溢价。需要实际指数/持仓收益、净值、IOPV及盘中价差进一步辨别；本轮不把未知折溢价填0。[深交所官方投资者教育说明](https://www.szse.cn/www/investor/warning/t20210122_584364.html)。',
        '置信区间5000次6日历月循环区块重采样，历史多轮探索未做全路径多重校正。纯日线诊断未模拟费用、现金、整手、涨跌停可成交或持仓换手，不能当策略年化/夏普/alpha/beta/回撤结果。实盘规则及看板不变。','',
        '[目录审计](catalog_audit.csv) · [逐年覆盖](coverage_yearly.csv) · [逐年事件](event_yearly.csv) · [成交意外配对](activity_pair_contrasts.csv) · [H意外配对](H_innovation_paired.csv) · [最新异常例子](latest_unusual_examples.csv)']
    (OUT/'ETF短期异常与热度意外检验.md').write_text('\n'.join(lines),encoding='utf-8');print(summary.to_string(index=False));print(pd.DataFrame(isum).to_string(index=False));print(hs.to_string(index=False));print(pd.DataFrame(paired).to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
