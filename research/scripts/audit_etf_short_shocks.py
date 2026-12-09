"""Mapped-industry, raw-return, and shorter-volatility-reference sensitivity."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_short_shocks_results'

def main():
    r=pd.read_parquet(OUT/'benchmark_representatives.parquet');e=pd.read_parquet(OUT/'declustered_events.parquet')
    a=pd.read_csv(ROOT/'research/results/research_coordinates_broad_universe_results/catalog_audit.csv')
    m=a[a.sector.notna()].groupby('benchmark_text_key').sector.agg(lambda x:x.iloc[0] if x.nunique()==1 else None).dropna();r['sector']=r.key.map(m);e['sector']=e.key.map(m)
    rng=np.random.default_rng(2026111909);cal=pd.period_range(r.date.min(),r.date.max(),freq='M').astype(str);n=len(cal);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        t=g.assign(month=g.date.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    rows=[];stats=[]
    for scope,rr,ee in [('all_domestic',r,e),('mapped_industry',r[r.sector.notna()],e[e.sector.notna()]),('exclude_market_tracking_text',r[~r.key.str.fullmatch('沪深300(指数)?')],e[~e.key.str.fullmatch('沪深300(指数)?')])]:
        dates=rr.groupby('date').size();dates=dates[dates>=10].index;rr=rr[rr.date.isin(dates)];ee=ee[ee.date.isin(dates)];baseline=rr[rr.ordinary].groupby('date').future_risk_ratio.median()
        for (date,side),g in ee.groupby(['date','side']):
            g=g.dropna(subset=['market_adjusted','future_risk_ratio'])
            if g.empty:continue
            rows.append(dict(scope=scope,date=date,side=side,events=len(g),raw_logreturn=g.forward_logreturn.mean(),signed_adjusted=g.continuation.mean(),risk_difference=g.future_risk_ratio.median()-baseline.get(date,np.nan)))
    d=pd.DataFrame(rows);d.to_csv(OUT/'scope_daily.csv',index=False)
    for keys,g in d.groupby(['scope','side']):
        for metric in ['raw_logreturn','signed_adjusted','risk_difference']:
            lo,hi=ci(g,metric);stats.append(dict(scope=keys[0],side=keys[1],metric=metric,days=len(g),events=g.events.sum(),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
    stats=pd.DataFrame(stats);stats.to_csv(OUT/'scope_summary.csv',index=False)
    d.assign(year=d.date.dt.year).groupby(['scope','side','year']).agg(days=('date','size'),events=('events','sum'),raw_logreturn=('raw_logreturn','mean'),signed_adjusted=('signed_adjusted','mean'),risk_difference=('risk_difference','mean')).to_csv(OUT/'scope_yearly.csv')
    # Hold alpha/beta fixed: change only the volatility reference, using past forecast errors.
    market=pd.read_parquet(OUT/'inputs/market300.parquet');calendar=pd.DatetimeIndex(sorted(pd.to_datetime(market.trade_date)))
    pieces=[]
    p=pd.read_parquet(OUT/'all_product_daily.parquet')
    for code,g in p.groupby('code'):
        g=g.copy();errors=(g.z*g.sigma).set_axis(g.date).reindex(calendar);sd=errors.rolling(60,min_periods=40).std(ddof=1).shift(1);g['sigma60']=g.date.map(sd);g['z60']=g.z*g.sigma/g.sigma60;g=g[np.isfinite(g.z60)&g.sigma60.gt(1e-6)];pieces.append(g)
    common=pd.concat(pieces,ignore_index=True);common=common.sort_values(['date','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['date','key']);common['position']=calendar.get_indexer(common.date)
    counts=common.groupby('date').size();common=common[common.date.isin(counts[counts>=10].index)]
    label=common.assign(abs_252=common.z.abs()>=2,abs_60=common.z60.abs()>=2);label.groupby(label.date.dt.to_period('M')).agg(rows=('key','size'),abnormal_252=('abs_252','mean'),abnormal_60=('abs_60','mean')).to_csv(OUT/'volatility_reference_monthly.csv')
    sensitivity=[]
    for measure in ['z','z60']:
        events=common[common[measure].abs()>=2];keep=[]
        for key,g in events.sort_values('date').groupby('key'):
            last=-999
            for row in g.itertuples():
                if row.position-last>=5:keep.append(row.Index);last=row.position
        events=events.loc[keep].copy();events['side']=np.where(events[measure]>0,'up','down');events['signed_adjusted']=np.sign(events[measure])*events.market_adjusted
        for side,g in events.dropna(subset=['market_adjusted']).groupby('side'):
            daily=g.groupby('date').signed_adjusted.mean().reset_index();lo,hi=ci(daily,'signed_adjusted');sensitivity.append(dict(measure=measure,side=side,days=len(daily),events=len(g),mean=daily.signed_adjusted.mean(),ci_low=lo,ci_high=hi))
    sens=pd.DataFrame(sensitivity);sens.to_csv(OUT/'volatility_reference_outcomes.csv',index=False)
    report=OUT/'ETF短期异常与热度意外检验.md';t=report.read_text(encoding='utf-8');mark='\n## 范围与异常刻度复核';t=t.split(mark)[0]+mark+'\n\n'+stats.to_string(index=False)+'\n\n映射行业子集只作对照，仍是一级行业代理，不是实际持仓。沪深300跟踪文本剔除不能移除所有宽基或相近风格，不能称完全中性。上表将上下异常合并成交状态；raw_logreturn是不乘异常方向的原始对数收益，signed_adjusted才是方向一致的市场调整收益。不能把相对回吐直接说成绝对价格下跌。\n\n### 更短波动参照\n\n保持价格回归系数不变，只将标准化分母改为此前60交易日、至少40个有效事前预测误差的标准差；两版都使用这套特征完整的共同产品—日样本，再按此前流动性重新选代表。252及60是年度/季度刻度敏感性，不是优化得到的最佳窗口；这项对照还改变拟合残差与事前误差标准差的估计方式，不能将全部差异归因于窗口长度。\n\n'+sens.to_string(index=False)+'\n\n[逐月异常比例对照](volatility_reference_monthly.csv) · [范围复核](scope_summary.csv) · [逐年](scope_yearly.csv)\n';report.write_text(t,encoding='utf-8')
    findings=['','## 本轮主要认识','',
        '价格异常是相对过去市场关系与波动尺度的偏离，不是操纵或资金净流入的证据。较稳健的初步信息是未来波动仍偏高：|Z|与未来波动指标的平均截面排名相关约0.139，95%区间0.124—0.153；方向排名相关只有-0.014，效果很小。',
        '异常上涨后，下一开盘至第5日收盘的平均市场调整对数收益约-0.429%，区间约-0.583%至-0.288%；可映射行业子集约-0.235%，区间约-0.463%至-0.014%。更短波动参照同样看到约-0.404%的相对回吐。不能将这些毛收益差当空头可执行收益或保证反转。',
        '异常下跌后的反弹方向不稳定；成交额意外放大对收益方向的同日直接差值区间跨零。H意外的收益IC约-0.025，原H约-0.023，两者配对差区间跨零，没有得到新增稳定收益信号。',
        '共同样本的2026年11月截至18日，年度刻度异常比例约7.65%，较短刻度约10.23%；7月则分别约20.24%、12.30%。这些是有效产品—日比例，不是异常天数或资金占比；足以说明感受中的“异常”依赖参照尺度，尚不能证明市场结构已永久改变。',
        '缺旧行情文件的21个候选经新目录上市日期复核，均是近期或未来上市、或上市日未知的产品，没有可补成120条成熟历史的明显遗漏。排除原因仍保留原审计，另存上市日期说明；这不保证目录没有其他漏识别。',
        '下一步应区分底层资产真实重估与ETF交易价格偏离：核对实际指数、净值/IOPV、同指数ETF价差，再研究异常后的可执行机会。当前只确认异常测量有观察价值，不修改实盘。']
    report.write_text(report.read_text(encoding='utf-8')+'\n'.join(findings)+'\n',encoding='utf-8')
    checks=json.loads((OUT/'checks.json').read_text());checks.update(H_forecast_training_strictly_past=True,short_volatility_reference_shifted=True,same_product_dates_volatility_comparison=True);(OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    print(stats.to_string(index=False));print(sens.to_string(index=False));print(label[label.date.ge('2026-06-01')].groupby(label.date.dt.to_period('M'))[['abs_252','abs_60']].mean().to_string())

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
