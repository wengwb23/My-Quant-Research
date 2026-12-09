"""Issuer guidance versus pre-announcement broker estimates: small archival pilot."""
import sys,json
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_expectations import forecasts
from research_etf_frozen_validation import context

OUT=ROOT/'research/results/research_etf_earnings_surprise_results'

def main():
 protocol=dict(created=datetime.now().astimezone().isoformat(),sample='Existing three stocks with complete 2019-2026 broker data; annual issuer guidance only, fiscal Q4 vs same-year broker target. Ex-post coverage sample, not whole-sector ETF evidence.',definition='At least2 brokers, latest report per broker in preceding180 days, report_date<=announcement-lag. Same-day duplicate broker predictions median. Broker np and issuer bounds in10000CNY. Consensus median across brokers. Positive surprise if entire issuer interval above consensus; negative if entire interval below; within otherwise.',timing='lag1 primary; lag5 and20 calendar days sensitivity. Earliest observed issuer announcement per stock/fiscal year; only first_ann_date==ann_date and update_flag==0 when provided. Archive revisions and net-profit accounting-basis ambiguities not fully audited.',returns='Entry close first market session strictly after announcement, exit20/60 market sessions later. Prior20 ends strictly before announcement. Stock price return minus CSI300ETF price return; not regression Alpha, no cost or execution feasibility claim.',regime='Industry representatives from latest historical monthly signal before announcement, signal age<=45days; B20 at last session strictly before announcement on that fixed basket. Proxy event-time breadth, not reconstructed exact daily eligible pool.',statistics='Group descriptive event means, bootstrap5000 resampling announcement months as clusters. Many comparisons, no familywise correction. No claim of tradable effect or live change.')
 path=OUT/'protocol.json'
 if not path.exists():path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 base,groups,px,_=context();dates=px.index
 source=ROOT/'research/results/research_etf_three_drivers_v2_results'
 price=pd.read_parquet(source/'stock_prices.parquet').pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
 f=forecasts();rows=[];rejected=[]
 for path in sorted((OUT/'raw').glob('*_forecast.parquet')):
  code=path.name.split('_')[0];g=pd.read_parquet(path)
  for col in ['ann_date','end_date','first_ann_date']:g[col]=pd.to_datetime(g[col],errors='coerce')
  g=g[g.end_date.dt.strftime('%m%d').eq('1231')].sort_values('ann_date').drop_duplicates('end_date',keep='first')
  for r in g.itertuples():
   if r.ann_date!=r.first_ann_date or str(r.update_flag) not in ['0','0.0']:
    rejected.append(dict(code=code,ann_date=str(r.ann_date),reason='Not verified first unamended row'));continue
   lo=pd.to_numeric(r.net_profit_min,errors='coerce');hi=pd.to_numeric(r.net_profit_max,errors='coerce')
   if not np.isfinite([lo,hi]).all() or lo>hi:continue
   before=int(dates.searchsorted(r.ann_date,side='left'))-1;entry=int(dates.searchsorted(r.ann_date,side='right'))
   if before<20 or entry+20>=len(dates):continue
   available=np.flatnonzero(base.signal.lt(r.ann_date).to_numpy())
   if not len(available):continue
   j=available[-1]
   if (r.ann_date-base.iloc[j].signal).days>45:continue
   basket=groups[j].index;b=float((px.iloc[before][basket]/px.iloc[before-20][basket]-1).gt(0).mean())
   target=f'{r.end_date.year}Q4';stock=f[f.ts_code.eq(code)&f.quarter.eq(target)]
   for lag in [1,5,20]:
    cutoff=r.ann_date-pd.Timedelta(days=lag)
    estimates=stock[stock.date.le(cutoff)&stock.date.ge(cutoff-pd.Timedelta(days=180))].sort_values('date').drop_duplicates('org_name',keep='last')
    if len(estimates)<2:continue
    e=float(estimates['np'].median());middle=(lo+hi)/2;den=abs(middle)+abs(e)
    record=dict(code=code,announcement=r.ann_date,period=r.end_date,lag=lag,brokers=len(estimates),latest_report=estimates.date.max(),guidance_low=lo,guidance_high=hi,consensus=e,surprise=2*(middle-e)/den if den else 0.,state='above' if lo>e else 'below' if hi<e else 'within',breadth=b,low=b<.7,entry=dates[entry])
    prior=price.iloc[before][code]/price.iloc[before-20][code]-1;market_prior=px.iloc[before]['510300.SH']/px.iloc[before-20]['510300.SH']-1
    record['pre20']=prior-market_prior
    for horizon in [20,60]:
     end=entry+horizon
     record[f'post{horizon}']=price.iloc[end][code]/price.iloc[entry][code]-px.iloc[end]['510300.SH']/px.iloc[entry]['510300.SH'] if end<len(dates) else np.nan
    rows.append(record)
 z=pd.DataFrame(rows);assert len(z)>0
 assert (z.latest_report<=z.announcement-pd.to_timedelta(z.lag,unit='D')).all()
 assert (z.entry>z.announcement).all()
 assert not z.duplicated(['code','period','lag']).any()
 assert (z.loc[z.state.eq('above'),'guidance_low']>z.loc[z.state.eq('above'),'consensus']).all()
 assert (z.loc[z.state.eq('below'),'guidance_high']<z.loc[z.state.eq('below'),'consensus']).all()
 z.to_parquet(OUT/'events.parquet',index=False);pd.DataFrame(rejected).to_json(OUT/'rejected.json',orient='records',force_ascii=False,indent=2)
 rng=np.random.default_rng(2026111363);summaries=[]
 for lag in [1,5,20]:
  for scope,s in [('all',z[z.lag.eq(lag)]),('low',z[z.lag.eq(lag)&z.low])]:
   for state,g in s.groupby('state'):
    for outcome in ['pre20','post20','post60']:
     valid=g.dropna(subset=[outcome]).copy();valid['month']=valid.announcement.dt.to_period('M').astype(str)
     groups_=[a[outcome].to_numpy() for _,a in valid.groupby('month')];k=len(groups_)
     if k>=2:
      sums=np.array([a.sum() for a in groups_]);counts=np.array([len(a) for a in groups_]);ix=rng.integers(0,k,(5000,k));boot=sums[ix].sum(1)/counts[ix].sum(1);bounds=np.quantile(boot,[.025,.975])
     else:bounds=[np.nan,np.nan]
     summaries.append(dict(lag=lag,scope=scope,state=state,outcome=outcome,events=len(valid),months=k,mean=valid[outcome].mean(),ci_low=bounds[0],ci_high=bounds[1]))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False)
 lines=['# 公司业绩预告相对事前券商预测：初步检验','','本轮新增下载神华16、分众16、宁德时代11条公司业绩预告，含年报和中报等，实际可匹配的年度事件见下表。沿用三只股票已有历史券商预测，没有冒充扩大行业覆盖。','','公司区间最低值高于公告前券商预测中位数，称above；区间最高值低于预测，称below；否则within。只比较同一个年度、全年净利润，并统一到万元。每事件至少两家券商，预测距截点不超过180天。公告后的预测不能进入比较。','','主定义取公告前1个日历日可见的预测，5/20日为敏感性；只保留首次且未标记修订的年度公告。公司预告与券商np利润口径仍需逐条对原始研报核对，因此暂称区间相对预测的差异，不能宣称已获得严格同口径盈利意外。','','入场是公告日之后首个交易日收盘，再持有20或60个市场交易日；此前20日结束于严格早于公告的交易日。收益减同期沪深300ETF价格收益，未扣费用，不是Alpha，也未核查停牌或涨跌停可成交性。','','| 预测延迟 | 市场范围 | 公告位置 | 收益窗口 | 事件 | 公告月份 | 均值 | 95%区间 |','|---|---|---|---|---:|---:|---:|---|']
 for r in summary.itertuples():lines.append(f'| {r.lag}日 | {r.scope} | {r.state} | {r.outcome} | {r.events} | {r.months} | {r.mean:.2%} | [{r.ci_low:.2%}, {r.ci_high:.2%}] |')
 lines+=['','区间按公告月份聚类重采样5000次；同一公司事件和60日窗口仍可能相关，少量月份无法支撑可靠推断，多重检验未校正。低广度采用公告前最近已知月度行业代表计算，属于事件日代理，非逐日完整股票池。','','原始研报存在历史回填，first_ann_date与update_flag也不等于不可改写的历史档案；事后选择的三只高覆盖股票不能外推到ETF全市场。没有执行组合，因此不计算伪造净值、夏普或换手等策略指标。现有策略与每日看板保持不变。','','来源：[Tushare业绩预告](https://tushare.pro/wctapi/documents/45.md)、[卖方盈利预测](https://tushare.pro/wctapi/documents/292.md)。']
 lines+=['','## 结论','','主定义仅8个可匹配年度事件，高于预测区间的事件只有1个；低于预测的2个事件还发生在同一个公告月份。它们不足以比较高于、低于预期的收益差，也不足以识别低广度条件的额外作用。样本内单次正收益不作为策略收益展示。','','未标记首次公告或存在修订的记录被排除，也意味着样本选择可能不随机；不能为了扩大样本把修订后的数字放回首次公告日。年度预告与年度券商预测可比，但不能把上半年预告直接拿去对比全年预测来增加事件。','','本轮取得的是可核查的匹配流程和明确的数据缺口，没有确认“盈利超预期能解决低广度选行业”。下一步必须增加事前券商预测覆盖、核对归母利润口径并审查公告历史版本。公司预告数据库扩容单独保存在data/earnings_guidance/，不能替代缺少的事前市场预期。']
 (OUT/'业绩预告与事前预期.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(known_forecast_dates=True,unique_primary_events=int(z[z.lag.eq(1)].shape[0]),stocks=int(z.code.nunique()),live_changed=False),indent=2),encoding='utf-8')
 print(summary.query('lag==1').round(5).to_string(index=False));print(z[z.lag.eq(1)][['code','announcement','state','consensus','guidance_low','guidance_high','pre20','post20']].round(4).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
