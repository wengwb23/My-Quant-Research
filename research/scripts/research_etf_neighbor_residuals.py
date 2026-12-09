"""Cross-index nearest neighbors before/after frozen prior common-factor projections."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_neighbor_residuals_results'

def safe_corr(x,y):
 if np.std(x)<=1e-12 or np.std(y)<=1e-12:return np.nan
 return np.corrcoef(x,y)[0,1]


def main():
 OUT.mkdir(exist_ok=True)
 pairs=pd.read_csv(ROOT/'research/results/research_etf_relative_dynamics_results/cross_index_neighbors.csv',parse_dates=['signal'])
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();cal=cal[cal<=pd.Timestamp('2026-11-13')];prices={}
 for code in sorted(set(pairs.codeA)|set(pairs.codeB)|{'510300.SH','510500.SH'}):
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').adj_close.reindex(cal);prices[code]=np.log(a/a.shift()).to_numpy()
 F=np.column_stack([prices['510300.SH'],prices['510500.SH']-prices['510300.SH']]);cache={};rows=[]
 with threadpool_limits(limits=1):
  for r in pairs.itertuples():
   i=cal.get_loc(r.signal)
   if i<251 or i+60>=len(cal):continue
   trainF=F[i-251:i+1];futureF=F[i+1:i+61]
   if not np.isfinite(trainF).all() or not np.isfinite(futureF).all():continue
   values=[]
   for code in [r.codeA,r.codeB]:
    key=(r.signal,code)
    if key not in cache:
     y=prices[code][i-251:i+1];future=prices[code][i+1:i+61]
     if not np.isfinite(y).all() or not np.isfinite(future).all():cache[key]=None
     else:
      coef=np.linalg.lstsq(np.column_stack([np.ones(len(y)),trainF]),y,rcond=None)[0];past_res=y-trainF@coef[1:];future_res=future-futureF@coef[1:];cache[key]=(past_res[-60:],future_res,future)
    values.append(cache[key])
   if any(v is None for v in values):continue
   a,b=values;pc=safe_corr(a[0],b[0]);fc=safe_corr(a[1],b[1]);raw=safe_corr(a[2],b[2])
   rows.append(dict(signal=r.signal,keyA=r.keyA,keyB=r.keyB,codeA=r.codeA,codeB=r.codeB,prior_raw=r.corr60,prior_residual=pc,future_raw=raw,future_residual=fc))
 e=pd.DataFrame(rows);e.to_csv(OUT/'paired_correlations.csv',index=False);common=e.dropna(subset=['prior_raw','prior_residual','future_raw','future_residual']);d=common.groupby('signal')[['prior_raw','prior_residual','future_raw','future_residual']].median().reset_index();d.to_csv(OUT/'date_medians.csv',index=False);year=d.assign(year=d.signal.dt.year).groupby('year').agg(dates=('signal','size'),prior_raw=('prior_raw','median'),prior_residual=('prior_residual','median'),future_raw=('future_raw','median'),future_residual=('future_residual','median'));year.to_csv(OUT/'yearly.csv')
 cov=dict(source_events=len(pairs),matched_events=len(e),common_complete_events=len(common),undefined_future_residual_corr=int(e.future_residual.isna().sum()),review_dates=d.signal.nunique(),ETFs=len(set(e.codeA)|set(e.codeB)),index_name_groups=len(set(e.keyA)|set(e.keyB)),first=str(d.signal.min().date()),last=str(d.signal.max().date()),data_cutoff='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 跨指数ETF关系：共同市场与剩余联动','',
 '完整保留此前按过去60日相关性选定的近邻，不按未来关系重选。每信号仅用此前252日估计ETF收益对510300、510500-510300的有截距OLS斜率，固定斜率投影过去/未来60日。未来因子收益仅作事后共同波动分解，不用于当时预测或重选。','',
 '## 同日期配对结果','',year.to_markdown(),'','每信号先在其近邻对上取中位数，再跨月中位数；不是全部ETF对的平均关系。收益用复权对数日收益，相关性不说明价差稳定，更不能直接推导可套利。市场/风格代理仍混合行业/估值等风险，残差不是纯Alpha。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '要求信号前252日和后60日全部收益完整，后段缺失只令诊断未知，不在原信号重新选择。对比只在相同观察支持，早期宽基代理历史不足导致剔除。源1282境内股票ETF，跨名称组未全部核验真实指数代码，可能仍含同一经济指数不同名称；不能把高相关全解释为不同产业链关系。','',
 '旧历史不是新样本外；日线共同波动诊断，不是未来收益预测或现金交易策略。无实盘/看板变更，无净账户绩效/费用/融券/滑点仿真，不报告虚构统一回测指标。','',
 '[逐对相关](paired_correlations.csv) · [逐期中位数](date_medians.csv)']
 (OUT/'跨指数共同风险与剩余联动.md').write_text('\n'.join(report),encoding='utf-8');print(year.tail(7).to_string());print(cov)

def conclude():
 e=pd.read_csv(OUT/'paired_correlations.csv',parse_dates=['signal']);m=pd.read_csv(ROOT/'data/etf_index_reference_20261120/ETF_index_exact_name_mapping.csv');mapping=m[m.status.eq('unique_exact_match')].set_index('key').index_codes
 a=e.keyA.map(mapping);b=e.keyB.map(mapping);e['mapping_status']='unknown';e.loc[a.notna()&b.notna()&a.ne(b),'mapping_status']='current_distinct_codes';e.loc[a.notna()&a.eq(b),'mapping_status']='same_current_code';e.to_csv(OUT/'mapping_audit.csv',index=False)
 q=e[e.mapping_status.eq('current_distinct_codes')].dropna(subset=['prior_raw','prior_residual','future_raw','future_residual']);d=q.groupby('signal')[['prior_raw','prior_residual','future_raw','future_residual']].median();d.groupby(d.index.year).median().to_csv(OUT/'mapped_distinct_yearly.csv')
 p=OUT/'跨指数共同风险与剩余联动.md';text=p.read_text(encoding='utf-8');findings='''## 本轮发现

涉及471ETF、357指数名称组，133个月度复核；为保证后续60日完整，最近可研究信号为2026-07-31，行情截止11月13日。原始有效事件13430，剔除残差几乎零而无法定义相关系数的观察后，完全共同支持12502；不把undefined当零。

2023—2026所选近邻的后60日原始相关中位数约0.95，去除事前市场/风格投影后仍约0.85—0.88。因此并非全部由这两个共同代理解释，但可能来自持仓重叠、共同产业暴露、代理遗漏及β变化，不是独立套利空间证明。

补做精确名称映射：7712事件两边都匹配到不同当前指数代码，未发现两边匹配相同代码；此子样本后期剩余相关仍高。当前代码映射不是历史指数变更核验，其他未知映射保留未知，不按结果删除。下一阶段应研究剩余联动的行业/持仓群组，而不是把相关本身当均值回归。

'''
 if '## 本轮发现' not in text:text=text.replace('## 同日期配对结果',findings+'## 同日期配对结果',1)
 text+='\n\n[当前指数代码映射审计](mapping_audit.csv) · [当前不同指数代码子样本](mapped_distinct_yearly.csv)。残差日波动不超过1e-12视为数值不可识别相关，非风险选样门槛。\n';p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
