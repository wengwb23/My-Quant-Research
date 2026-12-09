"""Paired A-vs-raw ranking diagnostics on identical W/M/Q observations."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np,pandas as pd
from download_etf_full_history import DEST
from research_etf_frozen_validation import context
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/research_etf_A_time_scales_results'
BASE=ROOT/'research/results/research_etf_time_scales_results'

def main():
 OUT.mkdir(exist_ok=True);pairs=pd.read_parquet(BASE/'paired_periods.parquet');periods=pd.read_csv(BASE/'periods.csv',parse_dates=['start','end','prior']);_,groups,_,_=context()
 codes=sorted(set(pd.concat(groups).index)|{'510300.SH','510500.SH'});frames=[]
 for code in codes:frames.append(pd.read_parquet(DEST/f'daily/{code}.parquet'))
 for day in ['20261116','20261117']:
  d=pd.read_parquet(DEST/f'snapshots/fund_daily/{day}.parquet');a=pd.read_parquet(DEST/f'snapshots/fund_adj/{day}.parquet');d=d.merge(a[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;frames.append(d[d.ts_code.isin(codes)])
 data=pd.concat(frames).drop_duplicates(['ts_code','date'],keep='last');data=data[data.date.le('2026-11-17')];data[['ts_code','date','adj_close','open','close']].to_parquet(OUT/'input_prices.parquet',index=False);px=data.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=data.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=data.pivot(index='date',columns='ts_code',values='close').reindex_like(px);daily=px.pct_change(fill_method=None)
 protocol=dict(date='2026-11-17',primary='A_period vs raw return of same W/M/Q signal window. Same prior paired observations, industry universe, top5 equal weights and nextopen endpoints. No dual-window gate or tilted weights; isolate score effect.',secondary='A20 holds original20-session score window fixed across holding frequencies; changes lookback vs raw period, not pure residualization control.',formula='OLS daily simple returns on intercept,m=300,s=500-300. Fit last252 calendar trading rows>=200valid and last60>=50valid, average slopes equally. Signal endpoints only. A=R_i-beta_m R300-beta_s(R500-R300), intercept used for fit but not subtracted. Beta data latest<=signal.',tests='All-period and inherited signal-period breadth>0.5 descriptive state, primary no optimal threshold. Calendar6month circular blocks5000 for same-observation A-minus-raw. Common10 sensitivity, yearly. Not newOOS, no account net metrics.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 records=[];audits=[];cache={};rejected=[]
 for row in pairs.itertuples():
  # Recover exact original pool via annual selection and common-category metadata.
  universe=periods[(periods.year==row.year)&(periods.scope==row.scope)&(periods.scale==row.scale)&periods.period.eq(row.period)].iloc[0]
  # Saved per-year returns list supplies same code identities without future availability screening.
  yy=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv') if not cache else cache['year_codes']
  cache['year_codes']=yy;members=sorted(yy[(yy.year==row.year)&yy.scope.eq('annual_pool' if row.scope=='annual_pool' else 'common_sectors')].code)
  t=px.index.get_loc(row.signal);betas={};valid=True
  for code in members:
   key=(row.signal,code)
   if key not in cache:
    fit=pd.DataFrame(dict(y=daily[code],m=daily['510300.SH'],s=daily['510500.SH']-daily['510300.SH'])).iloc[max(0,t-251):t+1].dropna();short=fit[fit.index>=px.index[max(0,t-59)]]
    if len(fit)<200 or len(short)<50:cache[key]=None
    else:
     def solve(z):return np.linalg.lstsq(np.column_stack([np.ones(len(z)),z[['m','s']]]),z.y,rcond=None)[0][1:]
     v=(solve(fit)+solve(short))/2;cache[key]=v;audits.append(dict(signal=row.signal,code=code,n252=len(fit),n60=len(short),latest_fit=fit.index.max(),beta_m=v[0],beta_s=v[1]))
   if cache[key] is None:valid=False;break
   betas[code]=cache[key]
  if not valid:rejected.append(dict(signal=str(row.signal),scope=row.scope,scale=row.scale));continue
  r=px.loc[row.signal,members]/px.loc[universe.prior,members]-1;bm=pd.Series({c:v[0] for c,v in betas.items()});bs=pd.Series({c:v[1] for c,v in betas.items()})
  def score(start):
   rr=px.loc[row.signal]/px.loc[start]-1;return rr[members]-bm*rr['510300.SH']-bs*(rr['510500.SH']-rr['510300.SH'])
  a=score(universe.prior);a20=score(px.index[t-20]);future=px.loc[row.exit,members]/px.loc[row.entry,members]*(cl.loc[row.entry,members]/op.loc[row.entry,members])-1
  def outcome(s):
   chosen=s.sort_values(ascending=False,kind='stable').head(5).index;return float(future[chosen].mean()-future.mean()),','.join(chosen),float(s.corr(future,method='spearman'))
  raw,rawcodes,rawic=outcome(r);assert np.isclose(raw,row.top_next_excess), 'Raw baseline must reproduce previous pair'
  for label,s in [('raw',r),('A_period',a),('A20',a20)]:
   assert np.isfinite(s).all(),f'Missing{label}score; do not silently rank around missing names'
   value,chosen,ic=outcome(s);records.append(dict(scope=row.scope,scale=row.scale,year=row.year,period=row.period,signal=row.signal,entry=row.entry,exit=row.exit,breadth=row.breadth,score=label,top_excess=value,delta_vs_raw=value-raw,rank_ic=ic,delta_ic=ic-rawic,selected=chosen))
 z=pd.DataFrame(records);z.to_parquet(OUT/'paired_scores.parquet',index=False);audit=pd.DataFrame(audits);audit.to_parquet(OUT/'beta_audit.parquet',index=False)
 assert audit.latest_fit.le(audit.signal).all() and (z.entry>z.signal).all()
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611171);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];z['month']=z.signal.dt.to_period('M').astype(str)
 def ci(g,col):
  agg=g.groupby('month')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=agg['count'].to_numpy()[ix].sum(1);vals=agg['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
  return np.quantile(vals[den>0],[.025,.975]) if len(g)>=12 else [np.nan,np.nan]
 rows=[]
 for (scope,scale,score),g in z.groupby(['scope','scale','score']):
  for state,s in [('all',g),('majority_up',g[g.breadth>.5]),('not_majority_up',g[g.breadth<=.5])]:
   for metric in ['top_excess','delta_vs_raw','rank_ic','delta_ic']:
    lo,hi=ci(s,metric);rows.append(dict(scope=scope,scale=scale,score=score,state=state,metric=metric,pairs=len(s),mean=s[metric].mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False);yearly=z.groupby(['scope','scale','score','year']).agg(pairs=('top_excess','size'),top_excess=('top_excess','mean'),delta_vs_raw=('delta_vs_raw','mean')).reset_index();yearly.to_csv(OUT/'yearly.csv',index=False)
 (OUT/'checks.json').write_text(json.dumps(dict(raw_baseline_each_pair_matches=True,beta_latest_not_after_signal=True,entry_after_signal=True,rejected_pairs=len(rejected),score_rows=len(z)),indent=2),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
 for i,metric in enumerate(['top_excess','delta_vs_raw']):
  for k,score in enumerate(['raw','A_period','A20']):
   s=summary[(summary.scope=='annual_pool')&(summary.state=='all')&(summary.score==score)&(summary.metric==metric)].set_index('scale').reindex(['week','month','quarter']);ax[i].errorbar(np.arange(3)+(k-1)*.15,s['mean']*100,yerr=np.array([(s['mean']-s.ci_low)*100,(s.ci_high-s['mean'])*100]),fmt='o',capsize=4,label=score)
  ax[i].set_xticks(range(3),['周','月','季']);ax[i].axhline(0,color='grey');ax[i].legend();ax[i].set_title('下一期开盘后相对同行' if i==0 else '同观察A减原始涨幅');ax[i].set_ylabel('每窗口百分点')
 fig.suptitle('A加入多尺度诊断｜条件区块区间，非可执行净收益');fig.savefig(OUT/'A_time_scales.png',dpi=150);plt.close(fig)
 lines=['# A加入周、月、季度研究','','2020—2026-11-17。原ETF池、窗口边界和下一期开盘保持一致，只改排序。主检验A_period对应同一信号窗口；A20固定20日为次级对照，不能将其改善全部称为剥离因子的效果。',
 '', r'对每只ETF在信号t，以日简单收益拟合r_i=α+β_m r_300+β_s(r_500−r_300)+ε。分别以截至t的60/252交易日窗口估计，至少50/200有效观测，β各取两者算术平均。A_i(a,t)=R_i(a,t)−β_m R_300(a,t)−β_s[R_500(a,t)−R_300(a,t)]。截距参与拟合、不在区间分数额外扣除；β截至信号日估计。',
 '', 'A_period的a为该周/月/季度开始前最后市场日；A20的a为t前20交易日。各取前五等权，下一窗口首日开盘至末收盘观察，减同池均值。未加入双窗口门槛、倾斜配权或广度切换，避免同时改变多个模块。当前窗口多数上涨仅作条件分组。',
 '', '| 池 | 尺度 | 分数 | 下一期相对同行 | 相对原始涨幅增量 | 增量95%条件区间 |','|---|---|---|---:|---:|']
 for (scope,scale,score),g in summary[summary.state.eq('all')].groupby(['scope','scale','score']):
  v=g[g.metric.eq('top_excess')].iloc[0];d=g[g.metric.eq('delta_vs_raw')].iloc[0];lines.append(f'| {scope} | {scale} | {score} | {v["mean"]*100:+.3f}个百分点 | {d["mean"]*100:+.3f}个百分点 | [{d.ci_low*100:+.3f},{d.ci_high*100:+.3f}] |')
 lines+=['','同一份旧历史不是独立样本外；条件区间按6月块5000次，未校正多轮探索。季度配对仅20，分组更少。区间收益长短不同，不直接用均值选最优频率。A是代理模型调整后的排序，不是纯Size中性或可交易Alpha。',
 '', '此处不是现金账户回测，没有费用、整手、仓位路径，因此不生成净收益、夏普、账户α/β、回撤与换手。逐年与多数涨/非多数涨结果全部保留，不只展示有利状态。原实盘不修改。',
 '', '[图表](A_time_scales.png) · [完整统计](summary.csv) · [逐年结果](yearly.csv) · [β估计审计](beta_audit.parquet)']
 (OUT/'A与多尺度检验.md').write_text('\n'.join(lines),encoding='utf-8');print(summary[(summary.scope=='annual_pool')&summary.state.eq('all')&summary.metric.isin(['top_excess','delta_vs_raw'])].to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
