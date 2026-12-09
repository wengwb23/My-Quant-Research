"""Matched diffusion and turnover diagnostics; all features known at signal close."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
import statsmodels.api as sm
from a_share_store import AShareStore
from research_A_industry_participation import MAP
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/research_A_diffusion_turnover_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol={'signal':'Same prior monthly signals2020-2026; A20,20session price momentum, B20, B20(t)-B20(t-5). No live changes.',
 'membership':'Freeze archived L1 members at t-25 for both B endpoints; >=20 stocks and >=80% valid endpoint/turnover coverage. Historical archive not vintage history, no ETF actual holdings claim.',
 'turnover':'Stock log(mean last5 turnover /mean previous20 turnover), industry median on identical valid members. Recent5 and preceding20 do not overlap.',
 'matching':'Within scope and signal, expanding deltaB>0 vs nonexpanding<=0; nearest with replacement on cross-sectional percentile A20,raw20,B20,abnormalturnover. Max each coordinate gap .35. Separate turn strata above vs <=monthlymedian. Compare nextopen 5/10/20 session returns; exclude unmatched. Fixed protocol, not tuned.',
 'inference':'5000 circular6calendar month blocks, sampling date clusters including repeated controls. Pooled monthly-demeaned regression on centered percentile A20,raw20,B20,turn,deltaB and deltaB*turn; month clustered SE, descriptive noncausal. Multiple tests unadjusted, old sample not OOS.'}
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 src=ROOT/'research/results/research_etf_A_time_scales_results';d=pd.read_parquet(src/'input_prices.parquet');px=d.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=d.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=d.pivot(index='date',columns='ts_code',values='close').reindex_like(px)
 betas=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal']);detail=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/industry_details.csv')
 members=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');members['start']=pd.to_datetime(members.in_date);members['end']=pd.to_datetime(members.out_date)
 store=AShareStore();internals=[];exclusions=[]
 for year,m in meta[meta.scope.eq('annual_pool')].groupby(meta.signal.dt.year):
  bars=store.bars(start=f'{year-1}-10-01' if year>2020 else '2020-01-01',end=f'{year}-10-31' if year==2026 else f'{year}-12-31',columns=['ts_code','date','close','adj_factor','turnover_rate'])
  bars['px']=bars.close*bars.adj_factor;s=bars.pivot(index='date',columns='ts_code',values='px').sort_index();turn=bars.pivot(index='date',columns='ts_code',values='turnover_rate').reindex_like(s)
  for q in m.itertuples():
   t=s.index.get_loc(q.signal)
   if t<25:exclusions.append(dict(period=q.period,reason='insufficient25session_stock_warmup'));continue
   anchor=s.index[t-25];mem=members[members.start.lt(anchor)&(members.end.isna()|members.end.gt(anchor))].copy();amb=mem.groupby('ts_code').l1_code.nunique();mem=mem[~mem.ts_code.isin(amb[amb>1].index)].drop_duplicates(['ts_code','l1_code'])
   r=s.iloc[t]/s.iloc[t-20]-1;past=s.iloc[t-5]/s.iloc[t-25]-1
   recent=turn.iloc[t-4:t+1];previous=turn.iloc[t-24:t-4]
   u=np.log(recent.mean().where(recent.notna().sum().eq(5))/previous.mean().where(previous.notna().sum().eq(20))).replace([np.inf,-np.inf],np.nan)
   mem['r']=mem.ts_code.map(r);mem['past']=mem.ts_code.map(past);mem['u']=mem.ts_code.map(u)
   for l1,g in mem.groupby('l1_code'):
    v=g.dropna(subset=['r','past','u']);coverage=len(v)/len(g)
    if len(v)<20 or coverage<.8:continue
    b=v.r.gt(0).mean();old=v.past.gt(0).mean();internals.append(dict(period=q.period,signal=q.signal,anchor=anchor,l1=l1,stocks=len(v),coverage=coverage,B=b,old_B=old,deltaB=b-old,turn=v.u.median()))
  print('YEAR',year,flush=True)
 internal=pd.DataFrame(internals);internal.to_csv(OUT/'industry_features.csv',index=False);pd.DataFrame(exclusions).to_csv(OUT/'exclusions.csv',index=False)
 rows=[];coverage=[]
 for q in meta.itertuples():
  g=detail[(detail.scope==q.scope)&detail.period.eq(q.period)].copy();g['l1']=g.category.map(MAP);g=g.merge(internal[internal.period.eq(q.period)],on=['period','l1'],how='inner');g=g.set_index('code');coverage.append(dict(scope=q.scope,period=q.period,n=len(g)))
  if len(g)<6:continue
  t=px.index.get_loc(q.signal);codes=g.index;bb=betas.loc[q.signal].loc[codes];r=px.iloc[t]/px.iloc[t-20]-1;g['raw20']=r[codes];g['A20']=r[codes]-bb.beta_m*r['510300.SH']-bb.beta_s*(r['510500.SH']-r['510300.SH']);g['scope']=q.scope
  for h in [5,10,20]:
   end=t+h
   if end>=len(px):g[f'future{h}']=np.nan;continue
   g[f'future{h}']=px.iloc[end][codes]/px.iloc[t+1][codes]*(cl.iloc[t+1][codes]/op.iloc[t+1][codes])-1
  assert (g.anchor<=q.signal).all()
  rows.append(g.reset_index())
 z=pd.concat(rows,ignore_index=True);z.to_parquet(OUT/'panel.parquet',index=False);pd.DataFrame(coverage).to_csv(OUT/'mapping_coverage.csv',index=False)
 pairs=[];reg=[]
 for scope,g in z.groupby('scope'):
  regs=[]
  for period,v in g.groupby('period'):
   v=v.set_index('code');rank=v[['A20','raw20','B','turn','deltaB']].rank(pct=True);median=v.turn.median()
   for state,mask in [('all',pd.Series(True,index=v.index)),('turn_high',v.turn>median),('turn_low',v.turn<=median)]:
    hi=v[mask&(v.deltaB>0)];lo=v[mask&(v.deltaB<=0)]
    for code in hi.index:
     cols=['A20','raw20','B','turn'];dist=(rank.loc[lo.index,cols]-rank.loc[code,cols]).abs();eligible=dist.max(axis=1)<=.35
     if not eligible.any():continue
     chosen=dist[eligible].pow(2).sum(axis=1).sort_values(kind='stable').index[0]
     for h in [5,10,20]:
      a=v.loc[code,f'future{h}'];b=v.loc[chosen,f'future{h}']
      if np.isfinite(a) and np.isfinite(b):pairs.append(dict(scope=scope,period=period,year=int(period[:4]),state=state,horizon=h,expanding=code,control=chosen,difference=a-b,max_rank_gap=dist.loc[chosen].max(),expand_return=a,control_return=b))
   rr=rank-.5;rr['interaction']=rr.deltaB*rr.turn
   for h in [5,10,20]:
    y=v[f'future{h}'];x=rr.copy();x['y']=y-y.mean();x['period']=period;x['horizon']=h
    # Absorb month fixed effects on all predictors, including interaction.
    for c in ['A20','raw20','B','turn','deltaB','interaction']:x[c]=x[c]-x[c].mean()
    regs.append(x.reset_index())
  rr=pd.concat(regs,ignore_index=True)
  for h,v in rr.groupby('horizon'):
   cols=['A20','raw20','B','turn','deltaB','interaction'];v=v.dropna(subset=cols+['y']);fit=sm.OLS(v.y,v[cols]).fit(cov_type='cluster',cov_kwds={'groups':v.period})
   for f in ['deltaB','interaction']:
    low,high=fit.conf_int().loc[f];reg.append(dict(scope=scope,horizon=h,factor=f,n=len(v),months=v.period.nunique(),coefficient=fit.params[f],ci_low=low,ci_high=high,p=fit.pvalues[f]))
 pair=pd.DataFrame(pairs);pair.to_csv(OUT/'matched_pairs.csv',index=False);reg=pd.DataFrame(reg);reg.to_csv(OUT/'controlled_regressions.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611175);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 sums=[]
 for keys,v in pair.groupby(['scope','state','horizon']):
  # Equal month weight, not an independent vote per ETF/control reuse.
  monthly=v.groupby('period').difference.mean();a=monthly.reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);bs=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(bs[den>0],[.025,.975]);sums.append(dict(scope=keys[0],state=keys[1],horizon=keys[2],months=len(monthly),pairs=len(v),difference=monthly.mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(sums);summary.to_csv(OUT/'summary.csv',index=False);pair.groupby(['scope','state','horizon','year','period']).difference.mean().groupby(level=[0,1,2,3]).agg(['size','mean']).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
 for ax,scope in zip(axes,['annual_pool','common10']):
  for j,state in enumerate(['all','turn_high','turn_low']):
   v=summary[summary.scope.eq(scope)&summary.state.eq(state)].set_index('horizon').reindex([5,10,20]);ax.errorbar(np.arange(3)+j*.1,v.difference*100,yerr=[(v.difference-v.ci_low)*100,(v.ci_high-v.difference)*100],fmt='o',capsize=3,label=state)
  ax.set_xticks(np.arange(3),['5日','10日','20日']);ax.axhline(0,color='grey');ax.set_title(scope);ax.set_ylabel('扩散减收缩：匹配收益差（百分点）');ax.legend()
 fig.suptitle('相近A、涨幅、参与度及异常换手｜行业代理，非净账户回测');fig.savefig(OUT/'diffusion_turnover.png',dpi=150);plt.close(fig)
 lines=['# 行业扩散、异常换手与A的后续表现','','信号沿用2020—2026年既有月度配对，未补每日择时样本；股市日库截至2026-11-13，ETF行情截至11-17。本轮只问扩散能否增加预测信息，不修改实盘。',
 '', '## 因子与时间口径','','r20_j,t=P_j,t/P_j,t−20−1，P为复权股价。固定t−25的历史行业成员，且两端都有效，B_t=mean(1[r20_j,t>0])，ΔB=B_t−B_t−5。行业异常换手U=median_j(log(mean(turnover_j,t−4:t)/mean(turnover_j,t−24:t−5)))，前后窗口不重叠，每股要求5/20条有效。覆盖≥80%、有效股票≥20；按同一有效成员算两期B。档案归属不是完整历史版本，ETF映射为一级行业代理。',
 '', 'A20继续使用原双因子回归斜率：A=R20_i−βmR20_300−βs(R20_500−R20_300)，系数截至信号日可见。此处统一20交易日，区别于前轮自然月A_period。未来收益从t+1开盘至t+h收盘，h=5/10/20，无信号收盘成交；跨年仍持有同只ETF，不替换。',
 '', '## 同月匹配检验','','扩散ΔB>0，非扩散ΔB≤0。按A20、原始20日收益、当前B、异常换手的同月百分位名次匹配；每项名次差≤0.35，在满足者中选欧氏距离最近者，允许控制重复，无匹配即排除。全体及异常换手高/低（同月中位数）分别匹配。该规则固定未优化，但仍为旧历史探索。',
 '', '每月先平均配对差，再等权平均月份；6日历月循环块5000次，不能把重复ETF对当独立样本。',
 '', '| 池 | 换手分组 | 持有日数 | 月数 | 配对数 | 扩散减非扩散 | 95%区间 |','|---|---|---:|---:|---:|---:|---|']
 for q in summary.itertuples():lines.append(f'| {q.scope} | {q.state} | {q.horizon} | {q.months} | {q.pairs} | {q.difference:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['','## 连续控制检验','','同月去均值收益回归于中心化百分位A、原涨幅、B、U、ΔB及ΔB×U，所有自变量再同月去均值，标准误按月份聚类。不控制所有行业/风格且关系可非线性，不是因果证据；小行业子池与共线性可能使结果不稳定。完整系数保存在controlled_regressions.csv。',
 '', '## 限制','','行业代理未精确覆盖ETF持仓；可匹配月份少，匹配容差不是严格相等。未作全研究路径多重校正，旧样本非新增样本外。因子不能证明主力或散户身份、资金净流入或出货意图。参与度的0变化归入非扩散，无法匹配月份不构成证据。',
 '', '这是信息诊断，未生成现金账户、手续费、整手及持续仓位路径，不报告虚构的净年化、夏普、alpha/beta、回撤、换手或调仓频率。若有稳定信号，之后再以约定费用验证可执行策略。',
 '', '[图表](diffusion_turnover.png) · [逐对明细](matched_pairs.csv) · [行业因子](industry_features.csv) · [年度结果](yearly.csv) · [控制回归](controlled_regressions.csv)']
 (OUT/'扩散与异常换手检验.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(rows=len(z),industry_features=len(internal),matched_pair_horizon_rows=len(pair),max_rank_gap=float(pair.max_rank_gap.max()),next_open_outcomes=True,membership_frozen_t_minus_25=True,live_changed=False),indent=2));print(summary.to_string(index=False));print(reg.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
