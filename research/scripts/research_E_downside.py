"""Does E distinguish downside among A-selected ETFs? Fixed definitions."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_E_downside_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(primary='Fixedissuer samequarter E_current; secondary broader available-report E, coverage30%. Same prior monthly signals. Select A20top5 in each eligible subpool, compare highestE2 versus lowestE2. Drop boundary ties that do not separate E.',outcomes='Nextsession open entry, close-to-entry paths5/10/20 sessions. Equalweight two ETF buy-and-hold path, anchor1atentry. Endreturn, worstclose versusentry, dailyclose maxDD, peakclosegain-minus-finalgiveback. Not intraday worstcase or execution simulation.',direction='Positive difference means highE higherreturn/worstclose; risk reductions lowE-highE. No future classification for selecting groups. Not causal; A/vol imbalances reported.',inference='5000 circular6calendarmonthblocks. Oldhistory multiple unadjusted tests, not independent OOS; repeated fiscal reports; no live change.'),indent=2))
 src=ROOT/'research/results/research_etf_A_time_scales_results';p=pd.read_parquet(src/'input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=p.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=p.pivot(index='date',columns='ts_code',values='close').reindex_like(px);ret=px.pct_change(fill_method=None)
 fixed=pd.read_parquet(ROOT/'research/results/research_E_fixed_cohort_results/research_panel.parquet');broad=pd.read_parquet(ROOT/'research/results/research_E_expanded_results/research_panel.parquet');broad=broad[broad.threshold.eq(.3)].copy();rows=[];paths=[];audit=[];cross=[]
 def metrics(v):
  high=np.maximum.accumulate(v);dd=1-v/high;return dict(endreturn=v[-1]-1,worstclose=v.min()-1,maxDD=dd.max(),giveback=v.max()-v[-1],peakgain=v.max()-1,loss=float(v[-1]<1))
 for source,data,field in [('fixed_cohort',fixed,'E_current'),('broad',broad,'evidence')]:
  for (scope,period),g in data.groupby(['scope','period']):
   g=g.set_index('code').sort_index();t=px.index.get_loc(g.signal.iloc[0]);top=g.A20.sort_values(ascending=False,kind='stable').head(5).index;selected=g.loc[top].sort_values(field,ascending=False,kind='stable');hi=selected.iloc[:2].index;lo=selected.iloc[-2:].index
   if selected.loc[hi,field].min()<=selected.loc[lo,field].max():audit.append(dict(source=source,scope=scope,period=period,status='E_tie'));continue
   if t+20>=len(px):audit.append(dict(source=source,scope=scope,period=period,status='future_incomplete'));continue
   codes=hi.append(lo);entry=t+1;adjusted_open=px.iloc[entry][codes]*op.iloc[entry][codes]/cl.iloc[entry][codes];normal=px.iloc[entry:t+21][codes].div(adjusted_open);assert np.isfinite(normal).all().all()
   vol=ret.iloc[t-19:t+1].std();agap=selected.loc[hi,'A20'].mean()-selected.loc[lo,'A20'].mean();vgap=vol[hi].mean()-vol[lo].mean()
   for h in [5,10,20]:
    hp=np.r_[1.,normal.iloc[:h][hi].mean(axis=1).to_numpy()];lp=np.r_[1.,normal.iloc[:h][lo].mean(axis=1).to_numpy()];hm=metrics(hp);lm=metrics(lp)
    rows.append(dict(source=source,scope=scope,period=period,year=int(period[:4]),horizon=h,E_gap=selected.loc[hi,field].mean()-selected.loc[lo,field].mean(),A_gap=agap,vol_gap=vgap,high_return=hm['endreturn'],low_return=lm['endreturn'],return_difference=hm['endreturn']-lm['endreturn'],worstclose_difference=hm['worstclose']-lm['worstclose'],drawdown_reduction=lm['maxDD']-hm['maxDD'],giveback_reduction=lm['giveback']-hm['giveback'],loss_rate_reduction=lm['loss']-hm['loss'],peakgain_difference=hm['peakgain']-lm['peakgain'],high_codes=','.join(hi),low_codes=','.join(lo),entry=px.index[entry],exit=px.index[t+h]))
   for j in range(20):paths.append(dict(source=source,scope=scope,period=period,session=j+1,high_value=normal.iloc[j][hi].mean(),low_value=normal.iloc[j][lo].mean()))
   audit.append(dict(source=source,scope=scope,period=period,status='ok'))
   # Additional all-eligible cross-sectional check, conditioning A and lagged vol.
   if len(g)>=8:
    path=px.iloc[entry:t+21][g.index].div(px.iloc[entry][g.index]*op.iloc[entry][g.index]/cl.iloc[entry][g.index])
    if path.isna().any().any():continue
    worst=pd.concat([path,pd.DataFrame([np.ones(len(g))],columns=g.index)]).min()-1
    d=pd.DataFrame({'E':g[field],'A':g.A20,'vol':vol[g.index],'worst':worst}).rank(pct=True);x=np.column_stack([np.ones(len(d)),d[['A','vol']]]);a=d.E-x@np.linalg.lstsq(x,d.E,rcond=None)[0];y=d.worst-x@np.linalg.lstsq(x,d.worst,rcond=None)[0];rho=np.corrcoef(a,y)[0,1] if min(a.std(),y.std())>1e-12 else np.nan;cross.append(dict(source=source,scope=scope,period=period,partial_worst_IC=rho,n=len(g)))
 z=pd.DataFrame(rows);z.to_csv(OUT/'paired_risk_paths.csv',index=False);pd.DataFrame(paths).to_parquet(OUT/'normalized_paths.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'eligibility.csv',index=False);cr=pd.DataFrame(cross);cr.to_csv(OUT/'conditional_risk_IC.csv',index=False)
 cal=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611190);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  if g[col].notna().sum()<12:return [np.nan,np.nan]
  a=g.set_index('period')[col].reindex(cal).to_numpy();den=np.isfinite(a)[ids].sum(1);b=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975])
 sums=[]
 for keys,g in z.groupby(['source','scope','horizon']):
  for col in ['return_difference','worstclose_difference','drawdown_reduction','giveback_reduction','loss_rate_reduction','peakgain_difference','A_gap','vol_gap']:
   lo,hi=ci(g,col);sums.append(dict(source=keys[0],scope=keys[1],horizon=keys[2],metric=col,months=len(g),mean=g[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);z.groupby(['source','scope','horizon','year']).agg(months=('return_difference','size'),return_difference=('return_difference','mean'),drawdown_reduction=('drawdown_reduction','mean')).to_csv(OUT/'yearly.csv');cs=[]
 if len(cr):
  for (source,scope),g in cr.groupby(['source','scope']):
   lo,hi=ci(g,'partial_worst_IC');cs.append(dict(source=source,scope=scope,months=int(g.partial_worst_IC.notna().sum()),mean=g.partial_worst_IC.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(cs).to_csv(OUT/'conditional_summary.csv',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False;fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
 for ax,metric in zip(axes,['return_difference','drawdown_reduction']):
  for j,source in enumerate(['fixed_cohort','broad']):
   v=s[s.source.eq(source)&s.scope.eq('annual_pool')&s.metric.eq(metric)].set_index('horizon').reindex([5,10,20]);ax.errorbar(np.arange(3)+j*.1,v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=3,label=source)
  ax.axhline(0,color='grey');ax.set_xticks(np.arange(3),['5日','10日','20日']);ax.set_title(metric);ax.set_ylabel('高E相对低E优势（百分点）');ax.legend()
 fig.suptitle('原A前五内，高E两只与低E两只｜收盘路径风险，未扣成本');fig.savefig(OUT/'E_downside.png',dpi=150);plt.close(fig)
 lines=['# E能否区分高A后的下行风险？','','固定公司同财报期E_current为主检验，较宽可用报告E为对照；两者覆盖≥30%，各自同池同信号A20前五里取E最高2只与最低2只，边界不能区分E时剔除，不根据未来选择。不是正式策略全池原前五。', '', '## 路径与指标','','t为信号日，t+1开盘买入，按复权收盘/复权开盘构造路径；两只ETF各自归一化后取均值，代表初始等权买入持有，不是每日再平衡。起点加入净值1。分别观察5/10/20交易日。', '', '期末收益差=高E−低E；最差收盘相对入场价差=高E−低E；最大回撤降低=低E日收盘最大回撤−高E回撤；回吐降低=低E(路径最高值−期末值)−高E同指标。所有正值方向均表示高E较有利。峰值包含起点，收盘风险低估可能的日内极端；给回吐低也可能因为从未上涨，需同时看收益和峰值。', '', '## 主池结果','',s[s.scope.eq('annual_pool')&s.metric.isin(['return_difference','worstclose_difference','drawdown_reduction','giveback_reduction'])].to_string(index=False),'', '## 控制A及历史波动的补检','',pd.DataFrame(cs).to_string(index=False),'', '补检在至少8只可用ETF的全截面，用E与未来20日最差收盘各自的排名剔除A和信号日前20日波动率排名的线性影响。不是同原前五内匹配，也不是因果识别；A_gap、vol_gap及逐年全部保存。', '', '同财报多月重复，区间6日历月循环块5000次；不足12月不报区间。多指标旧样本探索未作全研究路径校正，非新增样本外。财务修订、行业代理和样本选择限制仍在。', '', '这是条件路径风险诊断，并非完整策略账户最大回撤，不含手续费整手和实际退出行为，不报告虚构的账户年化/夏普/alpha/beta/换手等。实盘不变。', '', '[图表](E_downside.png) · [全部统计](summary.csv) · [逐月路径风险](paired_risk_paths.csv) · [逐年](yearly.csv)']
 (OUT/'E与高A后的下行风险.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(observations=len(z),next_open_entry=True,equalweight_buy_hold_paths=True,all_features_signal_known=True,no_live_change=True),indent=2));print(s[s.horizon.eq(20)&s.metric.isin(['return_difference','drawdown_reduction','giveback_reduction','A_gap','vol_gap'])].to_string(index=False));print(pd.DataFrame(cs).to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
