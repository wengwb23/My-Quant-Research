"""Weekly ETF paths and historically mapped daily closing limit heat."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'research/scripts'))
import numpy as np,pandas as pd
from research_A_industry_participation import MAP
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/research_weekly_ETF_limit_heat_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(primary='2022+ weeklyETF pairs;2020-21 sensitivity due historical industry classification. Same preyear annual industry pools/common10; restrict to explicit L1map and>=6ETF eachweek.',heat='Reuse actual exchange-priced10%band closing-limit sector day cache, excludes5/20/30 bands. Density=sum limitclose stockdays/sum valid eligible stockdays. Existing cache has peer eligibility filters; not full unfiltered market universe. Require every market day of week present; missing not zero.',shape='ETF currentweek rawreturn; logpath efficiency=abs(sum dailylogreturns)/sum abs; logreturndailyvol. Heat change versus prior4consecutivecalendarweeks. All known at weeklylastclose.',test='Nextweek firstopen to lastclose ETF price return; same-pool comparison. Partialrank heat_change vs nextreturn controlling currentweekreturn,efficiency,vol. No new trading rule, no investor intention.',inference='6calendar month circular blocks5000; date average, not stock independent. Existing old history reused, unadjusted exploration.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 heat=pd.read_parquet(ROOT/'research/results/research_limitup_spillover_results/sector_peer_panel.parquet',columns=['date','sector','band','eligible','up']);heat=heat[heat.band.eq('10%')].copy();heat['period']=heat.date.dt.to_period('W-FRI').astype(str)
 raw=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=raw.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=raw.pivot(index='date',columns='ts_code',values='close').reindex_like(px);daily=np.log(px/px.shift());calendar=px.index;weekly=[]
 for (sector,period),g in heat.groupby(['sector','period']):
  label=pd.Period(period,'W-FRI');expected=calendar[(calendar>=label.start_time)&(calendar<=label.end_time)];complete=len(expected)>0 and set(g.date)==set(expected)
  if complete:weekly.append(dict(sector=sector,period=period,end=g.date.max(),density=g.up.sum()/g.eligible.sum(),limit_stockdays=g.up.sum(),eligible_stockdays=g.eligible.sum(),days=len(g)))
 h=pd.DataFrame(weekly);out=[]
 for sector,g in h.groupby('sector'):
  g=g.copy().set_index('period')
  for period,q in g.iterrows():
   label=pd.Period(period,'W-FRI');prev=[str(label-i) for i in range(1,5)]
   if not set(prev)<=set(g.index):continue
   prior=g.loc[prev].density.mean();out.append(dict(sector=sector,period=period,density=q.density,prior_heat=prior,heat_change=q.density-prior))
 h=pd.DataFrame(out);h.to_csv(OUT/'weekly_industry_heat.csv',index=False);heat.to_parquet(OUT/'daily_industry_heat_input.parquet',index=False)
 pairs=pd.read_parquet(ROOT/'research/results/research_etf_time_scales_results/paired_periods.parquet');pairs=pairs[pairs.scale.eq('week')];pools=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv');periods=pd.read_csv(ROOT/'research/results/research_etf_time_scales_results/periods.csv',parse_dates=['prior']);rows=[]
 for q in pairs.itertuples():
  g=pools[pools.year.eq(q.year)&pools.scope.eq('annual_pool' if q.scope=='annual_pool' else 'common_sectors')].copy();g['sector']=g.category.map(MAP);g=g.merge(h[h.period.eq(q.period)],on='sector',how='inner').set_index('code')
  if len(g)<6:continue
  a=periods[periods.scope.eq(q.scope)&periods.scale.eq('week')&periods.period.eq(q.period)].iloc[0].prior;dates=calendar[(calendar>a)&(calendar<=q.signal)];logs=daily.loc[dates,g.index]
  if len(dates)<2 or not np.isfinite(logs).all().all():continue
  r=px.loc[q.signal,g.index]/px.loc[a,g.index]-1;f=px.loc[q.exit,g.index]/px.loc[q.entry,g.index]*cl.loc[q.entry,g.index]/op.loc[q.entry,g.index]-1
  for code,v in g.iterrows():
   path=px.loc[[a,*dates],code]/px.loc[a,code];dd=(1-path/path.cummax()).max();eff=abs(logs[code].sum())/logs[code].abs().sum() if logs[code].abs().sum()>0 else 0;rows.append(dict(scope=q.scope,period=q.period,year=q.year,signal=q.signal,entry=q.entry,exit=q.exit,code=code,category=v.category,sector=v.sector,heat=v.density,prior_heat=v.prior_heat,heat_change=v.heat_change,week_return=r[code],efficiency=eff,week_vol=logs[code].std(),week_drawdown=dd,next_return=f[code]))
 z=pd.DataFrame(rows);z.to_parquet(OUT/'weekly_panel.parquet',index=False);metrics=[]
 for (scope,period),g in z.groupby(['scope','period']):
  ranks=g[['heat','heat_change','prior_heat','week_return','efficiency','week_vol','next_return']].rank(pct=True);x=np.column_stack([np.ones(len(g)),ranks[['week_return','efficiency','week_vol']]]);a=ranks.heat_change-x@np.linalg.lstsq(x,ranks.heat_change,rcond=None)[0];b=ranks.next_return-x@np.linalg.lstsq(x,ranks.next_return,rcond=None)[0];partial=np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-12 else np.nan
  change_rank=g.heat_change.rank(pct=True);hi=g[change_rank>2/3];lo=g[change_rank<=1/3];difference=hi.next_return.mean()-lo.next_return.mean() if min(len(hi),len(lo))>=2 else np.nan
  metrics.append(dict(scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],n=len(g),heat_IC=g.heat.corr(g.next_return,method='spearman'),change_IC=g.heat_change.corr(g.next_return,method='spearman'),price_IC=g.week_return.corr(g.next_return,method='spearman'),partial_change_IC=partial,high_low_change_return=difference))
 m=pd.DataFrame(metrics);m.to_csv(OUT/'weekly_information.csv',index=False)
 # Fixed descriptive crossing: rising/falling ETF versus rising/nonrising industry heat.
 z['shape']=np.where(z.week_return>0,'ETF_up','ETF_nonup')+'_'+np.where(z.heat_change>0,'heat_rising','heat_nonrising');z['relative_next']=z.next_return-z.groupby(['scope','period']).next_return.transform('mean');st=z.groupby(['scope','period','signal','year','shape']).relative_next.mean().reset_index();st.to_csv(OUT/'shape_heat_states.csv',index=False)
 cal=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611191);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  g=g.assign(month=g.signal.dt.to_period('M').astype(str));t=g.groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);bs=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(bs[den>0],[.025,.975])
 sums=[]
 for scope,g in m.groupby('scope'):
  for sample,v in [('all',g),('2022plus',g[g.year>=2022]),('2020_2021',g[g.year<=2021])]:
   for col in ['heat_IC','change_IC','price_IC','partial_change_IC','high_low_change_return']:
    lo,hi=ci(v,col);sums.append(dict(scope=scope,sample=sample,metric=col,weeks=int(v[col].notna().sum()),mean=v[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);states=[]
 for (scope,shape),g in st[st.year>=2022].groupby(['scope','shape']):
  lo,hi=ci(g,'relative_next');states.append(dict(scope=scope,shape=shape,weeks=len(g),relative_next=g.relative_next.mean(),ci_low=lo,ci_high=hi))
 ss=pd.DataFrame(states);ss.to_csv(OUT/'state_summary.csv',index=False);m.groupby(['scope','year']).agg(weeks=('change_IC','size'),change_IC=('change_IC','mean'),partial_change_IC=('partial_change_IC','mean'),high_low_change_return=('high_low_change_return','mean')).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False;fig,ax=plt.subplots(figsize=(10,4.5),constrained_layout=True)
 for j,scope in enumerate(['annual_pool','common10']):
  v=s[s.scope.eq(scope)&s['sample'].eq('2022plus')].set_index('metric').reindex(['heat_IC','change_IC','price_IC','partial_change_IC']);ax.errorbar(np.arange(4)+j*.1,v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=3,label=scope)
 ax.axhline(0,color='grey');ax.set_xticks(np.arange(4),['涨停密度','热度变化','ETF周涨幅','控制走势后热度变化']);ax.set_ylabel('下一周平均排名相关');ax.legend();ax.set_title('2022起周度行业ETF与10%涨停板热度｜旧样本探索');fig.savefig(OUT/'weekly_heat.png',dpi=150);plt.close(fig)
 lines=['# 周度ETF走势与每日行业涨停热度','','研究重心转为观察，不改变原实盘策略。沿用原历史年度ETF池、明确一级行业映射、同周至少6只ETF。主样本2022起，2020—2021仅敏感性；历史行业归属档案并非不可修改的原始版本。', '', '## 每日事件到周度热度','','复用实际涨停价与收盘价按分匹配的10%涨停带行业日表，不把所有上涨10%当涨停；不混入5%、20%、30%带。本轮不是全板块涨停研究，20%板另待验证。旧日表有有效同业/先验数据筛选，不能视为无筛选的全行业股票总量。', '', '周以周五为界；周涨停密度=涨停股票日数之和/有效股票日数之和，同股票多日涨停会多次计数。热度变化=本周密度−此前4个连续自然周密度均值。要求每个市场日均有该行业日数据，缺日不补零；假期整周无交易不强行视为相邻周。日表止于2026-11-12，周不完整者不作为信号。', '', '## ETF走势','','本周收益为周前最后市场收盘至本周末；路径效率=|日对数收益和|/日对数收益绝对值之和，接近1表示单向、低表示往返；周波动为日对数收益样本标准差，另存收盘路径回撤；仅一个交易日的假期周不用于本轮比较，避免把未定义波动填为零。第一轮用连续指标及涨跌×热度增减四象限，不调形态阈值。', '', '未来收益为下一周首日开盘至末收盘，未扣成本。热度偏排名相关控制本周涨幅、路径效率、周波动。排除跨年池切换配对、不按未来替换ETF。', '', '## 主结果','',s[s['sample'].eq('2022plus')].to_string(index=False),'', '## ETF涨跌×热度变化','',ss.to_string(index=False),'', '按6日历月循环块5000次区间；ETF/行业同时相关，先按周计算，不能把股票日当独立证据。多指标重复旧历史未校正，不是新样本外。四状态条件收益不是状态间因果差异，也不能据某组区间高于零而立刻制定规则。涨停不证明主力或资金净流入。', '', '没有完整现金账户费用整手、可成交性和实际退出，不报告账户年化/夏普/alpha/beta/回撤修复/换手频率；原实盘不变。', '', '[对比图](weekly_heat.png) · [全部统计](summary.csv) · [逐年](yearly.csv) · [周度面板](weekly_panel.parquet) · [每日行业输入](daily_industry_heat_input.parquet)']
 (OUT/'周度ETF与行业涨停研究.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(panel_rows=len(z),weekly_observations=len(m),daily_source_last=str(heat.date.max().date()),all_entries_after_signal=True,complete_heat_weeks_only=True,no_live_change=True),indent=2));print(s[s['sample'].eq('2022plus')].to_string(index=False));print(ss.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
