"""Prespecified transitions and chronological value of one/two-week memory."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weekly_coordinate_memory_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(transitions='Same current111 state compare prior H1D0 heatfirst versus H1D1 alreadybroad; current000 compare previous111 retreat versus previous000 persistweak. Exact adjacent calendarweeks and sameETFcode, not fill gaps.',memory='Continuous within-week percentile P,D,H; baseline current3 plus sector dummies/intercept; add previous1week3 or previous2weeks6. OLS fixed rolling104calendarweeks >=52distinct trainingweeks; test2024+, labels exit<=signal. Every model identical complete2lag sample.',outcome='Crosssectional predicted-rank IC and top3 equal gross return difference vs current-only model nextweek firstopen-lastclose. Not executable strategy. Models and windows fixed, no bestmodel selected.',limits='Chronological historical validation, not genuinely new OOS due prior exploration; 5000 circular6calendarmonthblocks, multiple unadjusted; no live change.'),indent=2))
 z=pd.read_parquet(ROOT/'research/results/research_weekly_three_coordinates_results/state_panel.parquet');z['ordinal']=z.period.map(lambda q:pd.Period(q,'W-FRI').ordinal);data=[]
 for (heat,scope),g in z.groupby(['heat_definition','scope']):
  g=g.copy();g['heat_value']=g[heat];g['target']=g.groupby('period').next_return.rank(pct=True)-.5
  for name,field in [('p','late_progress'),('d','diffusion'),('h','heat_value')]:g[name]=g.groupby('period')[field].rank(pct=True)-.5
  for lag in [1,2]:
   prev=g[['sector','code','ordinal','p','d','h','state']].copy();prev.ordinal+=lag;prev=prev.rename(columns={c:f'{c}_lag{lag}' for c in ['p','d','h','state']});g=g.merge(prev,on=['sector','code','ordinal'],how='left',validate='one_to_one')
  data.append(g)
 p=pd.concat(data,ignore_index=True);p.to_parquet(OUT/'lagged_panel.parquet',index=False);transitions=[]
 for (heat,scope,period),g in p.groupby(['heat_definition','scope','period']):
  pairs=[('heat_then_diffusion',(g.state=='P1D1H1')&g.state_lag1.str.endswith('D0H1',na=False),(g.state=='P1D1H1')&g.state_lag1.str.endswith('D1H1',na=False)),('retreat_vs_persistweak',(g.state=='P0D0H0')&g.state_lag1.eq('P1D1H1'),(g.state=='P0D0H0')&g.state_lag1.eq('P0D0H0'))]
  for label,a,b in pairs:
   va=g[a];vb=g[b]
   if min(len(va),len(vb))>=1:transitions.append(dict(heat_definition=heat,scope=scope,period=period,signal=g.signal.iloc[0],transition=label,n_first=len(va),n_reference=len(vb),difference=va.next_return.mean()-vb.next_return.mean()))
 tr=pd.DataFrame(transitions);tr.to_csv(OUT/'prespecified_transitions.csv',index=False);features=['p','d','h','p_lag1','d_lag1','h_lag1','p_lag2','d_lag2','h_lag2'];p=p.dropna(subset=features).groupby(['heat_definition','scope','period']).filter(lambda g:len(g)>=6);rows=[];audit=[]
 for (heat,scope),g in p.groupby(['heat_definition','scope']):
  g=g.sort_values(['signal','code']).copy();sectors=sorted(g.sector.unique());sectorcols=pd.get_dummies(g.sector).reindex(columns=sectors,fill_value=0).to_numpy(dtype=float)[:,1:]
  xbase=np.column_stack([np.ones(len(g)),sectorcols]);loc={idx:i for i,idx in enumerate(g.index)}
  for signal,cur in g[g.signal.ge('2024-01-01')].groupby('signal'):
   train=g[g.signal.ge(signal-pd.Timedelta(weeks=104))&g.signal.lt(signal)&g.exit.le(signal)]
   if train.period.nunique()<52:continue
   ti=[loc[i] for i in train.index];ci=[loc[i] for i in cur.index];preds={};outcomes={}
   assert train.exit.max()<=signal
   for label,cols in [('current',features[:3]),('memory1',features[:6]),('memory2',features)]:
    xx=np.column_stack([xbase[ti],train[cols].to_numpy()]);test=np.column_stack([xbase[ci],cur[cols].to_numpy()]);b=np.linalg.lstsq(xx,train.target,rcond=None)[0];pred=test@b;chosen=np.argsort(-pred,kind='stable')[:3];ic=pd.Series(pred).corr(pd.Series(cur.next_return.to_numpy()),method='spearman');value=cur.iloc[chosen].next_return.mean()-cur.next_return.mean();preds[label]=pred;outcomes[label]=(ic,value)
   for label,(ic,value) in outcomes.items():rows.append(dict(heat_definition=heat,scope=scope,period=cur.period.iloc[0],signal=signal,year=signal.year,model=label,n=len(cur),train_weeks=train.period.nunique(),IC=ic,top3_excess=value,IC_delta=ic-outcomes['current'][0],return_delta=value-outcomes['current'][1]))
   audit.append(dict(heat_definition=heat,scope=scope,signal=signal,train_first=train.signal.min(),train_last=train.signal.max(),last_label_exit=train.exit.max(),test_entry=cur.entry.min(),train_weeks=train.period.nunique()))
 r=pd.DataFrame(rows);r.to_csv(OUT/'rolling_predictions.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'training_audit.csv',index=False);cal=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611195);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  if g[col].notna().sum()<12:return [np.nan,np.nan]
  a=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);b=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975])
 sums=[]
 for keys,g in r.groupby(['heat_definition','scope','model']):
  for col in ['IC','top3_excess','IC_delta','return_delta']:
   lo,hi=ci(g,col);sums.append(dict(heat_definition=keys[0],scope=keys[1],model=keys[2],metric=col,weeks=int(g[col].notna().sum()),mean=g[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);ts=[]
 if len(tr):
  for keys,g in tr.groupby(['heat_definition','scope','transition']):
   lo,hi=ci(g,'difference');ts.append(dict(heat_definition=keys[0],scope=keys[1],transition=keys[2],weeks=len(g),difference=g.difference.mean(),ci_low=lo,ci_high=hi))
 ts=pd.DataFrame(ts);ts.to_csv(OUT/'transition_summary.csv',index=False);r.groupby(['heat_definition','scope','model','year']).agg(weeks=('IC','size'),IC=('IC','mean'),return_delta=('return_delta','mean')).to_csv(OUT/'yearly.csv')
 lines=['# 三坐标的周度记忆：观察来路是否有用','','固定P/D/H定义，不遍历8³路径挑最高收益。热度按换手和涨停密度两种既有定义分别报告。相邻自然周精确匹配且ETF代码相同，假期空周、缺失周、跨年度代表更替不填补。', '', '## 预定路径','','同样当前三者上升，比较此前热度已升但扩散未升（先热后扩散）与此前热度扩散均升（持续扩散）。同样当前三者未升，比较从此前三者上升退下与连续未升。仅在同周两类均存在时比较，至少各1只，行业风险仍有混杂。','',ts.to_string(index=False),'', '## 历史逐周滚动检验','','当前三坐标连续值先在同周行业截面取百分位，模型为线性OLS、含行业哑变量及截距。基准只用当前3项；记忆1加上周3项；记忆2再加上上上周3项。三模型都用完整2周特征的相同样本，且每周至少6只ETF，训练固定过去104自然周、至少52个不同有效周，所有训练标签须在当前信号收盘前已完成。行业哑变量代表已知行业身份，非资金机制。', '', '测试信号2024起；不是新时间样本外，因为这些历史此前已经研究。IC为下一周截面排名相关，前3等权相对同池均值只作诊断，未优化持仓数、模型或窗口。不同模型的收益差直接配对。','',s.to_string(index=False),'', '追加特征可以拟合历史，不保证未来。稀少路径不足以支持状态机，重复旧样本、多重探索未校正；置信区间6日历月循环块5000次，少于12周不报区间。模型系数变化和相关性不证明主力、热点生命周期或因果。', '', '无交易成本整手现金账户、实际换仓与可成交模拟，不报告账户年化/夏普/alpha/beta/最大回撤修复/换手调仓频率；实盘不变。', '', '[滚动统计](summary.csv) · [训练时点审计](training_audit.csv) · [路径明细](prespecified_transitions.csv) · [逐年](yearly.csv)']
 (OUT/'三坐标的周度记忆检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(prediction_rows=len(r),models_same_complete_lag_panel=True,no_unrealized_training_labels=True,calendar_week_exact_lags=True,no_live_change=True),indent=2));print(ts.to_string(index=False));print(s[s.metric.isin(['IC_delta','return_delta'])].to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
