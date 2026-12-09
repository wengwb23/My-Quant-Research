"""Fixed current cohort t,t-5,t-10 transitions for three low-breadth-overlap candidates."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_factor_transitions_results'
FACTORS=['vol_stability','amount_balance','gap_repair']


def partial(g,x,level):
 a=g.dropna(subset=[x,level,'gross','B','prediction','market_past20'])
 if len(a)<40:return dict(dates=len(a),status='insufficient')
 b=a.B.to_numpy();raw=a[[level,x]].to_numpy();raw=(raw-raw.mean(axis=0))/raw.std(axis=0)
 X=np.column_stack([np.ones(len(a)),b,b*b,a.market_past20,a.prediction,raw]);y=a.gross.to_numpy();beta=np.linalg.lstsq(X,y,rcond=None)[0][-1]
 blocks=a.signal.dt.year*2+a.signal.dt.month.gt(6).astype(int);ii=[np.flatnonzero(blocks.eq(k)) for k in sorted(blocks.unique())];rng=np.random.default_rng(1124);values=[]
 for ids in rng.integers(0,len(ii),size=(2000,len(ii))):
  ind=np.concatenate([ii[i] for i in ids])
  if np.linalg.matrix_rank(X[ind])==X.shape[1]:values.append(np.linalg.lstsq(X[ind],y[ind],rcond=None)[0][-1])
 lo,hi=np.quantile(values,[.025,.975]) if values else [np.nan,np.nan]
 return dict(dates=len(a),status='descriptive',coefficient=beta,low=lo,high=hi,blocks=len(ii))


def main():
 OUT.mkdir(exist_ok=True)
 p=pd.read_parquet(ROOT/'research/results/research_alternative_risk_factors_results/ETF_factors.parquet')
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();pieces=[]
 for code,g in p.groupby('code'):
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').reindex(cal);r=np.log(a.adj_close/a.adj_close.shift());sr=a.adj_close/a.adj_close.shift()-1;v=r.rolling(5).std();amount=a.amount.where(a.amount.gt(0));day=np.log(a.close/a.open);night=np.log((a.open*a.adj_factor)/a.adj_close.shift())
  f=pd.DataFrame(index=cal);f['vol_stability']=-v.rolling(20).std()/v.rolling(20).mean().replace(0,np.nan)
  f['amount_balance']=np.log(amount.where(sr.gt(0)).rolling(20,min_periods=3).mean()/amount.where(sr.lt(0)).rolling(20,min_periods=3).mean())
  f['gap_repair']=-(night*day).rolling(20).mean()/r.rolling(20).var().replace(0,np.nan)
  z=pd.concat([f.add_suffix('_0'),f.shift(5).add_suffix('_5'),f.shift(10).add_suffix('_10')],axis=1).reindex(g.signal);z['code']=code;z.index.name='signal';pieces.append(z.reset_index())
 raw=pd.concat(pieces,ignore_index=True).replace([np.inf,-np.inf],np.nan);z=p[['signal','code','key','industry','market_past20']].merge(raw,on=['signal','code'],validate='one_to_one');z.to_parquet(OUT/'ETF_endpoint_factors.parquet',index=False);records=[]
 for signal,g in z.groupby('signal'):
  for factor in FACTORS:
   cols=[factor+'_'+str(k) for k in [0,5,10]];a=g.dropna(subset=cols);sector=a.groupby('industry')[cols].mean()
   if len(sector)<10:continue
   vals=sector.median();now,old,older=vals.to_numpy();change=now-old;previous=old-older
   phase='continued_up' if change>1e-12 and previous>1e-12 else ('turned_up' if change>1e-12 else ('turned_down' if previous>1e-12 else 'continued_down'))
   records.append(dict(signal=signal,factor=factor,level=now,change5=change,acceleration=change-previous,phase=phase,ETF=a.code.nunique(),indexes=a.key.nunique(),industries=len(sector),market_past20=g.market_past20.iloc[0]))
 f=pd.DataFrame(records);f.to_csv(OUT/'market_transitions.csv',index=False)
 d=pd.read_csv(ROOT/'research/results/research_opportunity_quality_results/quality_dates.csv',parse_dates=['signal']).merge(f,on='signal',validate='many_to_many')
 results=[];controlled=[]
 for (factor,h,weak),g in d.dropna(subset=['gross']).groupby(['factor','horizon','weak']):
  for col in ['change5','acceleration']:controlled.append(dict(factor=factor,horizon=h,weak=weak,feature=col,**partial(g,col,'level')))
  for phase,a in g.groupby('phase'):
   lo,hi=block_interval(a,'gross');results.append(dict(factor=factor,horizon=h,weak=weak,phase=phase,dates=len(a),gross=a.gross.mean(),low=lo,high=hi,hit=a.gross.gt(0).mean()))
 s=pd.DataFrame(results);c=pd.DataFrame(controlled);s.to_csv(OUT/'phase_summary.csv',index=False);c.to_csv(OUT/'controlled_changes.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['factor','horizon','weak','phase','year']).agg(dates=('signal','size'),gross=('gross','mean')).to_csv(OUT/'yearly.csv')
 cov=dict(background_ETF=p.code.nunique(),background_indexes=p.key.nunique(),industries=p.industry.nunique(),factor_dates=f.signal.nunique(),evaluation_dates=d.signal.nunique(),label_end='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 三类因子的时间结构','',
 '相同信号时已选定的ETF代表，在t、t-5、t-10三个实际交易日上计算因子。同因子三个端点完整的固定ETF/行业集合先行业均值，再行业中位数，避免产品进出制造转向。不是前一个稀疏弱市记录。五日变化Δ=F(t)-F(t-5)，加速度Γ=F(t)-2F(t-5)+F(t-10)。','',
 '四个状态仅按变化符号描述：continued_up两段皆正，turned_up前段非正本段正，turned_down前段正本段非正，continued_down两段皆非正。1e-12只是数值容差，平值归非正，不称严格下降。上升不自动叫压力释放：成交平衡和隔夜反向均不具有预设的“越高越好”经济含义。','',
 '## 控制水平后的变化信息','',c.to_markdown(index=False),'',
 '描述回归控制当前水平、B、B平方、CSI30020日涨跌与原模型预测，分别加标准化变化或加速度；未同时放二者。半年整块2000次区间，重复尝试未做全路径校正，不能从单格显著断言可交易。','',
 '## 四种状态','',s.to_markdown(index=False),'',
 '冻结此前模型选择，不按未来收益选行业；所有收益是未来1/4周独立事件均值，非连续资金账户，四周重叠。大方向及逐年稳定性要共同看，不按本轮胜者反向设置空仓门槛。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '全部相关背景209ETF/140指数/25行业；逐期固定共同端点的实际ETF、指数与行业数见market_transitions.csv。源目录1283不等于本轮全已用，继承静态映射、退市不全、短周筛选及老标签支持限制。未补未来缺失、未用分钟数据，因子不能识别国家队或资金意图。不是新增样本外，未修改实盘或看板。无净账户回测，统一规范账户指标与四档现金回测不适用。','',
 '[变化与覆盖](market_transitions.csv) · [逐年](yearly.csv) · [原始三端点](ETF_endpoint_factors.parquet)']
 (OUT/'低重叠因子的变化与转向研究.md').write_text('\n'.join(report),encoding='utf-8');print(c[(c.horizon==4)&c.weak].to_string(index=False));print(s[(s.horizon==4)&s.weak].to_string(index=False))

if __name__=='__main__':main()
