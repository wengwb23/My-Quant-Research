"""Giveback mechanism controls fitted using prior years only, unchanged raw universe."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_giveback_controls_results'
CONTROLS=['gap_abs','gap_vol','high_open_fraction','high_open_size','vol20','log_liquidity','past5','past20','past60','activity']


def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(question='Does high-open giveback add information beyond jump size, volatility, liquidity, trend and style proxies?',residual='annual past-year Ridge alpha1 predicts giveback from known controls, date total weight equal, no future return target; residual=observed-expected',minimum='500 rows and80 past dates, not market-theoretical constants',selectors='low rawH, low unexpectedH, lowabs_gap,lowvol20,highpast20; frozen directions',style='secondary same-support beta_market/beta_size added to residualization; these are proxies not Barra',no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_gap_structure_results/ETF_gap_features.parquet');cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();rows=[]
 for code,g in p.groupby('code'):
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').reindex(cal);night=np.log(a.open*a.adj_factor/a.adj_close.shift());day=np.log(a.close/a.open);high=night.gt(0).astype(float).where(night.notna());f=pd.DataFrame(index=cal)
  f['gap_abs']=night.abs().rolling(20).mean();f['gap_vol']=night.rolling(20).std();f['high_open_fraction']=high.rolling(20).mean();f['high_open_size']=night.clip(lower=0).rolling(20).mean()
  den=high.rolling(20).sum().where(lambda x:x>=3)
  f['conditional_loss']=(-day).where(high.eq(1),0).where(day.notna()&night.notna()).rolling(20).sum()/den
  f['high_open_down_rate']=(high*day.lt(0)).where(day.notna()).rolling(20).sum()/den
  f=f.reindex(g.signal);f.index.name='signal';f['code']=code;rows.append(f.reset_index())
 q=p.merge(pd.concat(rows),on=['signal','code'],validate='one_to_one');q['log_liquidity']=np.log(q.liquidity.where(q.liquidity.gt(0)))
 af=pd.read_parquet(ROOT/'research/results/research_structured_market_model_results/original_A_features.parquet')[['signal','code','beta_market','beta_size']]
 q=q.merge(af,on=['signal','code'],how='left',validate='one_to_one');q['unexpected_H']=np.nan;q['unexpected_H_style']=np.nan;fits=[]
 for name,cols in [('unexpected_H',CONTROLS),('unexpected_H_style',CONTROLS+['beta_market','beta_size'])]:
  known=np.isfinite(q[cols+['giveback']]).all(axis=1)
  for year in range(2014,2027):
   cut=pd.Timestamp(year,1,1);tr=q[known&q.signal.lt(cut)];te=q[known&q.signal.dt.year.eq(year)]
   if len(tr)<500 or tr.signal.nunique()<80 or te.empty:continue
   w=1/tr.groupby('signal').signal.transform('size');w=w/w.mean();mod=make_pipeline(StandardScaler(),Ridge(alpha=1))
   with threadpool_limits(limits=1):mod.fit(tr[cols],tr.giveback,ridge__sample_weight=w);expected=mod.predict(te[cols])
   q.loc[te.index,name]=te.giveback-expected;fits.append(dict(variant=name,year=year,dates=tr.signal.nunique(),rows=len(tr),last_train_signal=str(tr.signal.max().date())))
 q.to_parquet(OUT/'mechanism_panel.parquet',index=False);pd.DataFrame(fits).to_csv(OUT/'annual_fits.csv',index=False)
 events=[];cov=[]
 for scope,variant in [('price_liquidity','unexpected_H'),('plus_style','unexpected_H_style')]:
  eligible=q[np.isfinite(q[CONTROLS+['giveback',variant]]).all(axis=1)]
  for (signal,industry),g in eligible.groupby(['signal','industry']):
   if len(g)<2:continue
   cov.append(dict(scope=scope,signal=signal,industry=industry,ETFs=g.code.nunique(),indexes=g.key.nunique()))
   choices={}
   for rule,col,ascending in [('price20','past20',False),('rawH','giveback',True),('residualH',variant,True),('lowgap','gap_abs',True),('lowvol','vol20',True)]:choices[rule]=g.sort_values([col,'liquidity','code'],ascending=[ascending,False,True]).iloc[0]
   for h in [1,4]:
    if not g[f'return_{h}'].notna().all():continue
    for rule,a in choices.items():events.append(dict(scope=scope,signal=signal,industry=industry,horizon=h,weak=bool(a.weak),rule=rule,gross=a[f'return_{h}'],price=choices['price20'][f'return_{h}'],raw=choices['rawH'][f'return_{h}'],baseline=g[f'return_{h}'].mean(),code=a.code))
 e=pd.DataFrame(events);counts=e[['scope','signal','industry','horizon']].drop_duplicates().groupby(['scope','signal','horizon']).size();e=e.merge(counts.rename('industries'),on=['scope','signal','horizon']);e=e[e.industries.ge(3)]
 e.to_csv(OUT/'industry_choices.csv',index=False);pd.DataFrame(cov).to_csv(OUT/'period_industry_coverage.csv',index=False)
 d=e.groupby(['scope','signal','horizon','weak','rule'])[['gross','price','raw','baseline']].mean().reset_index();d['vs_price']=d.gross-d.price;d['vs_raw']=d.gross-d.raw;d.to_csv(OUT/'date_choices.csv',index=False);summary=[]
 for period,start,end in [('all',1900,2100),('before2020',1900,2019),('2020-2022',2020,2022),('2023-2026',2023,2026)]:
  for (scope,h,weak,rule),g in d[d.signal.dt.year.between(start,end)].groupby(['scope','horizon','weak','rule']):
   lo,hi=block_interval(g,'vs_price');rl,rh=block_interval(g,'vs_raw');summary.append(dict(period=period,scope=scope,horizon=h,weak=weak,rule=rule,dates=len(g),gross=g.gross.mean(),vs_price=g.vs_price.mean(),low=lo,high=hi,vs_raw=g.vs_raw.mean(),raw_low=rl,raw_high=rh))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['scope','horizon','weak','rule','year']).agg(dates=('signal','size'),gross=('gross','mean'),vs_price=('vs_price','mean'),vs_raw=('vs_raw','mean')).to_csv(OUT/'yearly.csv')
 # Within-date/industry associations between H and possible confounds; descriptive only.
 associations=[]
 for scope,variant in [('price_liquidity','unexpected_H'),('plus_style','unexpected_H_style')]:
  a=q[np.isfinite(q[CONTROLS+['giveback',variant]]).all(axis=1)].copy()
  a=a[a.groupby(['signal','industry']).industry.transform('size').ge(2)]
  for year,g in a.groupby(a.signal.dt.year):
   names=['giveback',variant]+CONTROLS;v=g[names]-g.groupby(['signal','industry'])[names].transform('mean')
   for col in CONTROLS:associations.append(dict(scope=scope,year=year,control=col,raw_H_corr=v.giveback.corr(v[col],method='spearman'),residual_corr=v[variant].corr(v[col],method='spearman')))
 pd.DataFrame(associations).to_csv(OUT/'confound_correlations.csv',index=False)
 audit=dict(background_ETF=p.code.nunique(),background_indexes=p.key.nunique(),background_industries=p.industry.nunique(),missing_price_controls=int((~np.isfinite(q[CONTROLS+['giveback']]).all(axis=1)).sum()),selection_ETF=e.code.nunique(),dates=d.signal.nunique(),first=str(d.signal.min().date()),last=str(d.signal.max().date()),label_end='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 高开回落：跳空、波动、流动性及风格控制','',
 '## 研究设计','',
 '原H=最近20日mean[-g*u*I(g>0,u<0)]/var(r)。本轮增加平均绝对隔夜幅度、隔夜波动、高开频率、正隔夜收益均值；再控制vol20、事前平均成交额对数、过去5/20/60日收益、成交活跃度。风格次级样本再加沪深300/500差代理回归暴露。','',
 '只用信号年之前的数据回归H本身，不用任何未来收益：H=controls预测+unexpected_H。Ridge alpha1冻结，训练每周总权重相同，至少500行/80周；额外低残差选择方向事先固定。残差化只隔离估计可解释部分，不保证非线性独立、因果或单一风格。','',
 '所有低原H、低残差H、低隔夜幅度、低波动、追20日涨幅选择在本层相同支持/日期/行业比较；行业至少2指数、每周至少3行业。先选再查看全组未来标签，未知不替换；按行业等票再按周等票。风格层缺β不填充，独立共同样本比较，不跨池归因收益变化。','',
 '## 结果','',s.to_markdown(index=False),'',
 'vs_price为相对同池追涨，vs_raw为相对同池低原H的收益差。均是独立事件毛收益，非账户回报；四周窗口重叠，半年块2000次区间不校正所有历史重复探索。','',
 '## 额外变量定义','',
 '高开频率=mean20 I(g>0)，高开幅度贡献=mean20 max(g,0)。条件日内净损失=Σ[-u I(g>0)]/ΣI(g>0)，可为负；条件高开后下跌比例=ΣI(g>0,u<0)/ΣI(g>0)。条件变量至少3个高开日才定义，现仅保存用于机制解释，未借结果选新规则。','',
 '## 覆盖','', '```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',
 '使用全部现有可映射相关行业ETF背景209只/140指数/25行业；逐期有效行业、指数数见覆盖文件。源目录1283不等于本轮全用。缺价格控制/历史预热/风格暴露分别未知；保存全行机制面板可审计。沿用静态映射、退市覆盖不全、短周过滤限制；扩旧历史不等于样本外。标签冻结11月13日，不称最新行情。','',
 '未修改实盘或看板；未模拟账户资金、整手与佣金，统一口径净账户指标及四档现金回测不适用，不将微小毛优势视为可交易净优势。','',
 '[逐年](yearly.csv) · [控制变量关联](confound_correlations.csv) · [历史训练隔离](annual_fits.csv) · [逐期覆盖](period_industry_coverage.csv)']
 (OUT/'高开回落的独立信息与混杂检验.md').write_text('\n'.join(report),encoding='utf-8');print(s[(s.period=='2023-2026')&(s.horizon==4)&s.weak].to_string(index=False));print(audit)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 s=pd.read_csv(OUT/'summary.csv');q=pd.read_parquet(OUT/'mechanism_panel.parquet');coverage=[]
 for scope,col in [('price_liquidity','unexpected_H'),('plus_style','unexpected_H_style')]:
  a=q[np.isfinite(q[CONTROLS+['giveback',col]]).all(axis=1)]
  coverage.append(dict(scope=scope,ETFs=a.code.nunique(),indexes=a.key.nunique(),industries=a.industry.nunique(),dates=a.signal.nunique(),rows=len(a),first=str(a.signal.min().date()),last=str(a.signal.max().date())))
 pd.DataFrame(coverage).to_csv(OUT/'scope_coverage.csv',index=False)
 z=s[s.period.eq('2023-2026')&s.scope.eq('price_liquidity')&s.horizon.eq(4)&s.weak].set_index('rule').reindex(['rawH','residualH','lowgap','lowvol'])
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained');ax.errorbar(range(4),z.vs_price*100,yerr=[(z.vs_price-z.low)*100,(z.high-z.vs_price)*100],fmt='o',capsize=4);ax.axhline(0,color='gray',lw=.7)
 ax.set_xticks(range(4),['少原始高开回落','少控制后意外回落','低隔夜跳空','低波动']);ax.set_ylabel('相对同池追20日涨幅的四周收益差（百分点）');ax.set_title('2023—2026弱市94周｜事件毛收益，非因果收益分解');fig.savefig(OUT/'controlled_gain.png',dpi=160);plt.close(fig)
 p=OUT/'高开回落的独立信息与混杂检验.md';text=p.read_text(encoding='utf-8')
 findings='''## 本轮结论

控制混杂后尚未确认高开回落的独立收益信息。2023—2026弱市四周，在同一价格/流动性完整池，低原H相对追20日涨幅约+0.230个百分点，低残差H约+0.126；两者区间均跨零，低残差相对低原H约-0.104个百分点也跨零。低隔夜幅度约+0.121、低波动约+0.181，说明原指标的微小优势尚不能与其他暴露清楚区分。

追加风格代理后另一共同池中，低原H约+0.173、低残差H约+0.076个百分点，仍未确认。原H与高开幅度贡献的同期同行业内Spearman相关，在2023—2026各年平均约0.65；该结构与公式的跳空乘积相符，不是证明资金卖压因果。残差化不是收益归因，不能把减小部分精确宣称是某一风格贡献。

低残差H在2020—2022弱市四周相对追涨约-0.026个百分点，2023和更早2018/19也有失败；它不能替代原策略或空仓判断。保留原H为混合行为描述候选，未升级为独立因子。后续若继续，需把高开事件发生频率、幅度和条件日内净表现分别建模，并检验非线性及条件样本不足，不在本轮收益上找新门槛。

![同池收益差](controlled_gain.png)

'''
 if '## 本轮结论' not in text:text=text.replace('## 研究设计',findings+'## 研究设计',1)
 text+='\n\n[两层实际覆盖](scope_coverage.csv)。不同层的池不同，不能将两层收益数字直接相减归因。\n';p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
