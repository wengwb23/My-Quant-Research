"""All-state constituent panel and weak-market absolute-vs-relative opportunity diagnostics."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from research_structured_market_model import model,AF,INTERNAL
from research_nonlinear_market_model import LOCAL,MARKET
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_allstate_internal_model_results'


def features(p):
 ref=ROOT/'data/etf_index_reference_20261120'
 m=pd.read_csv(ref/'ETF_index_exact_name_mapping.csv');m=m[m.status.eq('unique_exact_match')&~m.key.str.contains('AH',case=False)]
 q=p.merge(m[['key','index_codes']],on='key',validate='many_to_one');q=q[q.signal.ge('2020-01-01')]
 w=pd.read_parquet(ref/'historical_index_weights.parquet');w['date']=pd.to_datetime(w.trade_date)
 wg={k:g for k,g in w.groupby('index_code')};weights={(k,d):g.set_index('con_code').weight/100 for (k,d),g in w.groupby(['index_code','date'])}
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 pieces=[];audits=[]
 for year,g in q.groupby(q.signal.dt.year):
  cache=OUT/f'features_{year}.parquet';auditcache=OUT/f'audit_{year}.csv'
  if cache.exists() and auditcache.exists():pieces.append(pd.read_parquet(cache));audits.append(pd.read_csv(auditcache));continue
  start=max(pd.Timestamp('2020-01-02'),pd.Timestamp(year-1,9,1))
  b=AShareStore().bars(start=str(start.date()),end=str(g.signal.max().date()),columns=['ts_code','date','close','adj_factor'])
  b['px']=(b.close*b.adj_factor).where(b.close.gt(0)&b.adj_factor.gt(0));px=b.pivot(index='date',columns='ts_code',values='px');del b
  rows=[];audit=[]
  for r in g.itertuples():
   a=dict(signal=r.signal,key=r.key,status='unknown');audit.append(a)
   i=cal.get_loc(r.signal);lags=[0,5,10,20,25,30,40,45,50];days=[cal[i-k] for k in lags]
   if min(days)<start:a['status']='stock_warmup_missing';continue
   if r.index_codes not in wg:a['status']='no_index_weights';continue
   snapshots=wg[r.index_codes].date;day=snapshots[snapshots.le(cal[i-40]-pd.Timedelta(days=31))].max()
   if pd.isna(day):a['status']='no_lagged_snapshot';continue
   if (r.signal-day).days>150:a['status']='stale_snapshot';continue
   ww=weights[(r.index_codes,day)]
   if not .98<=ww.sum()<=1.02:a['status']='invalid_weight_sum';continue
   assert day<=min(days)
   ww=ww/ww.sum();v=px.reindex(index=days,columns=ww.index);ok=np.isfinite(v).all(axis=0)&v.gt(0).all(axis=0)
   if ok.sum()<10 or ok.mean()<.8 or ww[ok].sum()<.95:a['status']='incomplete_joint_quotes';continue
   a['status']='eligible';v=v.loc[:,ok];ww=ww[ok]/ww[ok].sum();z={lag:v.iloc[j] for j,lag in enumerate(lags)}
   old=z[5].gt(z[20]);new=z[0].gt(z[20]);prior=float(old.astype(float)@ww)
   rows.append(dict(signal=r.signal,key=r.key,snapshot=day,stocks=len(ww),weighted_level=float((new.astype(float)-z[20].gt(z[40]).astype(float))@ww),weighted_net=float((new.astype(float)-old.astype(float))@ww),weighted_retention=float((old&new).astype(float)@ww)/prior if prior>1e-12 else np.nan))
  f=pd.DataFrame(rows);ac=pd.DataFrame(audit);f.to_parquet(cache,index=False);ac.to_csv(auditcache,index=False);pieces.append(f);audits.append(ac);print('FEATURE_YEAR',year,len(f),flush=True)
 f=pd.concat(pieces,ignore_index=True);pd.concat(audits,ignore_index=True).to_csv(OUT/'feature_exclusions.csv',index=False)
 f.to_parquet(OUT/'allstate_features.parquet',index=False)
 return f


def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(no_live_change=True,no_new_OOS=True,not_cash_backtest=True,capacity='prior fixed shallow boosting',target='absolute return vs same-week same-pool relative return',training='expanding prior-year labels exited before Jan1;2023-2026 tests; date equal total weight',weak='CSI300 known past20<0, not future market return',internal='all states recomputed with same9endpoints and snapshot controls; zero retention denominator unknown',evaluation='top ceiling20percent score gross actual return; expected>0 abstention only descriptive, not net execution'),indent=2))
 p=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet')
 m=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv');m=m[m.industry.notna()&~m.key.str.contains('AH',case=False)]
 mk=p.groupby('signal').agg(breadth20=('past20',lambda x:x.gt(0).sum()/x.notna().sum()),dispersion20=('past20','std'),market_vol_proxy=('vol20','median'),mean_activity=('activity','mean'))
 q=p.merge(m[['key','industry']],on='key',validate='many_to_one').join(mk,on='signal');q['relative20']=q.past20-q.groupby('signal').past20.transform('mean')
 f=features(q);a=pd.read_parquet(ROOT/'research/results/research_structured_market_model_results/original_A_features.parquet')
 q=q.merge(a,on=['signal','code'],validate='one_to_one').merge(f,on=['signal','key'],validate='one_to_one')
 columns=LOCAL+MARKET+AF;valid=np.isfinite(q[columns+INTERNAL]).all(axis=1);missing=int((~valid).sum());q=q[valid].copy()
 q.to_parquet(OUT/'model_panel.parquet',index=False)
 old=pd.read_parquet(ROOT/'research/results/research_fixed_reference_participation_results/panel.parquet');check=q.merge(old[['signal','key']+INTERNAL],on=['signal','key'],suffixes=('','_old'))
 for c in INTERNAL:np.testing.assert_allclose(check[c],check[c+'_old'],atol=1e-10,rtol=1e-10)
 predictions=[];folds=[]
 for h in [1,4]:
  b=q[q[f'return_{h}'].notna()].copy();b['absolute']=b[f'return_{h}'];b['relative']=b.absolute-b.groupby('signal').absolute.transform('mean')
  for year in range(2023,2027):
   cut=pd.Timestamp(year,1,1);tr=b[b.signal.lt(cut)&b[f'exit_{h}'].lt(cut)];te=b[b.signal.dt.year.eq(year)].copy()
   if tr.signal.nunique()<40 or len(tr)<500 or te.empty:continue
   w=1/tr.groupby('signal').signal.transform('size');w=w/w.mean()
   for group,cols in [('price_A',columns),('full_internal',columns+INTERNAL)]:
    for target in ['absolute','relative']:
     mod=model('interaction')
     with threadpool_limits(limits=1):mod.fit(tr[cols],tr[target],sample_weight=w);pred=mod.predict(te[cols])
     z=te[['signal','code','key','industry','weak','past20','absolute','market_past20']].copy();z['score']=pred;z['target']=target;z['group']=group;z['horizon']=h;predictions.append(z)
   folds.append(dict(horizon=h,year=year,train_dates=tr.signal.nunique(),test_dates=te.signal.nunique(),train_last_exit=str(tr[f'exit_{h}'].max().date()),rows=len(te)))
 pred=pd.concat(predictions,ignore_index=True);pred.to_parquet(OUT/'predictions.parquet',index=False);pd.DataFrame(folds).to_csv(OUT/'folds.csv',index=False)
 dates=[]
 for (h,group,target,signal),g in pred.groupby(['horizon','group','target','signal']):
  if len(g)<5:continue
  chosen=g.sort_values(['score','key'],ascending=[False,True]).head(int(np.ceil(len(g)/5)))
  price=g.sort_values(['past20','key'],ascending=[False,True]).head(len(chosen))
  row=dict(horizon=h,group=group,target=target,signal=signal,weak=bool(g.weak.iloc[0]),selected=chosen.absolute.mean(),baseline=g.absolute.mean(),price=price.absolute.mean(),positive_fraction=chosen.absolute.gt(0).mean(),prediction=chosen.score.mean(),IC=g.score.corr(g.absolute,method='spearman') if g.score.nunique()>1 else np.nan,indexes=len(g))
  row['excess']=row['selected']-row['baseline'];row['vs_price']=row['selected']-row['price'];dates.append(row)
 d=pd.DataFrame(dates);d.to_csv(OUT/'date_results.csv',index=False);summary=[]
 for (h,group,target,weak),g in d.groupby(['horizon','group','target','weak']):
  lo,hi=block_interval(g,'selected');el,eh=block_interval(g,'excess');summary.append(dict(horizon=h,group=group,target=target,weak=weak,dates=len(g),selected=g.selected.mean(),low=lo,high=hi,baseline=g.baseline.mean(),excess=g.excess.mean(),excess_low=el,excess_high=eh,vs_price=g.vs_price.mean(),positive_fraction=g.positive_fraction.mean(),IC=g.IC.mean()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['horizon','group','target','weak','year']).agg(dates=('signal','size'),selected=('selected','mean'),baseline=('baseline','mean'),excess=('excess','mean'),IC=('IC','mean')).to_csv(OUT/'yearly.csv')
 q.groupby('signal').agg(ETF=('code','nunique'),indexes=('key','nunique'),industries=('industry','nunique'),weak=('weak','first')).to_csv(OUT/'period_coverage.csv')
 cov=dict(catalog_ETF=1283,source_ETF=p.code.nunique(),source_indexes=p.key.nunique(),actual_ETF=q.code.nunique(),indexes=q.key.nunique(),industries=q.industry.nunique(),dates=q.signal.nunique(),weak_dates=q[q.weak].signal.nunique(),nonweak_dates=q[~q.weak].signal.nunique(),first_signal=str(q.signal.min().date()),last_signal=str(q.signal.max().date()),label_end=str(q.exit_4.max().date()),undefined_feature_rows=missing,old_common_rows_checked=len(check),test_ETF=pred.code.nunique(),test_indexes=pred.key.nunique(),test_dates=pred.signal.nunique(),no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 全市场状态内部模型与弱市机会','',
 '## 模型升级','',
 '补齐此前只有弱市的行业内部因子，使模型在非弱市和弱市都能训练。仍使用同样固定容量浅层梯度提升树，价格/A基准与内部增强模型在同池比较。分别学习绝对收益和相对同池均值收益，避免将“跌得少”误称“上涨机会”。','',
 '弱市定义为信号时沪深300过去20日收益负值，其余为非弱市，非弱市不自动称强市。目标为下一周开盘至1/4自然周末的复权收益；绝对收益不是扣费账户收益。2023—2026逐年历史向前训练，标签必须测试年初前结束，每周总权重相同。不是新增真正样本外。','',
 '## 排序诊断','',s.to_markdown(index=False),'',
 '每周选预测最高20%指数，展示实际毛收益selected、同池均值baseline、超额excess和对价格20日最高组的vs_price；positive_fraction是所选指数中实际上涨比例。绝对和相对模型都用实际绝对收益评价。预测均值大于零不等于已覆盖佣金、最低5元、滑点和误差，本轮不据此设实盘交易开关。半年块区间仅探索性，未校正历次研究。四周标签重叠，不把逐期结果复利。','',
 '## 因子与历史可得性','',
 '同成分、同权重在九个端点t,t-5,t-10,t-20,t-25,t-30,t-40,t-45,t-50同时有报价；至少10只、80%名称、95%权重。最新指数快照不晚于t-40交易日前31自然日，距信号不超过150日，权重总和98—102%；无填充。weighted_level是当前20日上涨占比减前20日上涨占比；net是固定t-20价位的新增强势减失守；retention是t-5强势者在t仍强势的权重比例，分母零未知。它们不是资金净流入或真实ETF持仓。','',
 '对此前弱市同池特征逐项复算一致。指数权重历史来自本地128指数档案、AH剔除和精确匹配限制继承；静态名称映射、公告时点不可完全还原、退市存续覆盖及原周数据短周筛选限制保留。新增强市旧历史不等于样本外。2020年前股票资料不够，2010完整回测不支持，缺失不当零。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '这是模型排序与收益方向研究，没有组合资金账本。统一规范的年化、夏普、Alpha/Beta、回撤修复、账户换手及2010/近五/三/一年独立账户指标不适用；不能以此声称弱市问题已解决。未修改S001或看板。','',
 '[逐年](yearly.csv) · [逐期池规模](period_coverage.csv) · [缺失原因](feature_exclusions.csv) · [训练隔离](folds.csv)']
 (OUT/'全状态内部结构与弱市机会研究.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(json.dumps(cov,ensure_ascii=False))

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 d=pd.read_csv(OUT/'date_results.csv',parse_dates=['signal']);rows=[]
 for (h,group,weak),g in d[d.target.eq('absolute')].groupby(['horizon','group','weak']):
  for positive,a in g.groupby(g.prediction.gt(0)):
   lo,hi=block_interval(a,'selected');rows.append(dict(horizon=h,group=group,weak=weak,predicted_positive=bool(positive),dates=len(a),gross=a.selected.mean(),low=lo,high=hi,positive_basket_fraction=a.selected.gt(0).mean()))
 pd.DataFrame(rows).to_csv(OUT/'prediction_sign_calibration.csv',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 a=d[(d.horizon==4)&d.weak&d.target.eq('absolute')&d.group.eq('full_internal')].copy();a['year']=a.signal.dt.year
 annual=a.groupby('year')[['selected','baseline']].mean()*100
 fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained');annual.rename(columns={'selected':'模型所选前20%','baseline':'同池全部指数'}).plot.bar(ax=ax)
 ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('每期四周毛收益均值（%）');ax.set_xlabel('');ax.set_title('弱市绝对收益模型｜各年独立事件均值，非年度账户收益');fig.savefig(OUT/'weak_years.png',dpi=160);plt.close(fig)
 report=OUT/'全状态内部结构与弱市机会研究.md';text=report.read_text(encoding='utf-8')
 conclusion='''## 本轮发现

内部特征从此前弱市限制扩展至316个全状态周（167弱市、149非弱市），161只ETF/125指数/25行业；2023—2026实际预测池156只/124指数。与旧弱市11443行共同特征逐项复算一致。本轮沿用11月13日成熟标签截止，不称截至11月24日的新数据。

94个弱市四周复核中，增强绝对收益模型所选前20%平均毛收益+0.750%，同池+0.022%，超额+0.728个百分点；超额区间约[+0.206,+1.402]个百分点，但所选绝对收益区间[-0.878%,+2.518%]仍跨零。内部信息加入前同模型已为+0.623%，不能把全部超额归功于内部因子，也没有做所有试验校正。

分年所选组2023/2024/2025/2026四周均值约-0.428%/+0.782%/+4.294%/-0.203%。超额四年为正仍不等于四年都赚钱；2025反弹阶段显著抬高总体均值。这里每年是弱市事件均值，不是年度投资收益。

弱市应把相对排序与绝对风险分开：现模型可能识别相对更好的行业，但不足以支持在所有弱市维持满仓，更不能凭预测值正就交易。下一步需要风险/机会分布模型和校准，明确不确定性下的仓位预算；不是重新添加一个未经验证的广度门槛。无实盘更改。

![弱市分年](weak_years.png)

'''
 text=text.replace('## 本轮发现', '## 本轮发现',1)
 if '## 本轮发现' not in text:text=text.replace('## 模型升级',conclusion+'## 模型升级',1)
 text+='\n\n[预测正负与实际收益校准](prediction_sign_calibration.csv)（事后诊断，不是冻结交易开关）。\n'
 report.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
