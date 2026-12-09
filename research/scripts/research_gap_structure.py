"""Separate recovery from giveback; broad historical within-industry tests, no live changes."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_gap_structure_results'
FEATURES=['recovery','giveback','up_follow','down_follow','repair_balance']
RULES={'price20':('past20',False),'recovery':('recovery',False),'avoid_giveback':('giveback',True),'repair_balance':('repair_balance',False)}


def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(hypotheses='low-open rise may reflect buying support; high-open fall may reflect selling; directions frozen, not reversed after returns',formulas='recovery=E[-g*u I(g<0,u>0)]/var(r); giveback=E[-g*u I(g>0,u<0)]/var(r); up/down_follow=E[g*u I(both>0/both<0)]/var(r); repair_balance=recovery-giveback',window=20,scope='all mapped A-share industry index groups, no precise constituent restriction',validation='historical date/industry demeaned IC, fixed within-industry choices,2020-2022 vs2023-2026 plus earlier old history; no future labels choose winners',no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_alternative_risk_factors_results/ETF_factors.parquet')
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();parts=[];errors=[]
 for code,g in p.groupby('code'):
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').reindex(cal);r=np.log(a.adj_close/a.adj_close.shift());night=np.log(a.open*a.adj_factor/a.adj_close.shift());day=np.log(a.close/a.open);product=night*day;var=r.rolling(20).var().replace(0,np.nan)
  masks=dict(recovery=night.lt(0)&day.gt(0),giveback=night.gt(0)&day.lt(0),up_follow=night.gt(0)&day.gt(0),down_follow=night.lt(0)&day.lt(0));f=pd.DataFrame(index=cal)
  for name,mask in masks.items():
   sign=-1 if name in ['recovery','giveback'] else 1
   f[name]=(sign*product.where(mask,0).where(product.notna())).rolling(20).mean()/var
  f['repair_balance']=f.recovery-f.giveback
  original=-product.rolling(20).mean()/var;reconstructed=f.recovery+f.giveback-f.up_follow-f.down_follow
  good=original.notna()&reconstructed.notna();np.testing.assert_allclose(original[good],reconstructed[good],atol=1e-9,rtol=1e-8);errors.append(dict(code=code,valid_days=int(good.sum()),identity_error=float(abs(original[good]-reconstructed[good]).max()) if good.any() else None))
  f=f.reindex(g.signal);f['code']=code;f.index.name='signal';parts.append(f.reset_index())
 f=pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan);q=p.merge(f,on=['signal','code'],validate='one_to_one');q.to_parquet(OUT/'ETF_gap_features.parquet',index=False);pd.DataFrame(errors).to_csv(OUT/'decomposition_checks.csv',index=False)
 eligible=q[np.isfinite(q[FEATURES+['past20']]).all(axis=1)].copy();ics=[];events=[];coverage=[]
 for signal,g in eligible.groupby('signal'):
  counts=g.groupby('industry').size();g=g[g.industry.isin(counts[counts.ge(2)].index)].copy()
  coverage.append(dict(signal=signal,ETF=g.code.nunique(),indexes=g.key.nunique(),industries=g.industry.nunique()))
  if g.industry.nunique()<3:continue
  for h in [1,4]:
   # Membership and rankings are fixed first; diagnostics only then inspect label availability.
   known=g[g[f'return_{h}'].notna()].copy()
   known=known[known.groupby('industry').industry.transform('size').ge(2)]
   if len(known)>=10:
    cols=FEATURES+['past20',f'return_{h}'];v=known[cols]-known.groupby('industry')[cols].transform('mean')
    for name in FEATURES+['past20']:
     ic=v[name].corr(v[f'return_{h}'],method='spearman') if v[name].nunique()>1 else np.nan
     ics.append(dict(signal=signal,horizon=h,factor=name,IC=ic,weak=bool(g.weak.iloc[0]),indexes=len(known)))
   for industry,a in g.groupby('industry'):
    chosen={name:a.sort_values([feature,'liquidity','code'],ascending=[ascending,False,True]).iloc[0] for name,(feature,ascending) in RULES.items()}
    if not a[f'return_{h}'].notna().all():continue
    for name,b in chosen.items():events.append(dict(signal=signal,horizon=h,industry=industry,rule=name,gross=b[f'return_{h}'],baseline=a[f'return_{h}'].mean(),price=chosen['price20'][f'return_{h}'],weak=bool(a.weak.iloc[0]),code=b.code))
 ic=pd.DataFrame(ics);ic.to_csv(OUT/'date_IC.csv',index=False);e=pd.DataFrame(events);e.to_csv(OUT/'industry_choices.csv',index=False);summaries=[]
 dates=e.groupby(['signal','horizon','rule','weak'])[['gross','baseline','price']].mean().reset_index();dates['excess']=dates.gross-dates.baseline;dates['vs_price']=dates.gross-dates.price;dates.to_csv(OUT/'date_choices.csv',index=False)
 scopes=[('all',None),('before2020',(-999,2019)),('2020-2022',(2020,2022)),('2023-2026',(2023,2026))]
 for scope,bounds in scopes:
  a=dates if bounds is None else dates[dates.signal.dt.year.between(*bounds)]
  for (h,rule,weak),g in a.groupby(['horizon','rule','weak']):
   lo,hi=block_interval(g,'vs_price');summaries.append(dict(scope=scope,horizon=h,rule=rule,weak=weak,dates=len(g),gross=g.gross.mean(),baseline=g.baseline.mean(),vs_price=g.vs_price.mean(),low=lo,high=hi))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'selection_summary.csv',index=False);iis=[]
 for (h,name,weak),g in ic.groupby(['horizon','factor','weak']):
  lo,hi=block_interval(g,'IC');iis.append(dict(horizon=h,factor=name,weak=weak,dates=len(g),IC=g.IC.mean(),low=lo,high=hi))
 ii=pd.DataFrame(iis);ii.to_csv(OUT/'IC_summary.csv',index=False)
 dates.assign(year=dates.signal.dt.year).groupby(['horizon','rule','weak','year']).agg(dates=('signal','size'),gross=('gross','mean'),vs_price=('vs_price','mean')).to_csv(OUT/'yearly.csv')
 pd.DataFrame(coverage).to_csv(OUT/'period_coverage.csv',index=False)
 cov=dict(catalog_ETF=1283,source_ETF=600,source_index_groups=405,mapped_ETF=p.code.nunique(),mapped_index_groups=p.key.nunique(),eligible_ETF=eligible.code.nunique(),eligible_indexes=eligible.key.nunique(),industries=eligible.industry.nunique(),missing_features=len(q)-len(eligible),selection_dates=dates.signal.nunique(),selection_ETF=e.code.nunique(),first_signal=str(dates.signal.min().date()),last_signal=str(dates.signal.max().date()),label_end='2026-11-13',all_daily_decomposition_checks_passed=True,no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 隔夜与日内结构分解：承接与回落分开','',
 '## 定义','',
 'g=log(复权开盘/前复权收盘)，u=log(收盘/开盘)，r=g+u，σ²=最近20日日收益样本方差。','',
 '$$L=\\frac{\\operatorname{Mean}_{20}[-gu\\mathbf1_{g<0,u>0}]}{\\sigma^2},\\quad H=\\frac{\\operatorname{Mean}_{20}[-gu\\mathbf1_{g>0,u<0}]}{\\sigma^2}.$$','',
 'L为低开回升贡献，H为高开回落贡献；分母为每日收益波动，零或缺失未知。均值在完整20日上取，非该类事件的日子记0，因此同时反映频率与幅度，不是条件平均回升强度。','',
 '$$U=\\frac{\\operatorname{Mean}_{20}[gu\\mathbf1_{g>0,u>0}]}{\\sigma^2},\\quad D=\\frac{\\operatorname{Mean}_{20}[gu\\mathbf1_{g<0,u<0}]}{\\sigma^2},\\quad G=L+H-U-D.$$','',
 '修复净倾向定义为L-H。四项分解逐ETF全日序列校验原G恒等式；它只是开收盘结构，不能证明买卖方是谁或资金意图。L高并不保证后续上涨，H低也可能仅是极少跳空。','',
 '## 同行业选择验证','',s.to_markdown(index=False),'',
 '预先固定高L、低H、高(L-H)三个方向；价格20日最高作对照。每信号行业至少2指数、至少3行业，先选择再检查标签，不用未来标签替补。只有该行业全组标签成熟才计相同支持比较；每行业等权再每周等权。均为独立事件毛收益，非连续账户；不用双边空仓避险解释行业选择结果。','',
 '## 行业内去均值排序相关','',ii.to_markdown(index=False),'',
 '同期同行业内先减各行业均值，再计算跨指数排名相关；缺标签只影响诊断支持，不改变预先选择。板块相关性、重叠四周标签仍在，半年块2000次区间未校正历史重复探索。','',
 '## 覆盖与限制','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '使用全部可映射相关行业产品的事前同指数代表，非原5持仓；静态名称映射、退市不全和原短周过滤等限制继承。扩大古早价格样本不等于真正样本外，不用产品数冒充独立行情周期。选择覆盖更早历史与此前精确成分模型2023—2026支持不同，不能跨池把收益差归因新因子。逐期池规模与逐年失败结果保留。','',
 '截至11月13日成熟标签，不声称最新行情。无实盘或看板更改，不按本轮最优方向改名倒转，不调空仓阈值。正式净账户与费用/100份/夏普/Alpha/Beta/回撤修复等四档回测尚未建立，不能将事件均值当账户收益。','',
 '[逐年](yearly.csv) · [逐期池](period_coverage.csv) · [恒等式校验](decomposition_checks.csv)']
 (OUT/'隔夜日内分解与市场规律验证.md').write_text('\n'.join(report),encoding='utf-8');print(s[(s.horizon==4)&s.weak].to_string(index=False));print(ii[(ii.horizon==4)&ii.weak].to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 e=pd.read_csv(OUT/'industry_choices.csv',parse_dates=['signal']);e=e[e.rule.eq('avoid_giveback')&e.horizon.eq(4)&e.weak].copy();e['gain']=e.gross-e.price
 recent=e[e.signal.ge('2023-01-01')];rows=[]
 for industry in sorted(recent.industry.unique()):
  g=recent[recent.industry.ne(industry)].groupby('signal').gain.mean().reset_index();lo,hi=block_interval(g,'gain');rows.append(dict(excluded=industry,dates=len(g),gain=g.gain.mean(),low=lo,high=hi))
 pd.DataFrame(rows).to_csv(OUT/'leave_industry.csv',index=False)
 start=e[e.signal.ge('2020-01-01')].signal.min();fixed=set(e.loc[e.signal.eq(start),'industry']);fs=e[e.signal.ge(start)&e.industry.isin(fixed)].groupby('signal').gain.mean().reset_index();lo,hi=block_interval(fs,'gain')
 (OUT/'fixed_industry.json').write_text(json.dumps(dict(fixed_at=str(start.date()),industries=sorted(fixed),dates=len(fs),gain=fs.gain.mean(),low=lo,high=hi),ensure_ascii=False,indent=2),encoding='utf-8')
 x=pd.read_csv(OUT/'yearly.csv');x=x[x.horizon.eq(4)&x.weak&x.rule.eq('avoid_giveback')]
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained');ax.bar(x.year,x.vs_price*100);ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('每期四周收益差均值（百分点）');ax.set_title('弱市：少高开回落减追20日涨幅｜事件均值、未扣费');ax.set_xticks(x.year);fig.savefig(OUT/'yearly_gain.png',dpi=160);plt.close(fig)
 p=OUT/'隔夜日内分解与市场规律验证.md';s=p.read_text(encoding='utf-8')
 text='''## 本轮发现

更长价格池提供397个可比较信号周，实际选择193只ETF，背景209只/140指数/25行业。分解恒等式逐代码全部通过。低开回升强并未稳定优于追涨；低高开回落的方向更有一致线索，但尚非成熟规律。

弱市四周2020—2022年避免高开回落相对价格20日领涨平均+0.272个百分点，区间[-0.009,+0.588]；2023—2026年+0.224个百分点，区间[-0.039,+0.509]。2020—2026各年点估计都正，但每年样本少；2020前43周反而-0.091个百分点。弱市一周近期差+0.089个百分点，未经多重比较校正。

2023—2026年避免高开回落的四周实际毛收益均值仅+0.179%，2022/2023/2026分年分别-1.735%/-1.203%/-0.596%，仍有明显弱市损耗。这里不是年度收益或连续账户，微小优势未证明能覆盖实际换仓成本。行业内排名IC也没有确认稳定预测信息。

谨慎解释：同一行业的细分ETF或有日内卖压结构差异，但低高开回落也可能是低隔夜幅度、风格/波动暴露等混杂。下一步控制这些暴露，再检验是否存在独立增量；不能把开收盘现象解释成确定的主力行为，不新增空仓或买卖规则。

![逐年差值](yearly_gain.png)

'''
 if '## 本轮发现' not in s:s=s.replace('## 定义',text+'## 定义',1)
 s+='\n\n[剔除单行业](leave_industry.csv) · [固定2020起始行业集合](fixed_industry.json)。固定集合并非固定产品，不能避免全部存续偏差。\n'
 p.write_text(s,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
