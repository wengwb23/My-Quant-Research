"""Fixed pair signals decomposed ex post into NAV, basis and entry-gap effects."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_pair_nav_audit_results'


def main():
 OUT.mkdir(exist_ok=True)
 e=pd.read_parquet(ROOT/'research/results/research_etf_relative_dynamics_results/same_index_pairs.parquet')
 products=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/all_product_weekly.parquet')
 med=products.groupby(['signal','key']).liquidity.median();e['high_liquidity_pair']=[r.min_liquidity>=med.loc[(r.signal,r.key)] for r in e.itertuples()]
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();cal=cal[cal<=pd.Timestamp('2026-11-13')]
 tailpaths=list((ROOT/'research/results/research_etf_nav_shocks_results/inputs').glob('fund_nav_*.parquet'));tails=pd.concat([pd.read_parquet(p) for p in tailpaths],ignore_index=True) if tailpaths else pd.DataFrame(columns=['ts_code'])
 arrays={};audit=[]
 for code in sorted(set(e.codeA)|set(e.codeB)):
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').reindex(cal)
  navpath=ROOT/f'data/etf_full_history_2010/nav/{code}.parquet';rec=dict(code=code,nav_file=navpath.exists(),conflicting_dates=0);audit.append(rec)
  if not navpath.exists():continue
  cols=['ts_code','nav_date','ann_date','unit_nav','adj_nav'];n=pd.read_parquet(navpath).reindex(columns=cols);extra=tails[tails.ts_code.eq(code)].reindex(columns=cols).copy()
  for frame in [n,extra]:
   for col in ['unit_nav','adj_nav']:frame[col]=pd.to_numeric(frame[col],errors='coerce').astype(float)
  if len(extra):n=pd.concat([n,extra],ignore_index=True)
  n['date']=pd.to_datetime(n.nav_date,errors='coerce');n['ann']=pd.to_datetime(n.ann_date,errors='coerce');n=n[n.date.notna()&n.ann.ge(n.date)&n.unit_nav.gt(0)&n.adj_nav.gt(0)]
  n=n[n.ann.eq(n.groupby('date').ann.transform('min'))];conf=n.groupby('date')[['unit_nav','adj_nav']].nunique().max(axis=1).gt(1);bad=conf[conf].index;rec['conflicting_dates']=len(bad);n=n[~n.date.isin(bad)].drop_duplicates('date').set_index('date').reindex(cal)
  arrays[code]=dict(c=np.log(a.adj_close.where(a.adj_close.gt(0))).to_numpy(),o=np.log((a.open*a.adj_factor).where(a.open.gt(0)&a.adj_factor.gt(0))).to_numpy(),nav=np.log(n.adj_nav.astype(float).where(n.adj_nav.astype(float).gt(0))).to_numpy(),unit=(n.adj_nav.astype(float)/n.unit_nav.astype(float)).to_numpy(),factor=a.adj_factor.to_numpy(),amount=a.amount.to_numpy(),ann=n.ann.to_numpy())
 rows=[]
 for r in e.itertuples():
  if r.codeA not in arrays or r.codeB not in arrays:continue
  a=arrays[r.codeA];b=arrays[r.codeB];i=cal.get_loc(r.signal);direction=-np.sign(r.z)
  for h in [5,20]:
   if i+h>=len(cal) or not np.isfinite(getattr(r,f'nextopen_relative_{h}')):continue
   j=i+h
   if not np.isfinite([a['nav'][i],a['nav'][j],b['nav'][i],b['nav'][j]]).all():continue
   asset=direction*((a['nav'][j]-a['nav'][i])-(b['nav'][j]-b['nav'][i]));basis=direction*((a['c'][j]-a['nav'][j]-b['c'][j]+b['nav'][j])-(a['c'][i]-a['nav'][i]-b['c'][i]+b['nav'][i]));gap=direction*((a['o'][i+1]-a['c'][i])-(b['o'][i+1]-b['c'][i]));actual=getattr(r,f'nextopen_relative_{h}')
   error=asset+basis-gap-actual;assert abs(error)<1e-9
   stable=True
   for values in [a,b]:
    af=values['factor'][i:j+1];unit=values['unit'][i:j+1]
    stable=stable and np.isfinite(af).all() and np.isfinite(unit).all() and np.ptp(af)<1e-8 and unit.max()/unit.min()-1<=1e-4
   quoted=all(v['amount'][k]>0 for v in [a,b] for k in [i+1,j])
   rows.append(dict(signal=r.signal,key=r.key,codeA=r.codeA,codeB=r.codeB,horizon=h,z=r.z,actual=actual,paper=getattr(r,f'signalclose_relative_{h}'),asset=asset,basis=basis,entry_gap=gap,identity_error=error,unit_stable=bool(stable),endpoints_traded=bool(quoted),high_liquidity_pair=r.high_liquidity_pair,signal_NAV_announced_before_signal=bool(pd.Timestamp(a['ann'][i])<r.signal and pd.Timestamp(b['ann'][i])<r.signal)))
 d=pd.DataFrame(rows);d.to_parquet(OUT/'decomposition.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'NAV_coverage.csv',index=False);summary=[];dates=[]
 for h in [5,20]:
  a=d[d.horizon.eq(h)&d.z.abs().ge(2)]
  subsets=[('NAV_matched',a),('unit_stable',a[a.unit_stable]),('unit_stable_quoted',a[a.unit_stable&a.endpoints_traded]),('liquid_half',a[a.unit_stable&a.endpoints_traded&a.high_liquidity_pair]),('liquid_half_2020plus',a[a.unit_stable&a.endpoints_traded&a.high_liquidity_pair&a.signal.ge('2020-01-01')])]
  for scope,g in subsets:
   if g.empty:continue
   cols=['actual','paper','asset','basis','entry_gap'];z=g.groupby(['signal','key'])[cols].mean().groupby('signal').mean().reset_index();lo,hi=block_interval(z,'actual');summary.append(dict(scope=scope,horizon=h,dates=len(z),events=len(g),ETF=len(set(g.codeA)|set(g.codeB)),indexes=g.key.nunique(),actual_bps=z.actual.mean()*10000,low_bps=lo*10000,high_bps=hi*10000,paper_bps=z.paper.mean()*10000,asset_bps=z.asset.mean()*10000,basis_bps=z.basis.mean()*10000,entry_gap_bps=z.entry_gap.mean()*10000));z['scope']=scope;z['horizon']=h;dates.append(z)
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False);dd=pd.concat(dates,ignore_index=True);dd.to_csv(OUT/'date_decomposition.csv',index=False);dd.assign(year=dd.signal.dt.year).groupby(['scope','horizon','year']).agg(dates=('signal','size'),actual=('actual','mean'),asset=('asset','mean'),basis=('basis','mean'),entry_gap=('entry_gap','mean')).to_csv(OUT/'yearly.csv')
 # Single extreme case kept, not discarded from master data.
 d[d.signal.eq('2024-09-27')&(d.codeA.eq('159603.SZ')|d.codeB.eq('159603.SZ'))].to_csv(OUT/'20240927_case.csv',index=False)
 cov=dict(source_pair_events=len(e),source_ETF=len(set(e.codeA)|set(e.codeB)),NAV_ETF=len(arrays),matched_events=len(d),matched_ETF=len(set(d.codeA)|set(d.codeB)),matched_indexes=d.key.nunique(),matched_dates=d.signal.nunique(),max_identity_error=float(d.identity_error.abs().max()),signal_NAV_already_public_fraction=d.signal_NAV_announced_before_signal.mean(),quote_cutoff='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# ETF相对回摆的净值与成交时点核验','',
 '## 保持信号不变','',
 '完整沿用前轮所有同指数名称组配对、252日价差Z和方向，不以净值或未来收益重选。这里同日净值只作事后分解，不能作为当日收盘已知信号；历史基金NAV最早记录公告日选择，冲突日期排除、不前填、不用价格代替。旧版本/公告具体时刻仍未认证。','',
 '## 恒等式','',
 'c=log复权价格，n=log复权NAV，b=c-n，两个基金相减记ΔAB，信号t、下一开盘o、退出T，方向D=-sign(Z)。下一开盘相对收益=D[ΔAB n(T)-ΔAB n(t)]+D[ΔAB b(T)-ΔAB b(t)]-D[ΔAB o(t+1)-ΔAB c(t)]，即NAV相对变化+价格/NAV基差变化-入场前相对跳空。该式逐事件校验，代数恒等不保证经济归因/净值时点真实性。','',
 '## 同池分解','',s.to_markdown(index=False),'',
 'bp=对数相对收益×10000，不是现金账户收益。各层单独同池分解：unit_stable要求信号到退出每一天价格复权因子不变、adjNAV/unitNAV比变化不超过1e-4且完整；quoted要求实际入/退出日两产品成交额均正；liquid_half要求两者信号前流动性均不低于同指数当期中位数。无未来成交信息作信号；报价/单位稳定筛选是事后质量敏感性，不是前瞻可用规则。','',
 '每指数先平均配对，再每信号日期等票。两层样本不同，不能把不同层的收益差直接解释为剥离某风险后的因果比例。半年块2000次区间，四周重叠和重复探索未校正。','',
 '## 覆盖与边界','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '前轮全部1282产品背景、806ETF同指数配对，本轮逐个查NAV，缺失明确排除，非只挑少数成功例子。指数名称代理、历史跟踪指数变化、分红/份额换算、退市资料和报价质量仍待更细核验。现有日线没有盘口可成交价或融券可得性；真实涨跌停与集合竞价未模拟。','',
 '无联网下载，本地资料足以完成该核验；最新仍冻结11月13日成熟标签，不称样本外。不改变现货账户/实盘规则/看板，无正式资金账本或净账户指标与四档现金回测。','',
 '[逐年分解](yearly.csv) · [NAV覆盖](NAV_coverage.csv) · [极端事件](20240927_case.csv) · [全部分解](decomposition.parquet)']
 (OUT/'ETF价差回摆的净值与时点核验.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 s=pd.read_csv(OUT/'summary.csv');z=s[s.scope.eq('liquid_half')].set_index('horizon').reindex([5,20]);x=np.arange(2)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
 ax.bar(x-.24,z.asset_bps,.16,label='净值相对变化');ax.bar(x-.08,z.basis_bps,.16,label='价格/NAV基差变化');ax.bar(x+.08,-z.entry_gap_bps,.16,label='入场前跳空的抵消');ax.bar(x+.24,z.actual_bps,.16,label='下一开盘后标签合计');ax.axhline(0,color='gray',lw=.7);ax.set_xticks(x,['5交易日','20交易日']);ax.set_ylabel('有向对数相对收益（bp），非净账户收益');ax.set_title('单位口径稳定且同指数内较高流动性样本｜事后分解，非可用NAV信号');ax.legend(fontsize=8);fig.savefig(OUT/'decomposition.png',dpi=160);plt.close(fig)
 p=OUT/'ETF价差回摆的净值与时点核验.md';text=p.read_text(encoding='utf-8');findings='''## 本轮结论

所有806只原配对ETF均查到NAV；端点匹配799只/171指数名称组、155个复核日期，最大分解恒等误差约1e-15。同日NAV只用于事后分解，没有用其重选信号；没有记录能证明信号日NAV在该日前已公布，同日具体公告时刻仍未知。

|Z|≥2、单位稳定且指数内较高流动性配对：5日价格/NAV基差回摆约+28.4bp，NAV相对收益约-1.9bp，入场前相对跳空抵消14.6bp，下一开盘后合计约+11.9bp，区间[-0.8,+23.7]。20日合计仅+1.3bp，区间跨零。同一较高流动性池2020后5日为+13.9bp、区间[+4.5,+24.7]；旧历史和多次尝试未校正，不能以一行区间升级策略。

结论更接近价格相对资产净值的暂时偏离修复，而不是基金资产本身获得额外收益。但期内单位稳定与正成交额是事后质量筛选，不是可前瞻交易规则；收盘/开盘报价、未知盘口和融券可得性使相对标签仍非可兑现利润。下一步优先用当时已公告的净值重构可观察相对偏离，而非把同日事后净值拿来下单。

![来源分解](decomposition.png)

'''
 if '## 本轮结论' not in text:text=text.replace('## 保持信号不变',findings+'## 保持信号不变',1)
 p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
