"""A second-term anatomy: long sensitivity, adaptation and volatility association."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_beta_structure_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(identity='For each60/252OLS with intercept: gamma=Cov(s,m)/Var(m); z=s-gamma*m after demeaning; beta_s=Cov(y,z)/Var(z); beta_m=simple_market_beta-beta_s*gamma. Average original slopes exactly reconstructed.',scores='Original market correction held fixed; secondterm variants full averagedbeta;252betaonly;0.5*(60beta-252beta)only; beta projected onto contemporaneous60day ETFvol with intercept; remainingbeta. Same monthly pools and future endpoints.',limits='Projection on vol is sample geometry, not causal risk explanation.252beta not permanent industry effect. Old75pairs, not OOS. Fixed diagnostics not live strategy.'),indent=2))
 src=ROOT/'research/results/research_etf_A_time_scales_results';p=pd.read_parquet(src/'input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();ret=px.pct_change(fill_method=None);old=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');comp=pd.read_parquet(ROOT/'research/results/research_A_adjustment_mechanism_results/score_components.parquet');meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv');rows=[];audits=[];details=[];shape=[]
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.set_index('code').sort_index();codes=g.index;t=px.index.get_loc(g.signal.iloc[0]);bb=old.loc[g.signal.iloc[0]].loc[codes];c=comp[comp.scope.eq(scope)&comp.period.eq(period)].set_index('code').loc[codes];bs=[];vol=[];fwl=[]
  for code in codes:
   estimates=[]
   for window,minrows in [(252,200),(60,50)]:
    d=pd.DataFrame({'y':ret[code],'m':ret['510300.SH'],'s':ret['510500.SH']-ret['510300.SH']}).iloc[max(0,t-window+1):t+1].dropna();assert len(d)>=minrows;center=d-d.mean();m=center.m.to_numpy();s=center.s.to_numpy();y=center.y.to_numpy();gamma=m@s/(m@m);z=s-gamma*m;betas=z@y/(z@z);simple=m@y/(m@m);betam=simple-betas*gamma;estimates.append((betas,betam));fwl.append(dict(scope=scope,period=period,code=code,window=window,gamma=gamma,beta_s=betas,beta_m=betam,simple_beta=simple,z_correlation=np.corrcoef(y,z)[0,1],y_vol=np.std(y,ddof=1),z_vol=np.std(z,ddof=1)))
   s252,s60=estimates[0][0],estimates[1][0];avg=(s252+s60)/2;assert np.isclose(avg,bb.loc[code,'beta_s']);assert np.isclose(np.mean([e[1] for e in estimates]),bb.loc[code,'beta_m']);bs.append((s252,s60,avg));vol.append(ret[code].iloc[t-59:t+1].std())
  b=pd.DataFrame(bs,index=codes,columns=['long252','short60','full']);b['adaptation']=.5*(b.short60-b.long252);x=np.column_stack([np.ones(len(codes)),vol]);b['vol_associated']=x@np.linalg.lstsq(x,b.full,rcond=None)[0];b['nonvol']=b.full-b.vol_associated;assert np.allclose(b.full,b.long252+b.adaptation);assert np.allclose(b.full,b.vol_associated+b.nonvol)
  bcenter=b.full-b.full.mean();explained=1-np.square(b.nonvol).sum()/np.square(bcenter).sum();shape.append(dict(scope=scope,period=period,vol_beta_r2=explained,long_short_rank_corr=b.long252.corr(b.short60,method='spearman')))
  base=c.raw20+c.market_correction;spread=c.spread20.iloc[0];future=g.future;pool=future.mean();breadth=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0].breadth
  def result(s):
   chosen=s.sort_values(ascending=False,kind='stable').head(5).index;return future[chosen].mean()-pool,s.corr(future,method='spearman'),','.join(chosen)
  full,full_ic,_=result(base-b.full*spread);basevalue,_,_=result(base)
  for label,sensitivity in [('no_second',b.full*0),('full',b.full),('long252',b.long252),('adaptation_only',b.adaptation),('vol_associated',b.vol_associated),('nonvol',b.nonvol)]:
   score=base-sensitivity*spread;value,ic,chosen=result(score);rows.append(dict(scope=scope,period=period,year=int(period[:4]),breadth=breadth,variant=label,excess=value,delta_vs_full=value-full,delta_vs_no_second=value-basevalue,ic=ic,selected=chosen))
  b['scope']=scope;b['period']=period;b['vol60']=vol;details.append(b.reset_index(names='code'));audits.extend(fwl)
 z=pd.DataFrame(rows);sh=pd.DataFrame(shape);z.to_csv(OUT/'paired_variants.csv',index=False);pd.concat(details).to_csv(OUT/'beta_parts.csv',index=False);pd.DataFrame(audits).to_csv(OUT/'orthogonal_market_identity.csv',index=False);sh.to_csv(OUT/'beta_structure.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611184);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.set_index('period')[col].reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);v=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(v[den>0],[.025,.975])
 summaries=[]
 for (scope,name),g in z.groupby(['scope','variant']):
  lo,hi=ci(g,'delta_vs_full');l2,h2=ci(g,'delta_vs_no_second');summaries.append(dict(scope=scope,variant=name,n=len(g),excess=g.excess.mean(),vs_full=g.delta_vs_full.mean(),ci_low=lo,ci_high=hi,vs_no_second=g.delta_vs_no_second.mean(),no_second_low=l2,no_second_high=h2,ic=g.ic.mean()))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False);z.groupby(['scope','variant','year']).agg(n=('ic','size'),ic=('ic','mean'),excess=('excess','mean'),vs_full=('delta_vs_full','mean')).to_csv(OUT/'yearly.csv');ss=sh.groupby('scope').agg(months=('period','size'),vol_beta_r2=('vol_beta_r2','mean'),long_short_rank_corr=('long_short_rank_corr','mean'));ss.to_csv(OUT/'structure_summary.csv')
 lines=['# A的β结构：长期敏感度、近期变化与波动关联','','固定原市场调整，进一步拆解第二项，75个月度配对、次月开盘至月末收盘、前五等权。未改变实盘。', '', '## 原βs数学上到底是什么','','在每个60/252日窗口，日收益均去均值，m=r300、s=r500−r300。γ=Cov(s,m)/Var(m)，z=s−γm。原联合回归βs=Cov(ri,z)/Var(z)=Corr(ri,z)σi/σz；βm=Cov(ri,m)/Var(m)−βsγ。两窗口分别成立，原策略取两组斜率均值。因此原βs衡量的是对“剔除300线性共同变化后的500−300方向”的敏感度，不是市值本身。', '', '相应地，每窗口调整项βm R300+βs S等于simple_beta×R300+βs(S−γR300)。平均两个窗口仍精确成立，但不能随意把γ平均后与平均βs相乘。区间S为累计500减累计300，不是日z复利。', '', '## 两种敏感度拆法','','时间拆分：β平均=β252+0.5(β60−β252)。后者称近期适应项，β252是过去一年敏感度，不是行业永恒属性。', '', '波动拆分：每个信号日按行业截面回归β平均=a+b×ETF过去60日日波动率，得到vol_associated与余项nonvol。二者和精确还原β，但截面拟合只是关联、不证明波动导致β；常数项对所有行业分数相同，不影响排名。', '', '| 池 | β与波动截面拟合平均R² | 长短β平均排名相关 |','|---|---:|---:|']
 for scope,q in ss.iterrows():lines.append(f'| {scope} | {q.vol_beta_r2:.1%} | {q.long_short_rank_corr:.3f} |')
 lines+=['','## 固定市场项后的候选比较','','每个候选都以原始20日涨幅减原市场项为起点，仅更换第二项βs；no_second不扣第二项，full为原A20。正交分量或β相加不意味着排序收益相加。', '', '| 池 | 第二项 | 下月相对同行 | 相对原A差 | 差值95%区间 | 相对不扣第二项差 |','|---|---|---:|---:|---|---:|']
 for q in summary.itertuples():lines.append(f'| {q.scope} | {q.variant} | {q.excess:+.2%} | {q.vs_full:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] | {q.vs_no_second:+.2%} |')
 lines+=['','所有方案事前固定、不选择最高收益。波动分量在当前截面拟合，无未来收益参与；但仍不是独立经济机制。置信区间6日历月循环块5000次，未经全研究路径多重校正；旧历史非新增样本外。没有足够证据把β换成永久行业偏好或波动代理。', '', '这是排序诊断，不是正式策略现金账户、费用、整手和倾斜配权回测，不报告账户年化/夏普/alpha/beta/回撤/换手；实盘不变。', '', '[全部统计](summary.csv) · [逐年](yearly.csv) · [β拆分](beta_parts.csv) · [精确回归恒等式](orthogonal_market_identity.csv)']
 (OUT/'A的敏感度结构.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=len(shape),FWL_identity_checks=len(audits),original_betas_reproduced=True,temporal_beta_parts_add_up=True,vol_beta_parts_add_up=True,no_live_change=True),indent=2));print(ss.to_string());print(summary.to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
