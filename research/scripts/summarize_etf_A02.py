"""Report fixed A-factor contrasts, breadth diagnostics and common-reference attribution."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
import summarize_etf_A01 as shared
from research_etf_extended_history import ROOT

OUT=ROOT/'research/results/research_etf_A02_microstructure_results'
NAMES=json.loads((OUT/'strategy_names.json').read_text(encoding='utf-8'))
shared.LABELS=NAMES


def main():
 risk,nav=shared.metrics(OUT/'accounts_continuous_10000')
 annual,_=shared.metrics(OUT/'accounts_annual_10000')
 stress,_=shared.metrics(OUT/'accounts_continuous_10000_slip_15bp')
 m=pd.read_parquet(OUT/'monthly.parquet')
 h=pd.read_parquet(OUT/'holdings.parquet')
 features=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet').set_index(['entry','code'])
 raw=pd.read_parquet(ROOT/'data/etf_broad_validation/research_ready.parquet',columns=['date','ts_code','adj_close'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 m['band']=pd.cut(m.breadth,[-.001,.3,.5,.7,1.001],right=False,labels=['0–30%','30–50%','50–70%','70–100%'])
 bands=m.groupby(['band','rule'],observed=True).agg(n=('ic','size'),ic=('ic','mean'),top_bottom=('top_bottom','mean'),gross=('gross','mean'),score_corr=('score_corr','mean')).reset_index()
 bands.to_csv(OUT/'breadth_diagnostics.csv',index=False,encoding='utf-8-sig')
 pairs=[];detail=[]
 for entry,g in m.groupby('entry'):
  old=h[h.entry.eq(entry)&h.rule.eq('original')].set_index('code').weight
  base=g[g.rule.eq('original')].iloc[0]
  future=px.loc[base.exit]/px.loc[entry]-1
  for row in g[g.rule.ne('original')].itertuples():
   new=h[h.entry.eq(entry)&h.rule.eq(row.rule)].set_index('code').weight
   delta=new.subtract(old,fill_value=0)
   if base.breadth<.7:assert delta.abs().max()==0
   components=[]
   for code,dw in delta.items():
    f=features.loc[(entry,code)]
    market=dw*f.beta_market*future['510300.SH']
    size=dw*f.beta_size*(future['510500.SH']-future['510300.SH'])
    actual=dw*f.forward_return
    components.append([actual,market,size,actual-market-size])
    detail.append(dict(entry=entry,rule=row.rule,code=code,weight_old=old.get(code,0),weight_new=new.get(code,0),
                       next_return=f.forward_return,contribution=actual,market=market,spread=size,residual=actual-market-size))
   parts=np.array(components).sum(axis=0)
   assert np.isclose(parts[0],row.gross-base.gross)
   pairs.append(dict(entry=entry,rule=row.rule,breadth=base.breadth,gross_difference=parts[0],market_piece=parts[1],
                     spread_piece=parts[2],residual_piece=parts[3],weight_changed=delta.abs().sum()/2,
                     ic_difference=row.ic-base.ic))
 pairs=pd.DataFrame(pairs);detail=pd.DataFrame(detail)
 pairs.to_csv(OUT/'paired_months.csv',index=False,encoding='utf-8-sig')
 detail.to_csv(OUT/'holding_contributions.csv',index=False,encoding='utf-8-sig')
 wide=pairs[pairs.breadth.ge(.7)]
 contrast=[]
 for rule,g in wide.groupby('rule'):
  contrast.append(dict(rule=rule,n=len(g),changed=int(g.weight_changed.gt(1e-12).sum()),wins=int(g.gross_difference.gt(1e-12).sum()),
                       losses=int(g.gross_difference.lt(-1e-12).sum()),mean_gap=g.gross_difference.mean(),
                       market_piece=g.market_piece.mean(),spread_piece=g.spread_piece.mean(),residual_piece=g.residual_piece.mean(),
                       early=g[g.entry.dt.year.lt(2023)].gross_difference.mean(),late=g[g.entry.dt.year.ge(2023)].gross_difference.mean()))
 contrast=pd.DataFrame(contrast);contrast.to_csv(OUT/'wide_contrasts.csv',index=False,encoding='utf-8-sig')
 regressions=[]
 for rule,g in pairs.groupby('rule'):
  for sample,t in [('all_paired',g),('continuous',g[g.entry.ge(risk.start.min())])]:
   fit=sm.OLS(t.ic_difference,sm.add_constant(t.breadth)).fit(cov_type='HAC',cov_kwds={'maxlags':3})
   ci=fit.conf_int().loc['breadth']
   regressions.append(dict(rule=rule,sample=sample,n=len(t),slope=fit.params.breadth,t=fit.tvalues.breadth,low=ci.iloc[0],high=ci.iloc[1]))
 reg=pd.DataFrame(regressions);reg.to_csv(OUT/'continuous_breadth_interactions.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(14,4.5))
 for rule,g in nav.groupby('rule'):
  axes[0].plot(g.date,g.value/10000,label=NAMES[rule])
 axes[0].set_title('只改A：2021-09-01至2026-11-02');axes[0].set_ylabel('1万元起始累计净值');axes[0].legend(fontsize=8)
 bands.pivot(index='band',columns='rule',values='ic').rename(columns=NAMES).plot.bar(ax=axes[1],rot=0)
 axes[1].set_title('A对下一月行业收益的Rank IC');axes[1].set_xlabel('固定广度分组');axes[1].axhline(0,color='gray',linewidth=.7)
 axes[1].legend(fontsize=8)
 for ax in axes:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
 diag=bands.copy();diag.rule=diag.rule.map(NAMES)
 for col in ['gross','top_bottom']:diag[col]=diag[col].map(lambda x:f'{x:.2%}')
 for col in ['ic','score_corr']:diag[col]=diag[col].map(lambda x:f'{x:.4f}')
 diag=diag.rename(columns={'band':'广度','rule':'A版本','n':'月份数','ic':'平均Rank IC','top_bottom':'最高5减最低5','gross':'策略月均毛收益','score_corr':'与原A排名相关'})
 c=contrast.copy();c.rule=c.rule.map(NAMES)
 for col in ['mean_gap','market_piece','spread_piece','residual_piece','early','late']:c[col]=c[col].map(lambda x:f'{x:.2%}')
 c=c.rename(columns={'rule':'A版本','n':'普涨月份','changed':'改变权重月份','wins':'改善次数','losses':'变差次数','mean_gap':'月均毛收益差','market_piece':'原市场模型部分','spread_piece':'原价差模型部分','residual_piece':'其余差异','early':'2023年前','late':'2023年起'})
 report=(OUT/'实验定义.md').read_text(encoding='utf-8')
 report+='\n## 连续账户结果\n\n'+shared.display(risk)+'\n## 逐年重新投入1万元\n\n'+shared.display(annual,True)
 report+='\n## 单边15基点不利成交\n\n'+shared.display(stress)
 recovery=pd.concat([risk.assign(sample='连续'),annual.assign(sample='年度'),stress.assign(sample='连续+15bp')])[['sample','period','rule','recovery']]
 recovery.rule=recovery.rule.map(NAMES)
 report+='\n## 最大回撤修复时间（交易日）\n\n'+shared.table(recovery)
 report+='\n## 广度条件结果\n\n'+shared.table(diag)+'\n## 高广度月份候选减原A\n\n'+shared.table(c)
 report+=(OUT/'解释与限制.md').read_text(encoding='utf-8')
 (OUT/'研究说明.md').write_text(report,encoding='utf-8')
 print('CONTINUOUS\n',risk[['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown']].round(5).to_string(index=False))
 print('WIDE CONTRASTS\n',contrast.round(5).to_string(index=False))
 print('BREADTH INTERACTION\n',reg.round(4).to_string(index=False))
 print('Report:',OUT/'研究说明.md')


if __name__=='__main__':main()
