"""Summarize diagnostic effect sizes, without presenting a funded neutral strategy."""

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

import numpy as np
import pandas as pd
from research_etf_residual import OUT
from research_context import hac


def main():
    simple=pd.read_csv(OUT/'simple_diagnostics_monthly.csv',parse_dates=['signal'])
    predicted=pd.read_csv(OUT/'model_monthly.csv',parse_dates=['signal'])
    pool=predicted[predicted.kind.eq('return')&predicted.model.eq('base')].set_index('signal').observed_pool_residual
    rows=[]
    for rule,g in simple.groupby('rule'):
        delta=g.set_index('signal').top_residual-pool
        v=delta.dropna().to_numpy();rng=np.random.default_rng(42);boot=[]
        for _ in range(2000):
            starts=rng.integers(0,len(v),int(np.ceil(len(v)/6)))
            idx=((starts[:,None]+np.arange(6))%len(v)).ravel()[:len(v)];boot.append(v[idx].mean())
        lo,hi=np.quantile(boot,[.025,.975])
        rows.append([rule,len(v),delta.mean(),hac(delta,lag=3),lo,hi,int(g.top_missing.sum())])
    s=pd.DataFrame(rows,columns=['rule','valid_months','mean_top_residual_minus_observed_pool','hac_t','ci_low','ci_high','missing_selected_positions'])
    s.to_csv(OUT/'simple_incremental_comparisons.csv',index=False);print(s.to_string(index=False))
    plot()


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    model=pd.read_csv(OUT/'model_summary.csv').set_index(['kind','model'])
    simple=pd.read_csv(OUT/'simple_diagnostics_summary.csv').set_index('rule')
    simple_periods=pd.read_csv(OUT/'simple_diagnostics_monthly.csv')
    model_periods=pd.read_csv(OUT/'model_monthly.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    risk=[simple.loc['low_vol','risk_ic'],model.loc[('risk','base'),'mean_rank_ic'],model.loc[('risk','activity'),'mean_rank_ic'],model.loc[('risk','vov'),'mean_rank_ic'],simple.loc['low_vov','risk_ic']]
    ret=[simple.loc['low_vol','return_ic'],model.loc[('return','base'),'mean_rank_ic'],model.loc[('return','activity'),'mean_rank_ic'],model.loc[('return','vov'),'mean_rank_ic'],simple.loc['low_vov','return_ic']]
    for ax,labels,values,title in [(axes[0],['普通波动率','基础风险模型','加入量价交互','再加入vov','单看vov'],risk,'预测下月市场调整后风险'),
                                  (axes[1],['低波动排序','基础收益模型','加入量价交互','再加入vov','低vov排序'],ret,'预测下月市场调整后收益')]:
        ax.barh(labels[::-1],values[::-1],color=['#3d7fa3' if v>=0 else '#ad6c67' for v in values[::-1]])
        kind='risk' if ax is axes[0] else 'return'
        column='risk_rank_ic' if kind=='risk' else 'return_rank_ic'
        sequences=[simple_periods[simple_periods.rule.eq('low_vol')][column]]
        sequences += [model_periods[model_periods.kind.eq(kind)&model_periods.model.eq(name)].rank_ic for name in ['base','activity','vov']]
        sequences += [simple_periods[simple_periods.rule.eq('low_vov')][column]]
        errors=[]
        for seq in sequences:
            statistic=hac(seq,lag=3)
            errors.append(1.96*abs(seq.mean()/statistic) if abs(statistic)>1e-12 else np.nan)
        ax.errorbar(values[::-1],np.arange(len(values)),xerr=errors[::-1],fmt='none',ecolor='#444444',capsize=3,lw=1)
        ax.axvline(0,color='grey',lw=.8);ax.set_title(title);ax.set_xlabel('平均每月排名相关');ax.grid(axis='x',alpha=.2)
    fig.text(.025,.015,'82个完整持有月；横线为HAC近似95%区间，未校正多重检验。研究用残差统计，未扣费用，不是现货账户或可交易中性收益。',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(OUT/'residual_prediction.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
