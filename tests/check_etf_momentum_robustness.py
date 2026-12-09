"""Leave-one-ETF-out, same-month sensitivity. Not a new holdout."""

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
from research_etf_momentum import ROOT,OUT,RULES
from research_context import hac


def main():
    panel=pd.read_parquet(OUT/'feature_panel.parquet')
    years=(panel.exit.max()-panel.entry.min()).days/365.25
    records=[];monthly=[]
    for excluded in sorted(panel.etf.unique()):
        returns=[]
        for entry,g0 in panel.groupby('entry'):
            g=g0[~g0.etf.eq(excluded)].set_index('etf').sort_index().copy()
            assert len(g)>=5
            rank=g[['vol20','momentum60','momentum120']].rank(pct=True)
            g['momentum_blend']=(rank.momentum60+rank.momentum120)/2
            g['lowvol_momentum']=((1-rank.vol20)+g.momentum_blend)/2
            for name in RULES:
                selected=g if name=='equal_all' else g.sort_values(name,ascending=False,kind='stable').iloc[:5]
                ret=(1+selected.forward_return.mean())*.9995**2-1
                returns.append([entry,name,ret]);monthly.append([excluded,entry,name,ret])
        wide=pd.DataFrame(returns,columns=['entry','strategy','return']).pivot(index='entry',columns='strategy',values='return')
        for name in RULES:
            diff=wide[name]-wide.low_vol
            records.append([excluded,name,len(wide),(1+wide[name]).prod()**(1/years)-1,diff.mean(),hac(diff,lag=3)])
    a=pd.DataFrame(records,columns=['excluded_etf','strategy','months','cagr','mean_monthly_active_vs_lowvol','hac_t'])
    a.to_csv(OUT/'leave_one_out_summary.csv',index=False)
    pd.DataFrame(monthly,columns=['excluded_etf','entry','strategy','return']).to_csv(OUT/'leave_one_out_monthly.csv',index=False)
    print(a.groupby('strategy').agg(min_active=('mean_monthly_active_vs_lowvol','min'),max_active=('mean_monthly_active_vs_lowvol','max'),positive_cases=('mean_monthly_active_vs_lowvol',lambda v:int(v.gt(1e-12).sum()))).to_string())
    plot()


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    d=pd.read_parquet(OUT/'daily_ledger.parquet');d=d[d.oneway_bps.eq(5)]
    s=pd.read_csv(OUT/'summary.csv');s=s[s.oneway_bps.eq(5)].set_index('strategy')
    labels={'equal_all':'全部等权','low_vol':'低波动','momentum60':'60日动量','momentum120':'120日动量',
            'momentum_blend':'60/120日动量合成','trend_quality':'趋势质量','lowvol_momentum':'低波动＋动量'}
    fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.5,1]})
    for name in ['equal_all','low_vol','momentum120','trend_quality','lowvol_momentum']:
        g=d[d.strategy.eq(name)];axes[0].plot(g.date,g.wealth,label=labels[name],lw=1.2)
    axes[0].set_title('完整月度持有的净值');axes[0].set_ylabel('净值');axes[0].legend(fontsize=8)
    names=list(labels);values=s.loc[names,'cagr'].to_numpy()*100
    axes[1].barh([labels[n] for n in names][::-1],values[::-1],color=['#397ca8' if n=='low_vol' else '#899ca8' for n in names][::-1])
    axes[1].axvline(0,color='grey',lw=.7);axes[1].set_xlabel('按日历年计算的年化收益（%）');axes[1].set_title('新规则尚未超过低波动基准')
    for ax in axes:ax.grid(alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('月抛ETF：中期动量与趋势质量｜单边5基点费用',fontsize=12)
    fig.text(.025,.015,'固定13只行业/主题ETF；2020年1月至2026年10月初，81个完整持有月。已查看历史、有限现存产品池，非独立验证。',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(OUT/'momentum_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
