"""Explanatory checks, not a newly validated trading strategy."""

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

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monday_turnover_results'


def main():
    a=pd.read_parquet(OUT/'decomposition_panel.parquet');a=a[a.monday.dt.year.ge(2020)].copy()
    events=pd.read_csv(OUT/'event_periods.csv',parse_dates=['monday'])
    events=events[events.event.isin(['up_high','up_normal','up_low','down_high','down_normal','down_low'])]
    events.assign(year=events.monday.dt.year).groupby(['event','target','year']).agg(weeks=('excess','size'),mean_excess=('excess','mean'),industry_demeaned=('industry_demeaned','mean')).to_csv(OUT/'event_yearly.csv')
    rows=[]
    controls=['mon_return','vol20','turn20','weekend_gap','fri_anomaly1']
    for monday,g in a.groupby('monday'):
        for direction,mask in [('up',g.mon_return.gt(0)),('down',g.mon_return.lt(0))]:
            base=g[mask].dropna(subset=controls+['mon_anomaly','industry'])
            for target in ['mon_tue_gap','tue_fri_return']:
                z=base.dropna(subset=[target]).copy()
                indicator=z.mon_anomaly.ge(1.5).astype(float)
                if len(z)<60 or indicator.sum()<10 or (1-indicator).sum()<10:continue
                x=z[controls].rank(pct=True)-.5;x['high_anomaly']=indicator
                # Frisch-Waugh-Lovell removal of contemporaneous industry fixed effects.
                x=x-x.groupby(z.industry).transform('mean')
                y=z[target]-z.groupby('industry')[target].transform('mean')
                if x.high_anomaly.std()<1e-8:continue
                beta=np.linalg.lstsq(x.to_numpy(),y.to_numpy(),rcond=None)[0][-1]
                rows.append([monday,direction,target,len(z),indicator.sum(),beta])
    b=pd.DataFrame(rows,columns=['monday','direction','target','n','high_count','coefficient'])
    b.to_csv(OUT/'conditional_regressions.csv',index=False)
    summary=b.groupby(['direction','target']).agg(weeks=('coefficient','size'),mean_high_anomaly_coefficient=('coefficient','mean'),hac_t=('coefficient',lambda v:hac(v,lag=4)))
    summary.to_csv(OUT/'conditional_summary.csv')
    b.assign(year=b.monday.dt.year).groupby(['direction','target','year']).agg(weeks=('coefficient','size'),mean_coefficient=('coefficient','mean')).to_csv(OUT/'conditional_yearly.csv')
    print(summary.to_string(),flush=True)
    plot(events)


def plot(events):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available={f.name for f in font_manager.fontManager.ttflist}
    if 'Microsoft YaHei' in available:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    labels=['up_high','up_normal','up_low','down_high','down_normal','down_low']
    friendly=['上涨 / 异常换手高','上涨 / 换手正常','上涨 / 异常换手低','下跌 / 异常换手高','下跌 / 换手正常','下跌 / 异常换手低']
    for ax,target,title in zip(axes,['mon_tue_gap','tue_fri_return'],['周一收盘 → 周二开盘','周二开盘 → 周五收盘']):
        values=[];error=[]
        for label in labels:
            z=events[(events.event==label)&(events.target==target)].industry_demeaned
            m=z.mean();t=hac(z,lag=4);se=abs(m/t) if np.isfinite(t) and abs(t)>1e-12 else np.nan
            values.append(m*1e4);error.append(se*1.96*1e4)
        ax.barh(friendly[::-1],values[::-1],color=['#3277a8' if v>=0 else '#bd5a55' for v in values[::-1]])
        ax.errorbar(values[::-1],np.arange(len(labels)),xerr=error[::-1],fmt='none',ecolor='#333333',capsize=3,lw=1)
        ax.axvline(0,color='#555555',lw=.8);ax.set_title(title);ax.set_xlabel('扣除同行业均值后的毛收益（基点）');ax.grid(axis='x',alpha=.2)
    fig.suptitle('周一涨跌方向 × 异常换手｜历史沪深300，2020—2026',fontsize=12)
    fig.text(.025,.015,'高：周一换手 / 此前20日均值 ≥ 1.5；低：≤ 0.8。横线为HAC近似95%区间。探索性事件统计，未扣费用，未校正多重检验；1基点=0.01%。',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(OUT/'monday_events.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
