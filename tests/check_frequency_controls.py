"""Selected-sector factor diagnostics and a fixed alternative tie-breaking check."""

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
from threadpoolctl import threadpool_limits
from research_monthly_frequency import ROOT,OUT
from research_weekly_stocks import load,simulate,metrics
from research_context import hac


def main():
    z=pd.read_parquet(OUT/'scored_panel.parquet')
    h=pd.read_parquet(OUT/'planned_holdings.parquet')
    chosen=h[h.strategy.eq('selected_industry_all')][['signal','industry']].drop_duplicates()
    sample=z.merge(chosen,on=['signal','industry'],how='inner',validate='many_to_one')
    rows=[]
    for signal,g in sample.groupby('signal'):
        for factor in ['freq_total','freq_up','freq_down','freq_balance']:
            b=g.dropna(subset=[factor,'forward_month','vol20','turn20','ret20','anomaly1','range_relative'])
            rank=b.groupby('industry')[[factor,'forward_month','vol20','turn20','ret20','anomaly1','range_relative']].rank(pct=True)
            rank-=rank.groupby(b.industry).transform('mean')
            control=rank[['vol20','turn20','ret20','anomaly1','range_relative']].to_numpy()
            x=rank[factor].to_numpy();y=rank.forward_month.to_numpy()
            xr=x-control@np.linalg.lstsq(control,x,rcond=None)[0]
            yr=y-control@np.linalg.lstsq(control,y,rcond=None)[0]
            rows.append([signal,factor,len(b),np.corrcoef(x,y)[0,1],np.corrcoef(xr,yr)[0,1]])
    a=pd.DataFrame(rows,columns=['signal','factor','n','ic','partial_ic']);a.to_csv(OUT/'selected_sector_ic_periods.csv',index=False)
    a.groupby('factor').agg(mean_ic=('ic','mean'),ic_hac_t=('ic',lambda x:hac(x,lag=3)),partial_ic=('partial_ic','mean'),partial_hac_t=('partial_ic',lambda x:hac(x,lag=3))).to_csv(OUT/'selected_sector_ic_summary.csv')
    # Keep a single fixed random priority per code; change ONLY how equal frequency scores resolve.
    codes=sorted(z.code.unique());rng=np.random.default_rng(42);priority=dict(zip(codes,rng.random(len(codes))))
    plans=[]
    for (signal,industry),g in sample.groupby(['signal','industry']):
        g=g.assign(tie_priority=g.code.map(priority))
        for name,ascending in [('frequency_high',False),('frequency_low',True)]:
            b=g.sort_values(['freq_total','tie_priority'],ascending=[ascending,True]).iloc[:4]
            for r in b.itertuples():plans.append([name,signal,r.entry,r.exit,r.code,.05])
    plans=pd.DataFrame(plans,columns=['strategy','signal','entry','exit','code','weight'])
    d,dates,_=load();monthly=pd.read_csv(OUT/'monthly_returns.csv',parse_dates=['entry'])
    baseline=monthly[monthly.strategy.eq('selected_industry_all')&monthly.roundtrip_bps.eq(20)].set_index('entry')['return']
    results=[]
    for name,g in plans.groupby('strategy'):
        l,_=simulate(d,dates,g,.0005,.0015);returns=[];last=1.
        for r in g[['entry','exit']].drop_duplicates().sort_values('entry').itertuples():
            nav=l.loc[l.date.eq(r.exit),'wealth'].iloc[0];returns.append([r.entry,nav/last-1]);last=nav
        v=pd.DataFrame(returns,columns=['entry','return']).set_index('entry')['return']-baseline
        results.append([name]+metrics(l)+[v.mean(),hac(v,lag=3)])
    r=pd.DataFrame(results,columns=['strategy','cagr','annual_vol','max_drawdown','wealth','mean_monthly_active','hac_t'])
    r.to_csv(OUT/'tie_priority_sensitivity.csv',index=False)
    print(r.to_string(index=False));print(pd.read_csv(OUT/'selected_sector_ic_summary.csv').to_string(index=False))
    plot(z)


def plot(z):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    count=(z.freq_total*20).round().astype(int).clip(upper=11)
    distribution=count.value_counts(normalize=True).reindex(range(12),fill_value=0)*100
    axes[0].bar(range(12),distribution,color='#427da8')
    axes[0].set_xticks(range(12),[str(i) for i in range(11)]+['11+'])
    axes[0].set_xlabel('最近20日异常换手次数');axes[0].set_ylabel('候选股票月占比（%）')
    axes[0].set_title('多数股票出现0至数次异常')
    s=pd.read_csv(OUT/'summary.csv');s=s[s.roundtrip_bps.eq(20)].set_index('strategy')
    names=['selected_base_ridge','selected_anomaly_ridge','selected_full_ridge']
    labels=['旧完整模型','增加异常频率','再区分上涨/下跌']
    values=s.loc[names,'cagr']*100
    axes[1].bar(labels,values,color=['#6c8798','#d89b53','#a66c74'])
    for i,v in enumerate(values):axes[1].text(i,v+.15,f'{v:.2f}%',ha='center',fontsize=10)
    axes[1].axhline(s.loc['selected_industry_all','cagr']*100,color='#777777',ls='--',lw=1,label='相同行业内全持有')
    axes[1].set_ylabel('年化收益（%）');axes[1].set_title('频率特征未改善当前岭回归');axes[1].legend(fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.025,.015,'历史沪深300，2020—2026年9月，81个月；每轮20基点费用情景。部分组合含无报价持仓估值；共享已查看历史，非独立验证。',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(OUT/'frequency_results.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
