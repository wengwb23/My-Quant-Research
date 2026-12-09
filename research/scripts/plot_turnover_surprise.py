"""Contrast predictable turnover changes with uncertain subsequent price effects."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_turnover_surprise_results'

def main():
    cal=pd.read_csv(OUT/'forecast_calibration.csv');cal=cal[cal.scope.eq('all')].set_index(['horizon','lookback'])
    simple=pd.read_csv(OUT/'v_only_benchmark.csv');simple=simple[simple.scope.eq('all')].set_index(['horizon','lookback'])
    s=pd.read_csv(OUT/'summary.csv');s=s[s.scope.eq('all')&s.signal.eq('relative_surprise')&s.minimum.eq(2)&s.metric.eq('next5')&s.coverage.eq('available')]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained');keys=[(1,252),(1,504),(2,252),(2,504)];x=np.arange(4)
    for offset,col,label,color in [(-.12,'sector_baseline_rmse','历史行业均值','#9c9c9c'),(0.,'rmse','完整模型','#c16c40'),(.12,'v_only_rmse','仅起始换手＋行业','#477c9a')]:
        vals=cal.reindex(keys)[col] if col in cal else simple.reindex(keys)[col]
        axes[0].plot(x+offset,vals,'o',label=label,color=color)
    axes[0].set_xticks(x,['1日／252日窗','1日／504日窗','2日／252日窗','2日／504日窗']);axes[0].tick_params(axis='x',labelrotation=12);axes[0].set_ylabel('换手对数变化预测RMSE（越低越好）');axes[0].set_title('预测换手：起始换手已捕捉多数能力');axes[0].legend(fontsize=9)
    q=s.set_index(['horizon','lookback']).reindex(keys)
    axes[1].vlines(x,q.ci_low*100,q.ci_high*100,color='#477c9a');axes[1].plot(x,q.spread*100,'o',color='#c16c40');axes[1].axhline(0,color='grey',linewidth=.8)
    axes[1].set_xticks(x,['1日／252日窗','1日／504日窗','2日／252日窗','2日／504日窗']);axes[1].tick_params(axis='x',labelrotation=12);axes[1].set_ylabel('较低预期外换手组减较高组／百分点');axes[1].set_title('预测收益：确认后五日尚无稳定优势')
    fig.suptitle('换手可预测，不代表价格收益可预测｜滚动预测始于2022年8月\n日期与模型严格滞后；右图为95%条件分块区间，不是可交易净收益')
    fig.savefig(OUT/'turnover_forecast_and_returns.png',dpi=150);plt.close(fig);print(OUT/'turnover_forecast_and_returns.png')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
