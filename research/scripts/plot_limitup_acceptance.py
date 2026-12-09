"""Display high-turnover close-location results with uncertainty, not equity curves."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_limitup_acceptance_results'

def main():
    s=pd.read_csv(OUT/'summary.csv');s=s[s.min_sectors.eq(2)&s.coverage.eq('available')]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(13,5.6),layout='constrained')
    for i,(condition,label,color) in enumerate([('high_turn_up','高换手、当日上涨','#be683d'),('high_turn_down','高换手、当日下跌','#437899')]):
        q=s[s.scope.eq('all')&s.condition.eq(condition)].set_index('metric').reindex(['peer_gap','peer_next5','median5']);x=np.arange(3)+(i-.5)*.15
        axes[0].vlines(x,q.ci_low*100,q.ci_high*100,color=color);axes[0].plot(x,q.spread*100,'o',label=label,color=color)
        q=s[s.scope.str.fullmatch(r'\d{4}')&s.condition.eq(condition)&s.metric.eq('peer_next5')].sort_values('scope');x=np.arange(len(q))+(i-.5)*.15
        axes[1].vlines(x,q.ci_low*100,q.ci_high*100,color=color);axes[1].plot(x,q.spread*100,'o',color=color)
    axes[0].set_xticks(np.arange(3),['次日跳空','开盘后五日均值','开盘后五日中位数']);axes[0].legend();axes[0].set_title('收盘位置高组减低组：收益出现在哪里？')
    axes[1].set_xticks(np.arange(len(q)),q.scope);axes[1].set_title('五日价格关系能否逐年重复？')
    for ax in axes:ax.axhline(0,color='grey',linewidth=.8);ax.set_ylabel('行业等权价格差／百分点')
    fig.suptitle('异常换手与收盘位置｜2022—2026，10%限幅组，未涨停同业\n线段为95%分块区间；分组有效日期可能不同，属于历史价格诊断')
    fig.savefig(OUT/'turnover_close_location.png',dpi=150);plt.close(fig)
    print(OUT/'turnover_close_location.png')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
