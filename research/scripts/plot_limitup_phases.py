"""Show all prespecified heat-stage comparisons, including uncertain outcomes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_limitup_phases_results'

def main():
    s=pd.read_csv(OUT/'summary.csv');s=s[s.target.eq('peer_next5')&s.benchmark.eq('other_sectors')&s.min_sectors.eq(2)]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    labels={'new_heat':'新进入热组','expanding':'已有热度继续扩散','fading':'已有热度开始回落'};colors=['#c76737','#3e729c','#499077']
    for i,(phase,label) in enumerate(labels.items()):
        q=s[s.scope.eq('all')&s.phase.eq(phase)].set_index('window').reindex([3,5,10]);x=np.arange(3)+(i-1)*.15
        axes[0].vlines(x,q.ci_low*100,q.ci_high*100,color=colors[i]);axes[0].plot(x,q.spread*100,'o',label=label,color=colors[i])
        q=s[s.window.eq(5)&s.phase.eq(phase)&s.scope.str.fullmatch(r'\d{4}')].sort_values('scope');x=np.arange(len(q))+(i-1)*.15
        axes[1].vlines(x,q.ci_low*100,q.ci_high*100,color=colors[i]);axes[1].plot(x,q.spread*100,'o',color=colors[i])
    axes[0].set_xticks(np.arange(3),['此前3日','此前5日（主检验）','此前10日']);axes[0].legend();axes[0].set_title('是否依赖参照窗口？')
    axes[1].set_xticks(np.arange(len(q)),q.scope);axes[1].set_title('主窗口逐年：能否重复？')
    for ax in axes:ax.axhline(0,color='grey',linewidth=.8);ax.set_ylabel('阶段组减同日其他行业／百分点')
    fig.suptitle('热度阶段与未涨停同业后续五日｜2022—2026，近似10%组\n线段为95%分块区间；每组有效日期不同，不代表可交易净收益')
    fig.savefig(OUT/'heat_phase_validation.png',dpi=150);plt.close(fig)
    print(OUT/'heat_phase_validation.png')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
