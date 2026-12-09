"""Confirmation timing diagnostics and contemporaneous shrink/break frequencies."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_limitup_confirmation_results'

def main():
    s=pd.read_csv(OUT/'summary.csv');s=s[s.universe.eq('high_turn_up')&s.scope.eq('all')&s.minimum.eq(2)&s.coverage.eq('available')&s.metric.eq('next5')]
    fig,axes=plt.subplots(1,2,figsize=(13,5.6),layout='constrained');plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    # Set family before adding text; inherited tick labels are explicitly covered below.
    tests=['shrink_hold_minus_grow_hold','shrink_hold_minus_shrink_break','shrink_hold_minus_other']
    for h,color,offset in [(1,'#c66b40',-.07),(2,'#447e9c',.07)]:
        q=s[s.horizon.eq(h)].set_index('test').reindex(tests);x=np.arange(3)+offset
        axes[0].vlines(x,q.ci_low*100,q.ci_high*100,color=color);axes[0].plot(x,q.spread*100,'o',color=color,label=f'等待{h}日，再从下一开盘观察五日')
    axes[0].set_xticks(np.arange(3),['减：放量守住','减：缩量跌破','减：其他类别']);axes[0].axhline(0,color='grey',linewidth=.8);axes[0].legend(fontsize=9);axes[0].set_ylabel('缩量守住组的相对价格差／百分点');axes[0].set_title('确认之后还有额外收益吗？')
    for i,(prefix,label,color) in enumerate([('shrink','换手回落','#c66b40'),('grow','换手不回落','#447e9c')]):
        values=[]
        for h in [1,2]:
            counts=pd.read_csv(OUT/f'counts_{h}_high_turn_up.csv').set_index('category').industry_days
            values.append(counts[f'{prefix}_break']/(counts[f'{prefix}_break']+counts[f'{prefix}_hold'])*100)
        x=np.arange(2)+(i-.5)*.3;axes[1].bar(x,values,width=.28,color=color,label=label)
        for xx,value in zip(x,values):axes[1].text(xx,value+1,f'{value:.1f}%',ha='center',fontsize=10)
    axes[1].set_xticks(np.arange(2),['确认1日','确认2日']);axes[1].set_ylim(0,85);axes[1].set_ylabel('确认时平均价格跌破信号收盘的行业日占比／%');axes[1].legend();axes[1].set_title('缩量也可能与价格转弱同时出现')
    fig.suptitle('高换手上涨后的等待确认｜2022—2026，10%限幅组，原始固定同业\n左图线段为95%分块区间；右图为同时发生的描述，不是预测命中率')
    fig.savefig(OUT/'confirmation_mechanism.png',dpi=150);plt.close(fig);print(OUT/'confirmation_mechanism.png')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
