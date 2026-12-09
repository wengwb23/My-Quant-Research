"""Render price-contribution diagnostics; no strategy equity curve implied."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/research_limitup_leaders_results'

def main():
    s=pd.read_csv(OUT/'summary.csv');plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,3,figsize=(16,5.6),layout='constrained')
    specs=[(['hot_leader_next5','hot_peer_next5','hot_leader_minus_peer'],['涨停股','未涨停同业','两者之差'],'热行业：次日开盘后五日'),
           (['hot_minus_cold_all_next5','hot_minus_cold_leader_contribution','hot_minus_cold_peer_contribution'],['合并篮子','涨停股贡献','同业贡献'],'热行业减冷行业：固定等权贡献')]
    for ax,(keys,labels,title) in zip(axes,specs):
        q=s[s.scope.eq('all')].set_index('test').reindex(keys);x=np.arange(len(q))
        ax.vlines(x,q.ci_low*100,q.ci_high*100,color='#425e82');ax.plot(x,q['mean']*100,'o',color='#c25f33');ax.set_xticks(x,labels);ax.axhline(0,color='grey',linewidth=.8);ax.set_title(title);ax.set_ylabel('价格变化或贡献／百分点')
    ax=axes[2]
    for key,label,shift,color in [('hot_broad_minus_narrow_peer_next5','仅热行业',-.08,'#c25f33'),('all_sectors_broad_minus_narrow_peer_next5','所有行业',.08,'#425e82')]:
        q=s[s.scope.str.fullmatch(r'\d{4}')&s.test.eq(key)].sort_values('scope');x=np.arange(len(q))+shift
        ax.vlines(x,q.ci_low*100,q.ci_high*100,color=color,alpha=.8);ax.plot(x,q['mean']*100,'o',label=label,color=color)
    ax.set_xticks(np.arange(len(q)),q.scope);ax.axhline(0,color='grey',linewidth=.8);ax.legend();ax.set_title('当天上涨参与面高减低：同业后续五日');ax.set_ylabel('价格差／百分点')
    fig.suptitle('涨停聚集后的收益来自哪里？｜2022—2026，10%限幅组，固定名单\n线段为95%分块区间；历史价格诊断，不是可成交净收益')
    fig.savefig(OUT/'leaders_and_participation.png',dpi=150);plt.close(fig)
    t=pd.read_csv(OUT/'leader_timing_summary.csv');fig,axes=plt.subplots(1,2,figsize=(12.5,5.4),layout='constrained')
    q=t[t.scope.eq('all_years')&t.kind.eq('all')].set_index('metric').reindex(['gap','intraday','open5','full5']);x=np.arange(len(q))
    axes[0].vlines(x,q.ci_low*100,q.ci_high*100,color='#425e82');axes[0].plot(x,q['mean']*100,'o',color='#c25f33');axes[0].set_xticks(x,['次日高开','次日日内','开盘后五日','昨收基准五日']);axes[0].set_title('同一批涨停股，不同观察起点')
    kinds=['seasoned','first_seasoned','continued_seasoned']
    for metric,label,offset,color in [('gap','次日高开',-.07,'#c25f33'),('open5','开盘后五日',.07,'#425e82')]:
        q=t[t.scope.eq('all_years')&t.metric.eq(metric)].set_index('kind').reindex(kinds);x=np.arange(len(q))+offset
        axes[1].vlines(x,q.ci_low*100,q.ci_high*100,color=color);axes[1].plot(x,q['mean']*100,'o',color=color,label=label)
    axes[1].set_xticks(np.arange(3),['历史充足：全部','其中：首次涨停','其中：连续涨停']);axes[1].legend();axes[1].set_title('排除历史不足股票后，时序特征仍存在')
    for ax in axes:ax.axhline(0,color='grey',linewidth=.8);ax.set_ylabel('价格变化／%')
    fig.suptitle('上涨发生在什么时候？｜2022—2026，涨停密集行业，10%组\n95%分块区间；跨股票均值不可直接相加，昨收基准不代表可按收盘买入')
    fig.savefig(OUT/'leader_entry_timing.png',dpi=150);plt.close(fig)
    print(OUT/'leaders_and_participation.png')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
