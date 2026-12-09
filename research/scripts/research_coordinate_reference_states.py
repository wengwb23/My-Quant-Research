"""Fixed-zero market-state diagnostics; no threshold search or trading changes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_coordinate_market_reference_results'

def main():
    i=pd.read_csv(OUT/'rank_invariance.csv',parse_dates=['signal'])
    market=pd.read_csv(OUT/'market_coordinates.csv',parse_dates=['signal'])
    i=i.merge(market,on='signal',validate='many_to_one')
    cal=pd.period_range(i.signal.min(),i.signal.max(),freq='M').astype(str)
    rng=np.random.default_rng(2026111903); n=len(cal)
    ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def boot(g):
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month').raw_IC.agg(['sum','count']).reindex(cal,fill_value=0)
        den=t['count'].to_numpy()[ids].sum(1)
        return np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0)
    rows=[]; contrasts=[]; yearly=[]
    for (scope,axis),g in i.groupby(['scope','axis']):
        ref={'P':'P_market300','D':'D_market','H':'H_market'}[axis]
        boots={}
        for state,mask in [('positive',g[ref]>0),('nonpositive',g[ref]<=0)]:
            z=g[mask]; b=boot(z); boots[state]=b
            lo,hi=np.nanquantile(b,[.025,.975])
            rows.append(dict(scope=scope,axis=axis,market_state=state,weeks=len(z),mean_IC=z.raw_IC.mean(),ci_low=lo,ci_high=hi))
            for year,v in z.groupby(z.signal.dt.year):yearly.append(dict(scope=scope,axis=axis,market_state=state,year=year,weeks=len(v),mean_IC=v.raw_IC.mean()))
        delta=boots['positive']-boots['nonpositive'];lo,hi=np.nanquantile(delta,[.025,.975])
        contrasts.append(dict(scope=scope,axis=axis,positive_minus_nonpositive=next(r['mean_IC'] for r in rows if r['scope']==scope and r['axis']==axis and r['market_state']=='positive')-next(r['mean_IC'] for r in rows if r['scope']==scope and r['axis']==axis and r['market_state']=='nonpositive'),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(rows); d=pd.DataFrame(contrasts)
    s.to_csv(OUT/'conditional_information.csv',index=False); d.to_csv(OUT/'state_information_contrasts.csv',index=False);pd.DataFrame(yearly).to_csv(OUT/'conditional_yearly.csv',index=False)
    labels=pd.read_csv(OUT/'label_summary.csv'); labels=labels[labels.scope.eq('sector_equal')].set_index('axis').loc[['P','D','H']]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    axs[0].bar(['P 价格','D 扩散','H 热度'],labels.label_changed*100,color=['#397bb5','#32a087','#d9993e']);axs[0].set_ylabel('行业状态正负标签变化比例（%）');axs[0].set_title('减去市场参照：含义改变，排名不变')
    for j,val in enumerate(labels.label_changed):axs[0].text(j,val*100+0.5,f'{val:.1%}',ha='center')
    colors={'positive':'#c45a4e','nonpositive':'#397bb5'}
    for state,offset,label in [('positive',-.09,'市场对应坐标 > 0'),('nonpositive',.09,'市场对应坐标 ≤ 0')]:
        v=s[(s.scope=='sector_equal')&(s.market_state==state)].set_index('axis').loc[['P','D','H']];x=np.arange(3)+offset
        axs[1].errorbar(x,v.mean_IC,yerr=[v.mean_IC-v.ci_low,v.ci_high-v.mean_IC],fmt='o',capsize=4,color=colors[state],label=label)
    axs[1].axhline(0,color='gray',lw=1);axs[1].set_xticks(range(3),['P 价格','D 扩散','H 热度']);axs[1].set_ylabel('与下一周收益的平均排名相关');axs[1].set_title('行业等权：分市场状态后的预测检验');axs[1].legend(fontsize=9)
    fig.suptitle('354只ETF · 20行业 · 193周（2022—2026）\n区间为6日历月区块重采样95%区间；探索性诊断，未作多重校正',fontsize=11)
    fig.savefig(OUT/'market_reference_validity.png',dpi=170);plt.close(fig)
    report=OUT/'三坐标的绝对与相对有效性.md'
    text=report.read_text(encoding='utf-8'); marker='\n## 按市场状态检验后续信息'
    text=text.split(marker)[0]+marker+'\n\n用各坐标对应市场参照的自然零点分组：P市场涨/不涨、D市场扩散增加/不增加、H交易相对历史升温/不升温。分别检验该坐标的下周收益排名相关，不优化阈值。行业等权为主、文本组为辅助。5000次6日历月循环区块重采样，共享重采样日期估计两状态差；没有多重检验校正，不能按显著结果反向挑规则。\n\n'+s.to_string(index=False)+'\n\n### 两状态差的直接检验\n\n'+d.to_string(index=False)+'\n\n一组显著、另一组不显著不等于两组显著不同，应以差值区间判断。分组仍使用旧历史，不能作为新样本外；行业均值与市场参照的高时间相关也不代表每个行业的大部分波动已被解释。\n\n![绝对与相对、状态条件下的信息](market_reference_validity.png)\n\n[分状态信息](conditional_information.csv) · [状态差值](state_information_contrasts.csv) · [逐年](conditional_yearly.csv)\n'
    report.write_text(text,encoding='utf-8')
    print(s.to_string(index=False));print(d.to_string(index=False))

if __name__=='__main__':main()
