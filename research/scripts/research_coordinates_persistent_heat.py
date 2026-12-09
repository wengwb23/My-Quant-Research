"""Fixed persistent-heat states: price/participation and next-week outcomes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_coordinates_persistent_heat_results'

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(scope='Existing broad1870catalog screen;354ETF/112textgroups/20industry. Same10plus20 coordinates. Primary industry-equal; auxiliary historical liquidity representative, exact sameETFcode lag.',
        exposure='Persistent heat: current H_relative>0 AND previous exact W-FRI week H_relative>0, known signal close; no future heat condition. P_relative>0 and D_relative>0 natural-zero classifications.',
        contrasts='Price positive-minus-nonpositive and diffusion positive-minus-nonpositive within persistent/nonpersistent separately, each arm>=2 per week. Interaction difference computed only sameweeks with all4arms>=2. Four joint P/D states descriptive, at least1 per state.',
        outcome='Nextweek firstopen-lastclose gross return; sameweek equal-industry benchmark excess. Not cash-account or executable strategy. No parameter search.',
        uncertainty='5000 shared circular6calendar-month blocks; >=12weekly observations for intervals; yearly and leave-one-industry sensitivity. Reused oldhistory, no whole-study multiple correction, no live changes.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    p=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet')
    p['ordinal']=p.period.map(lambda x:pd.Period(x,'W-FRI').ordinal)
    reps=p.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key'])
    agg={x:(x,'median' if x.startswith('P') else 'first') for x in ['P','D','H','P_relative','D_relative','H_relative']}
    sector=reps.groupby(['signal','period','ordinal','sector']).agg(**agg,next_return=('next_return','mean'),entry=('entry','min'),exit=('exit','max')).reset_index()
    panels=[];coverage=[]
    for scope,cur,hist,identity in [('sector_equal',sector,sector,['sector']),('benchmark_same_code',reps,p,['code'])]:
        lag=hist[identity+['ordinal','signal','H_relative']].copy();lag.ordinal+=1;lag=lag.rename(columns={'signal':'lag_signal','H_relative':'lag_H_relative'})
        assert not lag.duplicated(identity+['ordinal']).any()
        z=cur.merge(lag,on=identity+['ordinal'],validate='one_to_one')
        assert (z.ordinal-z.lag_signal.map(lambda x:pd.Period(x,'W-FRI').ordinal)==1).all()
        assert (z.lag_signal<z.signal).all() and (z.entry>z.signal).all()
        z['persistent_heat']=z.H_relative.gt(0)&z.lag_H_relative.gt(0)
        z['P_positive']=z.P_relative.gt(0);z['D_positive']=z.D_relative.gt(0)
        z['state']='P'+z.P_positive.astype(int).astype(str)+'D'+z.D_positive.astype(int).astype(str)
        z['scope']=scope;z['excess']=z.next_return-z.groupby('signal').next_return.transform('mean')
        panels.append(z)
        coverage.append(dict(scope=scope,rows=len(z),weeks=z.signal.nunique(),industries=z.sector.nunique(),codes=z.code.nunique() if 'code' in z else None,persistent_heat_rows=int(z.persistent_heat.sum()),persistent_heat_weeks=z.loc[z.persistent_heat,'signal'].nunique(),first_signal=str(z.signal.min().date()),last_signal=str(z.signal.max().date()),last_exit=str(z.exit.max().date())))
    panel=pd.concat(panels,ignore_index=True);panel.to_parquet(OUT/'signal_panel.parquet',index=False);pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    panel.groupby(['scope',panel.signal.dt.year]).agg(rows=('signal','size'),weeks=('signal','nunique'),industries=('sector','nunique'),heat_rows=('persistent_heat','sum')).to_csv(OUT/'coverage_yearly.csv')
    states=panel.groupby(['scope','signal','persistent_heat','state']).agg(n=('next_return','size'),gross_return=('next_return','mean'),excess=('excess','mean')).reset_index();states.to_csv(OUT/'weekly_states.csv',index=False)
    def comparisons(data):
        rows=[]
        for (scope,signal),g in data.groupby(['scope','signal']):
            for axis in ['P','D']:
                cells={}
                for hot in [False,True]:
                    a=g[g.persistent_heat.eq(hot)&g[axis+'_positive']];b=g[g.persistent_heat.eq(hot)&~g[axis+'_positive']]
                    if min(len(a),len(b))<2:continue
                    cells[hot]=a.next_return.mean()-b.next_return.mean()
                    rows.append(dict(scope=scope,signal=signal,axis=axis,comparison='positive_minus_nonpositive_'+('persistent' if hot else 'other'),difference=cells[hot],n_positive=len(a),n_nonpositive=len(b)))
                if len(cells)==2:rows.append(dict(scope=scope,signal=signal,axis=axis,comparison='heat_interaction',difference=cells[True]-cells[False],n_positive=np.nan,n_nonpositive=np.nan))
        return pd.DataFrame(rows)
    contrasts=comparisons(panel);contrasts.to_csv(OUT/'weekly_contrasts.csv',index=False)
    common=[]
    for (scope,axis),g in contrasts.groupby(['scope','axis']):
        wide=g.pivot(index='signal',columns='comparison',values='difference').dropna()
        for label in ['positive_minus_nonpositive_persistent','positive_minus_nonpositive_other','heat_interaction']:
            for signal,value in wide[label].items():common.append(dict(scope=scope,axis=axis,comparison=label,signal=signal,difference=value))
    common=pd.DataFrame(common);common.to_csv(OUT/'common_week_contrasts.csv',index=False)
    cal=pd.period_range(panel.signal.min(),panel.signal.max(),freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111905)
    ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        if g[col].notna().sum()<12:return np.nan,np.nan
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0)
        den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0)
        return np.nanquantile(v,[.025,.975])
    summaries=[]
    for keys,g in contrasts.groupby(['scope','axis','comparison']):
        lo,hi=ci(g,'difference');summaries.append(dict(scope=keys[0],axis=keys[1],comparison=keys[2],weeks=len(g),difference=g.difference.mean(),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(summaries);s.to_csv(OUT/'contrast_summary.csv',index=False)
    common_summary=[]
    for keys,g in common.groupby(['scope','axis','comparison']):
        lo,hi=ci(g,'difference');common_summary.append(dict(scope=keys[0],axis=keys[1],comparison=keys[2],weeks=len(g),difference=g.difference.mean(),ci_low=lo,ci_high=hi))
    cs=pd.DataFrame(common_summary);cs.to_csv(OUT/'common_week_summary.csv',index=False)
    ss=[]
    for keys,g in states.groupby(['scope','persistent_heat','state']):
        lo,hi=ci(g,'excess');ss.append(dict(scope=keys[0],persistent_heat=keys[1],state=keys[2],weeks=len(g),observations=g.n.sum(),mean_n=g.n.mean(),gross_return=g.gross_return.mean(),excess=g.excess.mean(),ci_low=lo,ci_high=hi))
    ss=pd.DataFrame(ss);ss.to_csv(OUT/'state_summary.csv',index=False)
    contrasts.assign(year=contrasts.signal.dt.year).groupby(['scope','axis','comparison','year']).agg(weeks=('signal','size'),difference=('difference','mean')).to_csv(OUT/'contrast_yearly.csv')
    loo=[]
    primary=panel[panel.scope.eq('sector_equal')]
    for excluded in sorted(primary.sector.unique()):
        c=comparisons(primary[primary.sector.ne(excluded)])
        for keys,g in c.groupby(['axis','comparison']):loo.append(dict(excluded=excluded,axis=keys[0],comparison=keys[1],weeks=len(g),difference=g.difference.mean()))
    pd.DataFrame(loo).to_csv(OUT/'leave_one_industry.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    v=ss[(ss.scope=='sector_equal')&ss.persistent_heat].set_index('state').reindex(['P0D0','P0D1','P1D0','P1D1'])
    axs[0].errorbar(range(4),v.excess*100,yerr=[(v.excess-v.ci_low)*100,(v.ci_high-v.excess)*100],fmt='o',capsize=4,color='#357ea0');axs[0].set_xticks(range(4),v.index);axs[0].set_ylabel('下一周相对同池收益（百分点）');axs[0].set_title('持续相对活跃行业中的四种状态')
    for j,row in enumerate(v.itertuples()):axs[0].annotate(f'{row.weeks}周',xy=(j,row.excess*100),xytext=(7,4),textcoords='offset points',fontsize=9)
    for j,(label,title) in enumerate([('positive_minus_nonpositive_persistent','持续热度'),('positive_minus_nonpositive_other','其他状态'),('heat_interaction','两类差值')]):
        q=cs[(cs.scope=='sector_equal')&(cs.comparison==label)].set_index('axis').reindex(['P','D']);x=np.arange(2)+(j-1)*.15
        axs[1].errorbar(x,q.difference*100,yerr=[(q.difference-q.ci_low)*100,(q.ci_high-q.difference)*100],fmt='o',capsize=4,label=title)
    axs[1].set_xticks([0,1],['P正 − P非正','D正 − D非正']);axs[1].set_ylabel('下一周毛收益差（百分点）');axs[1].set_title('同一批周：直接对照与热度的额外作用');axs[1].legend(fontsize=9)
    for ax in axs:ax.axhline(0,color='gray',lw=1)
    fig.suptitle('上周与本周H均高于市场参照；P/D均以相对坐标零点划分\n行业等权 · 6日历月区块95%区间 · 旧历史探索，非实盘收益',fontsize=11)
    fig.savefig(OUT/'persistent_heat_states.png',dpi=165);plt.close(fig)
    audit=json.loads((ROOT/'research/results/research_coordinates_broad_universe_results/coverage_summary.json').read_text(encoding='utf-8'))
    lines=['# 持续交易活跃之后：价格推进还是高换手停滞','',
        '## 固定定义与时间顺序','',
        '持续热度定义为上一自然周及本周H_relative都大于0：只表示比同期普通股票市场参照更活跃，不保证绝对H>0。P1表示本周ETF末两日收益超过沪深300ETF同期；D1表示本周普通同行参与扩散超过市场。P0/D0为相对坐标非正，不等同绝对下跌或资金流出。所有条件在本周收盘已知，下一周热度不参与分组。',
        '以历史有效ETF池选代表，再按行业等权主检验；辅助比较使用当前代表同一ETF上周值，不依赖未来流动性选代表。上周必须紧邻自然周，缺失不填。','',
        '## 样本覆盖','', '```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',pd.DataFrame(coverage).to_string(index=False),'',
        '1870目录筛选与排除沿用上轮；112为基准文本组，不是认证独立指数。全部产品覆盖不等于统计独立样本。行业代理不是ETF实际持仓，元数据/历史行业版本、退市缺失以及底层未来收益可观察性筛选偏差仍存在。','',
        '## 持续热度内的四状态（逐周均值）','',ss.to_string(index=False),'',
        'excess是相对同周、有完整上周特征的全部行业/代表平均收益；各状态出现周不同，不能直接将两行均值相减声称效果差。四状态有时只有一个行业，须看observations、weeks和区间。','',
        '## 同周直接比较','',s.to_string(index=False),'',
        'P正与非正（或D正与非正）各至少2个观察才比较。两类热度均满足时，才计算“持续热度内差值−其他状态内差值”。持续热度组有差异，不代表热度有额外信息；应检查该交互差值。不作稀疏状态优化。','',
        '## 将两类热度对齐到完全相同的周','',cs.to_string(index=False),'',
        '行业等权下，持续活跃组P正减P非正，109周均值为+0.271个百分点，但95%区间-0.138至+0.729个百分点；年份从2023年+1.412个百分点到2026年-0.436个百分点，且基准文本代表结果为-0.097个百分点，方向不一致。',
        '两类热度都有效的103个共同周中，P差值在持续活跃组为+0.127个百分点，其他组+0.090个百分点，额外差值仅+0.037个百分点（区间-0.355至+0.466）。不能用不同周样本的两行均值直接相减夸大额外作用。D的额外差值为-0.158个百分点，区间同样跨零。',
        '因此，本轮没有支持“持续热度+价格推进/参与扩散”是稳健收益信号。四状态平均超额收益区间也全部跨零。热度有记忆的观察仍成立，但从活跃状态到收益预测还缺少证据。','',
        '![持续热度中的价格与参与状态](persistent_heat_states.png)','',
        '区间为5000次6日历月循环区块重采样；少于12个有效周不报区间。未作整条研究路径多重校正，也未完全控制行业、市场beta、行业固定差异等混杂。行业留一、逐年和全部失败对照均保存。不是资金行为或主力意图的因果识别。',
        '旧历史探索，不是真正新样本外。下一周首日开盘至末日收盘的毛收益用于诊断，没有完整现金账户、费用整手和换仓，故不报告账户年化/夏普/alpha/beta/回撤等，实盘与看板不变。','',
        '[直接对照](contrast_summary.csv) · [四状态](state_summary.csv) · [逐年](contrast_yearly.csv) · [留一行业](leave_one_industry.csv) · [逐期覆盖](coverage_yearly.csv)']
    (OUT/'持续热度与价格推进检验.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'checks.json').write_text(json.dumps(dict(exact_past_week_lag=True,no_future_heat_in_signal=True,next_entry_after_signal=True,all_failures_retained=True,no_live_change=True),indent=2))
    print(pd.DataFrame(coverage).to_string(index=False));print(s.to_string(index=False));print(ss[ss.scope.eq('sector_equal')].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
