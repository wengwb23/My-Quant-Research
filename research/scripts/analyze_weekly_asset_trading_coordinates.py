"""Common-panel meaning, memory and outcome evidence for N,Q,D,H coordinates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weekly_asset_trading_coordinates_results'

def main():
    p=pd.read_parquet(OUT/'all_product_weekly.parquet');reps=pd.read_parquet(OUT/'all_representatives.parquet').dropna(subset=['N','Q'])
    old=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet');old=old.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key'])
    dh=old.merge(p[['code','signal','N','Q','nav_ann','unit_stable','ordinal']],on=['code','signal'],how='left',validate='one_to_one').dropna(subset=['N','Q'])
    sector=dh.groupby(['signal','period','ordinal','sector']).agg(P=('P','mean'),N=('N','mean'),Q=('Q','mean'),P_old_median=('P','median'),D=('D','first'),H=('H','first'),D_market=('D_market','first'),H_market=('H_market','first'),next_return=('next_return','mean'),nav_ann=('nav_ann','max')).reset_index()
    assert np.allclose(sector.P,sector.N+sector.Q,atol=1e-10)
    scopes=[('wide_text_groups',reps,['P','N','Q']),('DH_text_groups',dh,['P','N','Q','D','H']),('DH_sector_equal',sector,['P','N','Q','D','H','P_old_median'])]
    rows=[];coverage=[];labelrows=[];details=[]
    historical=p[['code','ordinal','P','N','Q','nav_ann']].rename(columns={x:'lag_'+x for x in ['P','N','Q','nav_ann']});historical.ordinal+=1
    for scope,data,axes in scopes:
        data=data.copy();min_n=10 if scope=='wide_text_groups' else 6
        for signal,g in data.groupby('signal'):
            if len(g)<min_n:continue
            labelrows.append(dict(scope=scope,signal=signal,label_changed=((g.P>0)!=(g.N>0)).mean(),n=len(g)))
            for a,b in [('P','N'),('P','Q'),('N','Q')]+([('N','D'),('Q','D'),('N','H'),('Q','H'),('P','D'),('P','H')] if 'D' in axes else []):
                rows.append(dict(scope=scope,signal=signal,kind='same_week_correlation',measure=a+'_'+b,n=len(g),value=g[a].corr(g[b],method='spearman')))
            mature=g.dropna(subset=['next_return'])
            if len(mature)>=min_n:
                for axis in axes:rows.append(dict(scope=scope,signal=signal,kind='future_return_IC',measure=axis,n=len(mature),value=mature[axis].corr(mature.next_return,method='spearman')))
        if scope=='DH_sector_equal':
            lag=data[['sector','ordinal','P','N','Q','nav_ann']].copy();lag.ordinal+=1;lag=lag.rename(columns={x:'lag_'+x for x in ['P','N','Q','nav_ann']});z=data.merge(lag,on=['sector','ordinal'],validate='one_to_one')
        else:z=data.merge(historical,on=['code','ordinal'],validate='one_to_one')
        z=z.dropna(subset=['lag_P','lag_N','lag_Q']);z['lag_known']=z.lag_nav_ann.lt(z.signal)
        for signal,g in z.groupby('signal'):
            if len(g)<min_n:continue
            for axis in ['P','N','Q']:rows.append(dict(scope=scope,signal=signal,kind='coordinate_memory',measure=axis,n=len(g),value=g[axis].corr(g['lag_'+axis],method='spearman')))
            g=g[g.lag_known].dropna(subset=['next_return']);assert (g.lag_nav_ann<g.signal).all()
            if len(g)>=min_n:
                for axis in ['P','N','Q']:rows.append(dict(scope=scope,signal=signal,kind='lagged_known_future_IC',measure=axis,n=len(g),value=g['lag_'+axis].corr(g.next_return,method='spearman')))
        coverage.append(dict(scope=scope,rows=len(data),weeks=data.signal.nunique(),ETF=data.code.nunique() if 'code' in data else None,groups=data.key.nunique() if 'key' in data else None,industries=data.sector.nunique() if 'sector' in data else None,first=str(data.signal.min().date()),last=str(data.signal.max().date())))
        details.append(data.assign(scope=scope))
    r=pd.DataFrame(rows);r.to_csv(OUT/'weekly_metrics.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'scope_coverage.csv',index=False);pd.DataFrame(labelrows).to_csv(OUT/'price_asset_label_changes.csv',index=False)
    pd.concat(details,ignore_index=True).to_parquet(OUT/'coordinate_panel.parquet',index=False)
    cal=pd.period_range(p.signal.min(),p.signal.max(),freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111911);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    sums=[]
    for keys,g in r.groupby(['scope','kind','measure']):
        lo,hi=ci(g,'value');sums.append(dict(scope=keys[0],kind=keys[1],measure=keys[2],weeks=g.value.notna().sum(),mean=g.value.mean(),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False)
    changes=[]
    for (scope,kind),g in r[r.kind.isin(['future_return_IC','lagged_known_future_IC'])].groupby(['scope','kind']):
        wide=g.pivot(index='signal',columns='measure',values='value')
        for a,b in [('N','P'),('Q','P')]+([('P','P_old_median')] if 'P_old_median' in wide else []):
            delta=(wide[a]-wide[b]).rename('difference').dropna().reset_index();lo,hi=ci(delta,'difference');changes.append(dict(scope=scope,kind=kind,comparison=a+'-'+b,weeks=len(delta),difference=delta.difference.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(changes).to_csv(OUT/'paired_return_information.csv',index=False)
    r.assign(year=r.signal.dt.year).groupby(['scope','kind','measure','year']).agg(weeks=('value','count'),mean=('value','mean')).to_csv(OUT/'yearly.csv')
    strata=[];wide=reps.copy();rank=wide.groupby('signal').liquidity.rank(pct=True);wide['liquidity_band']=np.select([rank<=1/3,rank<=2/3],['low','middle'],default='high')
    for (band,signal),g in wide.groupby(['liquidity_band','signal']):
        g=g.dropna(subset=['next_return'])
        if len(g)<6:continue
        for axis in ['P','N','Q']:strata.append(dict(band=band,signal=signal,measure=axis,n=len(g),IC=g[axis].corr(g.next_return,method='spearman')))
    strata=pd.DataFrame(strata);strata.to_csv(OUT/'liquidity_weekly.csv',index=False);st=[]
    for keys,g in strata.groupby(['band','measure']):
        lo,hi=ci(g,'IC');st.append(dict(band=keys[0],measure=keys[1],weeks=len(g),mean=g.IC.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(st).to_csv(OUT/'liquidity_summary.csv',index=False)
    stable=[]
    for signal,g in reps[reps.unit_stable].groupby('signal'):
        g=g.dropna(subset=['next_return'])
        if len(g)<10:continue
        for axis in ['P','N','Q']:stable.append(dict(signal=signal,measure=axis,value=g[axis].corr(g.next_return,method='spearman')))
    stable=pd.DataFrame(stable);ss=[]
    for axis,g in stable.groupby('measure'):
        lo,hi=ci(g,'value');ss.append(dict(measure=axis,weeks=len(g),mean=g.value.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(ss).to_csv(OUT/'stable_units_summary.csv',index=False)
    # Market-relative identity uses the same split of the300ETF, not a new arbitrary common subtraction.
    market=p[p.code.eq('510300.SH')][['signal','P','N','Q']].rename(columns={c:'market_'+c for c in ['P','N','Q']});relative=sector.merge(market,on='signal',validate='many_to_one')
    for col in ['P','N','Q']:relative[col+'_relative']=relative[col]-relative['market_'+col]
    assert np.allclose(relative.P_relative,relative.N_relative+relative.Q_relative,atol=1e-10)
    relative['D_relative']=relative.D-relative.D_market;relative['H_relative']=relative.H-relative.H_market
    latest=relative[relative.signal.eq(relative.signal.max())].copy();names=pd.read_parquet(ROOT/'data/industry/classify_sw2021_l1.parquet');namecol='industry_name' if 'industry_name' in names else 'index_name';codecol='index_code';lookup=names.set_index(codecol)[namecol].to_dict();latest['industry_name']=latest.sector.map(lookup).fillna(latest.sector);latest.to_csv(OUT/'latest_common_coordinate_map.csv',index=False)
    relchanges=relative.assign(label_changed=(relative.P_relative.gt(0)!=relative.N_relative.gt(0))).groupby('signal').label_changed.mean();relchanges.to_csv(OUT/'relative_price_asset_label_changes.csv')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
    for ax,scope,kind,title,axes in [(axs[0],'DH_sector_equal','same_week_correlation','与参与扩散D的同期关系',['P_D','N_D','Q_D']),(axs[1],'DH_sector_equal','future_return_IC','原D/H行业共同池：后续收益信息',['P','N','Q']),(axs[2],'wide_text_groups','future_return_IC','更广ETF池：后续收益信息',['P','N','Q'])]:
        v=s[(s.scope==scope)&(s.kind==kind)].set_index('measure').loc[axes];ax.errorbar(range(3),v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=4);ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(3),axes);ax.set_title(title,fontsize=11)
    fig.suptitle('价格推进P = 净值推进N + 交易偏离Q\n同窗末两日；NAV为事后观察，95%区间6日历月区块，旧历史探索',fontsize=12);fig.savefig(OUT/'asset_trading_coordinates.png',dpi=165);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,7),layout='constrained');scale=max(float(latest.Q_relative.abs().max())*10000,1e-6);size=50+latest.H_relative.rank(pct=True)*220
    points=ax.scatter(latest.N_relative*100,latest.D_relative*100,s=size,c=latest.Q_relative*10000,cmap='coolwarm',vmin=-scale,vmax=scale,edgecolors='gray',alpha=.8)
    offsets={'医药生物':(5,-15),'公用事业':(5,12),'基础化工':(5,-13),'有色金属':(5,-14),'电子':(-30,5),'机械设备':(5,10)}
    for row in latest.itertuples():ax.annotate(row.industry_name,(row.N_relative*100,row.D_relative*100),xytext=offsets.get(row.industry_name,(5,5)),textcoords='offset points',fontsize=8)
    ax.axvline(0,c='gray',lw=1);ax.axhline(0,c='gray',lw=1);ax.set_xlabel('N：净值末两日推进 − 300ETF同期净值推进（百分点）');ax.set_ylabel('D：普通同行扩散变化 − 市场扩散变化（百分点）');fig.colorbar(points,ax=ax,label='Q：相对300ETF的基差变化（基点）');ax.set_title(f'共同样本观察图：{latest.signal.max():%Y-%m-%d}\n点大小为H相对热度的当周排名；颜色为交易偏离Q；非实时或买卖建议',fontsize=12);fig.savefig(OUT/'latest_common_map.png',dpi=165);plt.close(fig)
    cov=json.loads((OUT/'coverage.json').read_text());checks=json.loads((OUT/'checks.json').read_text());checks.update(industry_linear_identity_verified=True,relative_identity_verified=True,lag_NAV_announcements_before_signal=True);(OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    labels=pd.DataFrame(labelrows).groupby('scope').label_changed.mean();lines=['# 市场坐标：资产推进、交易偏离、参与扩散与活跃状态','',
        '## 固定观察定义','',
        '保留原P、D、H观察版，不改实盘。只把P拆成同一窗口内的净值推进N与交易偏离Q：P=log(C_t/C_t-2)，N=log(V_t/V_t-2)，Q=P-N。C是复权ETF收盘，V是供应商复权单位净值，t为至少4交易日完整周的末日；t-2是两个市场交易日前，不取最后可见旧报价填补。',
        'N描述基金资产净值变化，包含现金、费用和跟踪差异；Q描述复权交易价格相对复权净值基差的变化，不等同基差水平或可套利溢价。当前N/Q来自事后净值，不能假设收盘前可得。D/H仍按普通同行10%+20%制度、剔除本周任何收盘涨停者的原定义。','',
        '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',pd.DataFrame(coverage).to_string(index=False),'',
        '源目录1871项沿用前轮境内股票筛选，1367个有旧报价候选重新按每周61条事前报价和滞后成交额检验，避免被日线回归120条门槛无谓缩小。跨境/非股票/特殊结构及刚上市无历史者不混入，缺NAV不填。代表先在价格合格池按此前60日平均成交额选择，之后才看NAV是否可配，避免按净值是否存在换代表。目录/基准版本未认证历史不可变，退市缺失偏差仍在。','',
        '行业层P/N/Q必须用相同代表的算术均值，以保持恒等式；原行业P取中位数，另保留P_old_median作配对对照，不能把汇总方式变化当分解效果。D/H没有替换，证券、软件等行业代理依然不是ETF真实成分。全产品数不等于独立样本，文本组也不是认证独立指数代码。','',
        '## 同期关系、记忆与后续信息','',s.to_string(index=False),'',
        'future_return_IC是当周坐标与下一完整自然周首日开盘到末日收盘收益的截面排名相关。没有扣费，不是账户策略；当周NAV时点未认证，不能视为可执行预测。coordinate_memory在严格相邻自然周同ETF代码（行业层为同行业）比较，缺失周不跨越。',
        'lagged_known_future_IC使用上一完整自然周P/N/Q，且NAV公告日期严格早于本周信号，给出保守时点对照；它增加一周延迟，不应与当前观察混为同一信号。行业层代表成分跨周可能改变。历史NAV修订版本仍有偏差。','',
        '## 同样本差值','',pd.DataFrame(changes).to_string(index=False),'',
        '## 状态标签改变','',labels.to_string(),'','相对沪深300ETF参照后，行业P与N正负标签改变的周均比例：'+str(relchanges.mean())+'。相对P/N/Q按同一300ETF价格与NAV拆分，因此仍精确满足P_relative=N_relative+Q_relative；不是beta对冲或统计正交。','',
        '## 流动性与份额单位敏感性','',pd.DataFrame(st).to_string(index=False),'',pd.DataFrame(ss).to_string(index=False),'',
        '成交额低/中/高按同周代表事前成交额三等分，未搜索最佳门槛；类别和日期仍混杂。稳定单位筛选只看当前末两日窗口，不要求未来没有公司行动。各类出现日期不同，不能直接相减声称纯流动性额外效应。',
        '![坐标拆分检验](asset_trading_coordinates.png)','',
        '## 同一时点的观察图','',
        '下图只使用D/H、价格和净值都覆盖的最新共同信号周（2026-11-06），不是2026-11-19实时地图。横轴为净值相对300ETF推进，纵轴为参与扩散相对普通股票市场的变化；点大小为H相对热度在当周行业中的百分位，颜色为Q相对300ETF基差变化。正负为相对含义，不是绝对涨跌；没有按未来收益挑展示周。','',
        '![最新共同周坐标图](latest_common_map.png)','',
        '各区间为5000次6日历月循环块；旧历史反复探索，无整条路径多重校正。更多ETF扩大观察覆盖，不自动消除过拟合，不认定四轴独立或因果。没有完整费用现金整手、可成交及换仓，故不报告账户年化/夏普/alpha/beta/回撤。实盘及看板不改。','',
        '[逐年](yearly.csv) · [覆盖](coverage_yearly.csv) · [同池差值](paired_return_information.csv) · [滞后与当前统计](summary.csv) · [稳定单位](stable_units_summary.csv)']
    lines+=['','## 本轮认识','',
        '原D/H的20行业共同样本中，P与N的平均截面排名相关0.982；用N替代P后，相对市场正负标签仅约3.44%的行业—周改变。普通行业周度排序中，价格推进与净值推进相近，不能从上轮少数异常事件推断全部ETF价格都被交易偏离主导。',
        'D与N相关0.452、与Q仅0.033；H与N约0.091、与Q约-0.034。N/D更贴近资产上涨与参与面的关系；Q与这些行业状态联系弱，但不是已证明统计独立。',
        '广泛池当前Q与下一周收益的IC约-0.061，区间-0.072至-0.050；单位稳定窗口约-0.058，高成交额组约-0.032。原20行业等权Q约-0.021，区间跨零。提示Q可能更偏ETF产品/交易层，不能直接升级成普遍行业择时坐标；规模、品种、净值误差等混杂未剥离。',
        '广泛池N的当前收益IC约+0.014，区间跨零；原行业共同池N约-0.036，区间也跨零。把P拆清楚改善经济解释，没有证明N是稳定盈利信号。',
        '保守使用上一周已公告坐标时，广泛池N的IC约+0.041、P约+0.039；需看同周N-P配对差值，不能因N自身显著就称新分解带来增益。该对照改变了一周时点，不是新样本外。',
        '现阶段更合适的组织是：市场与行业观察用N（净值推进）、D（参与扩散）、H（活跃状态），另外保留Q（交易偏离）作为产品交易层。原P可由N+Q复原；不把P/N/Q同时当三条独立轴，也不强行把四轴变成PCA或买入评分。']
    (OUT/'市场坐标的资产与交易层拆分.md').write_text('\n'.join(lines),encoding='utf-8');print(pd.DataFrame(coverage).to_string(index=False));print(s[s.scope.eq('DH_sector_equal')].to_string(index=False));print(s[s.scope.eq('wide_text_groups')&s.kind.isin(['future_return_IC','coordinate_memory'])].to_string(index=False));print('relative labels',relchanges.mean());print(pd.DataFrame(st).to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
