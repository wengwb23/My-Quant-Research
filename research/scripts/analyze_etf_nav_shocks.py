"""NAV/price identity attribution, common samples, liquidity and period sensitivities."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_nav_shocks_results';SOURCE=ROOT/'research/results/research_etf_short_shocks_results'

def main():
    e=pd.read_parquet(OUT/'event_decomposition.parquet');reps=pd.read_parquet(SOURCE/'benchmark_representatives.parquet');counts=reps.groupby('date').size();dates=counts[counts>=10].index;e=e[e.date.isin(dates)].copy()
    q=reps.groupby('date').liquidity.rank(pct=True);reps['liquidity_band']=np.select([q<=1/3,q<=2/3],['low','middle'],default='high')
    e=e.merge(reps[['date','code','liquidity_band']],on=['date','code'],validate='one_to_one')
    good=e[['asset_component','basis_component','entry_gap_component','market_adjusted','future_risk_ratio']].notna().all(axis=1)
    rows=[];samples=[];meta=[]
    for sample,mask,cols in [('NAV_all',good,['market_adjusted','asset_component','basis_component','entry_gap_component']),('NAV_unit_stable',good&e.unit_stable,['market_adjusted','asset_component','basis_component','entry_gap_component']),('same_text_peer',e[['peer_asset_component','market_adjusted','future_risk_ratio']].notna().all(axis=1),['market_adjusted','peer_asset_component','peer_difference_component'])]:
        z=e[mask].copy();z['sample']=sample;samples.append(z)
        meta.append(dict(sample=sample,events=len(z),ETF=z.code.nunique(),text_groups=z.key.nunique(),days=z.date.nunique(),first=str(z.date.min().date()),last=str(z.date.max().date())))
        for (date,side),g in z.groupby(['date','side']):rows.append(dict(sample=sample,date=date,side=side,n=len(g),**{col:g[col].mean() for col in cols}))
    d=pd.DataFrame(rows);d.to_csv(OUT/'daily_decomposition.csv',index=False);pd.DataFrame(meta).to_csv(OUT/'matched_coverage.csv',index=False)
    allmatched=pd.concat(samples,ignore_index=True);allmatched.groupby(['sample',allmatched.date.dt.year]).agg(events=('code','size'),ETF=('code','nunique'),text_groups=('key','nunique'),days=('date','nunique')).to_csv(OUT/'coverage_yearly.csv')
    rng=np.random.default_rng(2026111910);cal=pd.period_range(reps.date.min(),reps.date.max(),freq='M').astype(str);n=len(cal);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        if g[col].notna().sum()<12:return np.nan,np.nan
        t=g.assign(month=g.date.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    ss=[]
    for (sample,side),g in d.groupby(['sample','side']):
        for col in ['market_adjusted','asset_component','basis_component','entry_gap_component','peer_asset_component','peer_difference_component']:
            if g[col].notna().sum()==0:continue
            lo,hi=ci(g,col);ss.append(dict(sample=sample,side=side,component=col,days=len(g),events=g.n.sum(),mean=g[col].mean(),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(ss);s.to_csv(OUT/'summary.csv',index=False)
    d.assign(year=d.date.dt.year).groupby(['sample','side','year']).mean(numeric_only=True).to_csv(OUT/'yearly.csv')
    sensitivities=[];daily_sens=[]
    for scope,data in [('all',e[good]),('unit_stable',e[good&e.unit_stable])]:
        for period,mask in [('2010_2019',data.date.lt('2020-01-01')),('2020_2026',data.date.ge('2020-01-01')),('2024_2026',data.date.ge('2024-01-01'))]:
            z=data[mask]
            for band,g in [('all',z),('low',z[z.liquidity_band.eq('low')]),('middle',z[z.liquidity_band.eq('middle')]),('high',z[z.liquidity_band.eq('high')])]:
                for side,u in g.groupby('side'):
                    daily=u.groupby('date')[['market_adjusted','asset_component','basis_component','entry_gap_component']].mean().reset_index()
                    for col in ['market_adjusted','asset_component','basis_component','entry_gap_component']:
                        lo,hi=ci(daily,col);sensitivities.append(dict(scope=scope,period=period,liquidity_band=band,side=side,component=col,events=len(u),days=len(daily),mean=daily[col].mean(),ci_low=lo,ci_high=hi))
    sens=pd.DataFrame(sensitivities);sens.to_csv(OUT/'liquidity_period_sensitivity.csv',index=False)
    pairs=[]
    for period,cutoff in [('2020_2026','2020-01-01'),('2024_2026','2024-01-01')]:
        z=e[good&e.unit_stable&e.side.eq('up')&e.date.ge(cutoff)]
        gg=z.groupby(['date','liquidity_band']).agg(n=('code','size'),market_adjusted=('market_adjusted','mean'),basis_component=('basis_component','mean')).reset_index()
        nn=gg.pivot(index='date',columns='liquidity_band',values='n')
        if 'low' not in nn or 'high' not in nn:continue
        shared=nn.index[nn.low.ge(2)&nn.high.ge(2)]
        for col in ['market_adjusted','basis_component']:
            w=gg.pivot(index='date',columns='liquidity_band',values=col).loc[shared];delta=(w.high-w.low).rename('difference').reset_index();lo,hi=ci(delta,'difference');pairs.append(dict(period=period,component=col,days=len(delta),high_minus_low=delta.difference.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(pairs).to_csv(OUT/'liquidity_same_day_pairs.csv',index=False)
    current=[]
    for (date,side),g in e[e[['NAV_shock','basis_shock','shock']].notna().all(axis=1)].groupby(['date','side']):current.append(dict(date=date,side=side,n=len(g),shock=g.shock.mean(),NAV_shock=g.NAV_shock.mean(),basis_shock=g.basis_shock.mean()))
    current=pd.DataFrame(current);cs=[]
    for side,g in current.groupby('side'):
        for col in ['shock','NAV_shock','basis_shock']:
            lo,hi=ci(g,col);cs.append(dict(side=side,component=col,days=len(g),mean=g[col].mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(cs).to_csv(OUT/'current_shock_summary.csv',index=False)
    baseline=[]
    source=pd.read_parquet(SOURCE/'declustered_events.parquet');source=source[source.date.isin(dates)&source[['market_adjusted','future_risk_ratio']].notna().all(axis=1)]
    for label,z in [('original',source),('NAV_matched',e[good])]:
        for side,g in z.groupby('side'):baseline.append(dict(sample=label,side=side,events=len(g),days=g.date.nunique(),mean=g.groupby('date').market_adjusted.mean().mean()))
    pd.DataFrame(baseline).to_csv(OUT/'original_matched_comparison.csv',index=False)
    stable=e[good&e.unit_stable];raw=pd.read_parquet(OUT/'product_nav_daily.parquet');raw=raw[['date','code','raw_premium']];e0=e.merge(raw,on=['date','code'],validate='one_to_one',suffixes=('','_check'));assert np.allclose(e0.raw_premium,e0.raw_premium_check,equal_nan=True)
    endpoint=raw.rename(columns={'date':'exit_date','raw_premium':'raw_premium_exit'});verified=e[good&e.unit_stable].merge(endpoint,on=['exit_date','code'],how='left',validate='many_to_one');rawchange=np.log1p(verified.raw_premium_exit)-np.log1p(verified.raw_premium);basis_error=(rawchange-verified.basis_component).dropna();assert basis_error.abs().max()<1.01e-4
    checks=json.loads((OUT/'checks.json').read_text());checks.update(stable_unit_raw_premium_change_verified=True,stable_unit_check_events=len(basis_error),max_stable_unit_basis_error=float(basis_error.abs().max()),same_original_risk_sample=True);(OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,sample,title,cols in [(axs[0],'NAV_all','净值匹配事件',['asset_component','basis_component','entry_gap_component','market_adjusted']),(axs[1],'NAV_unit_stable','避开份额折算、分红等窗口',['asset_component','basis_component','entry_gap_component','market_adjusted']),(axs[2],'same_text_peer','同基准文本的其他ETF参照',['peer_asset_component','peer_difference_component','market_adjusted'])]:
        v=s[(s['sample']==sample)&(s.side=='up')].set_index('component').loc[cols]
        labels={'asset_component':'净值层','basis_component':'价格—净值\n基差变化','entry_gap_component':'次日开盘\n入场桥接项','market_adjusted':'合计','peer_asset_component':'其他ETF\n共同部分','peer_difference_component':'本ETF\n相对其他偏离'}
        ax.errorbar(range(len(v)),v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=4);ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(len(v)),[labels[c] for c in cols],fontsize=8);ax.set_title(title,fontsize=11)
    axs[0].set_ylabel('异常上涨后5日：对数收益贡献（百分点）');fig.suptitle('固定原异常事件：回吐来自哪里？\n各项为精确恒等式分解的事后描述；区间6日历月区块，非因果或账户收益',fontsize=11);fig.savefig(OUT/'nav_shock_decomposition.png',dpi=160);plt.close(fig)
    cov=json.loads((OUT/'coverage.json').read_text());cov['matched_same_prior_risk_sample_events']=int(good.sum());(OUT/'coverage.json').write_text(json.dumps(cov,indent=2))
    lines=['# ETF异常上涨后的回吐：净值变化还是交易偏离？','',
        '沿用上轮异常识别、1185ETF源池、404基准文本组、滞后模型和5交易日冷却事件；不重新选阈值。近期基金净值已分页补至2026-11-18。所有净值用于事后分解，不假定信号收盘前可见。','', '## 覆盖与同样本','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',pd.DataFrame(meta).to_string(index=False),'',
        '原目录1871项及排除见[原研究审计](../research_etf_short_shocks_results/ETF短期异常与热度意外检验.md)。全1185产品均有部分日净值配对，但事件仅来自事前流动性代表；同文本组非认证独立指数或相同真实持仓。每日至少10个有效代表。与上轮主统计一致，当前结果同时要求未来五日风险指标有效；不能悄悄把仅有收益端点者混入扩大样本。','',pd.DataFrame(baseline).to_string(index=False),'',
        '## 为什么不能直接拿收盘价除单位净值','',
        '份额折算时单位净值与交易价格可能按不同日切换单位。例如512480在2026-07-02原始收盘2.700、单位净值1.3447，直接算出约100.8%溢价；但该日价格仍按旧份额单位交易，净值已切换折算单位，下一交易日价格复权因子翻倍。复权净值从5.8636变为5.3788，与复权价格变化方向基本一致。此项是单位日期错位警报，不能直接当100%可套利机会。原始比值异常已全量留档，未一概当错误删除。','',
        '使用供应商adj_nav与ETF复权价格；两者可能有不同归一化常数，因此只解释基差的变化，不能将其水平直接称实际折溢价。无公司行动的稳定单位窗口另作敏感性检验：t-1至t+5共7个市场日净值齐全、ETF复权因子不变、adj_nav/unit_nav因子的相对范围不超过1e-4。此容差只是数值/单位审计，不是交易参数。','',
        '## 精确分解公式','',
        '令c_t=log(ETF复权收盘)、n_t=log(复权单位净值)、b_t=c_t-n_t；信号日为t，下一交易日开盘为o，第5交易日收盘为v。令m为沪深300指数对数价格，beta沿用信号前估计、在持有期固定。',
        '`F = (c_v-c_o) - beta*(m_v-m_o)` 为原下一开盘至第5收盘市场调整收益。',
        '`N = (n_v-n_t) - beta*(m_v-m_t)` 为净值层变化；`B=b_v-b_t`为价格—净值基差变化；`G=-(c_o-c_t)+beta*(m_o-m_t)`为入场桥接项。',
        '**逐事件严格满足 F=N+B+G。** G必须保留，因为没有开盘净值，不能把收盘到收盘净值变化直接当开盘到收盘可买收益。净值层仍包括基金持仓、现金、费用和跟踪差异，不等同纯行业盈利；基差还可能含数据/复权方法差异。',
        '当日异常残差也作分解：epsilon=Z*sigma，NAV_shock=(n_t-n_t-1)-a-beta*mreturn，basis_shock=(b_t-b_t-1)，两者之和逐值等于epsilon。','',
        '## 当前异常来自哪一层','',pd.DataFrame(cs).to_string(index=False),'',
        '## 后续回吐分解','',s.to_string(index=False),'',
        '上述均先逐日对事件等权，再跨日期等权；置信区间5000次6日历月循环区块。各项可以一正一负，不能用它们的比值宣称因果贡献百分比。','',
        '## 同文本其他ETF对照','',
        '在每个事件当日合格同文本产品中，取除本ETF外其他产品的同持有窗口平均收益，至少1只其他产品；基准beta用事件ETF自身值。因此原F=其他ETF共同部分+本ETF相对其他的偏离。其他产品按当时资格选，不按未来流动性选；未来端点可观察性仍有选择偏差。文本可能合并不同基准细节，不冒充严格同持仓套利对。','',
        '## 流动性与历史阶段','',
        '全部代表按信号前60日平均成交额在同日截面划分低/中/高三等份，再比较2010—2019、2020—2026、2024—2026。三等份是固定诊断分层，不是最优交易门槛；跨层存在基金类型及行业差异，不解释成纯流动性因果效应。完整表见下方，不只挑显著年份。','',
        '高低流动性两类在同一天各至少2个异常上涨事件时，另作高减低的同日直接比较；不能直接相减出现日期不同的分组均值。','',pd.DataFrame(pairs).to_string(index=False),'',
        '![净值和同类ETF分解](nav_shock_decomposition.png)','',
        '净值最早记录公告版本不代表认证当时数据库快照；相同最早公告多值者排除、不向前填充。NAV有公告延迟，盘中IOPV不是本报告的收盘净值。[Tushare净值字段与更新说明](https://tushare.pro/document/2?doc_id=119)。',
        '数据分解恒等式不是经济因果识别。旧历史反复探索、没有全路径多重校正；大额基差变化可能来自真实流动性、份额/复权或数据问题，未将所有极端点当作可套利机会。没有资金账户、费用整手及成交约束，不报告策略年化/夏普/alpha/beta/回撤，实盘与看板保持。','',
        '[分解统计](summary.csv) · [逐年](yearly.csv) · [流动性与时段](liquidity_period_sensitivity.csv) · [样本对照](original_matched_comparison.csv) · [单位净值比值警报](raw_unit_premium_flags.csv)']
    lines+=['','## 本轮机制判断','',
        '原事件与净值匹配事件仅相差2个，异常上涨后的平均市场调整收益几乎相同（-0.429%），不是换样本产生新结论。其恒等式分解约为：净值层+0.096个百分点、基差变化-1.008个百分点、次日开盘桥接+0.483个百分点。净值层区间跨零；不支持把整个回吐描述成行业普遍反转。',
        '稳定单位窗口结果接近：+0.089-0.992+0.465=-0.438个百分点；另核对原始收盘价/单位净值之比的变化，误差低于1.01e-4，降低复权归一化混淆。不同分量的统计关联不等于纯资金供求因果贡献。',
        '2020—2026稳定单位窗口中，成交额排名低、中、高三组，异常上涨后市场调整收益分别约-0.625%、-0.248%、-0.005%；高组区间-0.234%至+0.229%，没有稳定整体反转。高组基差变化约-0.149个百分点，显著小于低组-0.879个百分点；分组日期和品种结构差异另用共同日期对照，并保留混杂限制。',
        '同文本其他ETF对照子样本中，总回吐约-0.134个百分点、区间跨零；本ETF相对其他ETF的偏离约-0.100个百分点，区间不跨零。支持交易层偏离值得单独测量，但该样本只有185个文本组，不能将差值硬推广到全市场。',
        '因此，把当前异常拆为净值/资产层与价格偏离层，比一概叫行业异常更准确。最需要避免的是将低流动性偏离和滞后净值解释成稳定可交易机会；后续应以真实指数标识、可得IOPV/净值时点、买卖价差与成交约束验证。原广度择势不变，不据此启用反向交易。']
    (OUT/'ETF异常的净值与交易偏离分解.md').write_text('\n'.join(lines),encoding='utf-8');print(pd.DataFrame(meta).to_string(index=False));print(s[s.side.eq('up')].to_string(index=False));print(sens[(sens.side=='up')&(sens.scope=='unit_stable')&(sens.liquidity_band.isin(['all','high']))].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
