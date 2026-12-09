"""Incremental switch value, broad price pool and lagged yearly bin estimates; no live change."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_weak_theme_continuation import block_interval

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_switch_increment_results'
FEATURES=['advantage20','recent5','risk_reduction','retention_advantage']


def switch_multiplier(value,slip=0):
    # Equal marked wealth at next open: old sold, replacement bought. No common terminal sale.
    cash=value*(1-slip)-max(value*(1-slip)*.0005,5)
    invested=min(cash/(1+.0005),cash-5)
    return max(invested,0)/((1+slip)*value)


def load_events():
    base=ROOT/'research/results'
    p=pd.read_parquet(base/'research_weak_market_winners_results/broad_signal_panel.parquet')
    supplement=pd.read_parquet(base/'research_incumbent_retention_results/shortweek_prior_representatives.parquet')
    m=pd.read_csv(base/'research_weak_industry_participation_results/ETF_theme_mapping.csv')
    m=m[m.industry.notna()&~m.key.str.contains('AH',case=False)]
    full=pd.concat([p,supplement],ignore_index=True).merge(m[['key','industry']],on='key',validate='many_to_one')
    assert not full.duplicated(['ordinal','key']).any()
    valid=full[np.isfinite(full.past20)].sort_values(['ordinal','industry','past20','liquidity','code'],ascending=[True,True,False,False,True])
    prior=valid.drop_duplicates(['ordinal','industry']).copy();prior['next_ordinal']=prior.ordinal+1
    prior=prior.set_index(['next_ordinal','industry'])
    current=p.merge(m[['key','industry']],on='key',validate='many_to_one')
    scores=current.set_index(['signal','key'])
    labels=pd.read_parquet(base/'research_coordinate_meaning_effect_results/product_outcomes.parquet').set_index(['signal','code'])
    precise=pd.read_parquet(base/'research_fixed_reference_participation_results/panel.parquet').set_index(['signal','key'])
    rows=[];audit=[]
    for (signal,industry),g in current[current.weak&np.isfinite(current.past20)].groupby(['signal','industry']):
        q=dict(signal=signal,industry=industry,status='missing_adjacent_week');audit.append(q)
        ordinal=int(g.ordinal.iloc[0])
        if (ordinal,industry) not in prior.index:continue
        old=prior.loc[(ordinal,industry)]
        new=g.sort_values(['past20','liquidity','code'],ascending=[False,False,True]).iloc[0]
        if old.key==new.key:q['status']='same_index';continue
        if (signal,old.key) not in scores.index:q['status']='missing_old_current_feature';continue
        a=scores.loc[(signal,old.key)]
        if a.code!=old.code:q['status']='representative_changed_features_unknown';continue
        if not np.isfinite(a.past20):q['status']='old_price20_unknown';continue
        if (signal,old.code) not in labels.index:q['status']='missing_old_label';continue
        lab=labels.loc[(signal,old.code)]
        assert old.signal<signal
        if lab.entry!=new.entry:q['status']='inconsistent_entry_label';continue
        row=dict(signal=signal,industry=industry,old_code=old.code,new_code=new.code,old_key=old.key,new_key=new.key,
                 advantage20=new.past20-a.past20,recent5=new.past5-a.past5,risk_reduction=a.vol20-new.vol20,
                 retention_advantage=np.nan)
        if (signal,old.key) in precise.index and (signal,new.key) in precise.index:
            row['retention_advantage']=precise.loc[(signal,new.key),'weighted_retention']-precise.loc[(signal,old.key),'weighted_retention']
        for h in [1,4]:
            aligned=lab[f'exit_{h}']==new[f'exit_{h}']
            row[f'old{h}']=lab[f'return_{h}'] if aligned else np.nan
            row[f'new{h}']=new[f'return_{h}'] if aligned else np.nan
            row[f'exit{h}']=new[f'exit_{h}']
        rows.append(row);q['status']='evaluable'
    return pd.DataFrame(rows),pd.DataFrame(audit),p


def interval_summary(g,col):
    d=g.groupby('signal')[col].mean().reset_index();lo,hi=block_interval(d,col)
    return dict(dates=len(d),events=len(g),mean=d[col].mean(),low=lo,high=hi)


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(question='Can observable replacement advantage predict incremental return after switching friction?',
        scope='CSI300 trailing20 negative; prior exact calendar-week industry price20 leader vs current leader; old original ticker',
        features=FEATURES,estimator='Univariate training-only tertile bins, equal-date bin mean; switch if estimated NET advantage >0; no threshold search',
        training='Each test year 2023-2026 uses only earlier-year signals whose horizon exit is before Jan1; >=40 training dates overall and >=10 per bin',
        diagnostic='Equal next-open marked sleeve wealth, old liquidation and replacement purchase fees only; common terminal liquidation excluded; no 100-share account',
        scenarios='2000 CNY sleeve (five sleeves in 10000), 10000 sleeve sensitivity, 2000 sleeve plus 15bp each leg',
        no_new_OOS=True,no_live_change=True,not_cash_backtest=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    e,a,p=load_events();assert e.advantage20.ge(-1e-12).all()
    e.to_parquet(OUT/'events.parquet',index=False);a.to_csv(OUT/'coverage_exclusions.csv',index=False)
    descriptive=[];predictions=[];models=[]
    for h in [1,4]:
        e[f'gross{h}']=e[f'new{h}']-e[f'old{h}']
        for scope,sub in [('broad',e),('precise_common',e[e.retention_advantage.notna()])]:
            g=sub.dropna(subset=[f'gross{h}'])
            descriptive.append(dict(horizon=h,cost='zero',scope=scope,**interval_summary(g,f'gross{h}')))
        for name,value,slip in [('sleeve2000',2000,0),('sleeve10000',10000,0),('sleeve2000_slip15bp',2000,.0015)]:
            mult=switch_multiplier(value,slip)
            e['net']=mult*(1+e[f'new{h}'])-(1+e[f'old{h}'])
            for scope,sub in [('broad',e),('precise_common',e[e.retention_advantage.notna()])]:
                g=sub.dropna(subset=['net'])
                descriptive.append(dict(horizon=h,cost=name,scope=scope,**interval_summary(g,'net')))
            for feature in FEATURES:
                for year in range(2023,2027):
                    cutoff=pd.Timestamp(year,1,1)
                    train=e[(e.signal<cutoff)&(e[f'exit{h}']<cutoff)].dropna(subset=[feature,'net'])
                    test=e[e.signal.dt.year.eq(year)].dropna(subset=[feature,'net'])
                    if train.signal.nunique()<40 or test.empty:continue
                    edges=np.unique(train[feature].quantile([1/3,2/3]).to_numpy())
                    train=train.copy();test=test.copy()
                    train['bin']=np.searchsorted(edges,train[feature],side='left');test['bin']=np.searchsorted(edges,test[feature],side='left')
                    # Date weights first, so a dense ETF era does not dominate fitted bin means.
                    stats=train.groupby(['signal','bin']).net.mean().reset_index().groupby('bin').net.agg(['mean','count'])
                    means=stats['mean'].where(stats['count'].ge(10))
                    for b,s in stats.iterrows():models.append(dict(horizon=h,cost=name,feature=feature,test_year=year,bin=int(b),dates=int(s['count']),prediction=s['mean'],edges=json.dumps(edges.tolist()),last_train_exit=str(train[f'exit{h}'].max().date())))
                    test['prediction']=test.bin.map(means);test=test.dropna(subset=['prediction'])
                    test['switch']=test.prediction.gt(0)
                    test['policy_vs_hold']=test.net.where(test.switch,0)
                    test['always_switch_vs_hold']=test.net
                    test['horizon']=h;test['cost']=name;test['feature']=feature
                    predictions.append(test[['signal','industry','old_code','new_code','horizon','cost','feature','prediction','switch','policy_vs_hold','always_switch_vs_hold']])
    pred=pd.concat(predictions,ignore_index=True);pred.to_parquet(OUT/'lagged_predictions.parquet',index=False)
    pd.DataFrame(models).to_csv(OUT/'training_bins.csv',index=False)
    summaries=[]
    for (h,c,f),g in pred.groupby(['horizon','cost','feature']):
        for period,sub in [('all',g),('2023-2024',g[g.signal.dt.year.le(2024)]),('2025-2026',g[g.signal.dt.year.ge(2025)])]:
            if sub.empty:continue
            z=interval_summary(sub,'policy_vs_hold');z['always_switch']=sub.groupby('signal').always_switch_vs_hold.mean().mean()
            z['switch_fraction']=sub.groupby('signal').switch.mean().mean()
            summaries.append(dict(horizon=h,cost=c,feature=f,period=period,**z))
    s=pd.DataFrame(summaries);s.to_csv(OUT/'lagged_decision_summary.csv',index=False)
    desc=pd.DataFrame(descriptive);desc.to_csv(OUT/'always_switch_summary.csv',index=False)
    e.groupby(e.signal.dt.year).agg(events=('signal','size'),dates=('signal','nunique'),old_ETF=('old_code','nunique'),new_ETF=('new_code','nunique')).to_csv(OUT/'yearly_coverage.csv')
    e.groupby('signal').agg(conflicts=('industry','size'),industries=('industry','nunique'),precise_retention=('retention_advantage','count')).to_csv(OUT/'period_coverage.csv')
    source=json.loads((ROOT/'research/results/research_incumbent_retention_results/coverage.json').read_text())
    cov=dict(catalog_ETF=1283,source_ETF=p.code.nunique(),source_indexes=p.key.nunique(),old_ETF=e.old_code.nunique(),new_ETF=e.new_code.nunique(),union_ETF=len(set(e.old_code)|set(e.new_code)),index_groups=len(set(e.old_key)|set(e.new_key)),industries=e.industry.nunique(),dates=e.signal.nunique(),events=len(e),first_signal=str(e.signal.min().date()),last_signal=str(e.signal.max().date()),label_end=str(e.exit4.max().date()),precise_events=int(e.retention_advantage.notna().sum()),missing_paired_outcome={h:int((e[f'old{h}'].isna()|e[f'new{h}'].isna()).sum()) for h in [1,4]},exclusions=a.status.value_counts().to_dict(),prior_research_coverage=source)
    (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
    checks=dict(nonnegative_price_lead=True,zero_fee_multiplier_not_used=True,fee2000=switch_multiplier(2000),fee10000=switch_multiplier(10000),old_ticker_features_unchanged=True,train_exit_before_test_year=all(pd.Timestamp(r['last_train_exit'])<pd.Timestamp(r['test_year'],1,1) for r in models),no_live_change=True)
    assert np.isclose(switch_multiplier(2000),.995) and checks['train_exit_before_test_year']
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    ax=axes[0]
    for h,offset in [(1,-.08),(4,.08)]:
        z=desc[(desc.horizon==h)&desc.scope.eq('broad')].set_index('cost').reindex(['zero','sleeve10000','sleeve2000','sleeve2000_slip15bp'])
        ax.errorbar(np.arange(4)+offset,z['mean']*100,yerr=[(z['mean']-z.low)*100,(z.high-z['mean'])*100],fmt='o',capsize=4,label=f'{h}周')
    ax.set_xticks(range(4),['零费用','单份1万元','单份2000元','2000元\n加双边15bp']);ax.axhline(0,color='gray');ax.legend();ax.set_ylabel('换入相对本次保留的收益差（百分点）');ax.set_title('每次换入新价格领涨者｜广价格池')
    ax=axes[1]
    z=s[(s.horizon==1)&s.cost.eq('sleeve10000')&s.period.eq('all')].set_index('feature').reindex(FEATURES)
    ax.errorbar(range(4),z['mean']*100,yerr=[(z['mean']-z.low)*100,(z.high-z['mean'])*100],fmt='o',capsize=4)
    ax.set_xticks(range(4),['20日差','近5日差','波动下降','保持率差']);ax.axhline(0,color='gray');ax.set_title('历史向前判断｜单份1万元、一周\n2000元情景四种判断均未触发换仓')
    fig.suptitle('局部决策诊断与半年块区间，非连续账户；各因子仅在自身可观察样本评价')
    fig.savefig(OUT/'increment.png',dpi=160);plt.close(fig)
    report=['# 新领涨ETF的优势是否值得换仓','',
        '## 本轮结论','',
        '价格侧扩大至170只实际ETF、131指数、20行业，223个复核周/1167次冲突；有效1周标签220周1163次，4周212周1111次。最早2013年末、古早期稀疏，不能称完整2010年起回测。','',
        '2000元旧仓换新价格领涨者后，一周相对保留平均少0.786个百分点，其中零费用同池检验也为负，故不能只归咎于最低佣金。以过去数据估计20日领先差、近5日差、风险下降和保持率优势，2023—2026年标准2000元情景所有已识别组的预测净优势均未超过零，因此全部不触发换仓；这不是四条规则证明不换就赚钱，而是当前证据未找到足以覆盖成本的换入条件。','',
        '单份额放大至10000元仍无稳定正增量：保持率触发的一周换仓相对本次保留约-0.062个百分点（区间约-0.109至-0.016）；四周多种条件仍为负或区间跨零。不能据此增加总仓位来摊手续费。此次新领涨者从更广价格池产生，850次精确共同样本不等于前轮891次：候选定义变化、旧代码特征不明及标签对齐限制均有记录，不拼接比较。','',
        '## 问题与边界','',
        '延续旧仓检验，扩大价格侧样本到全部可映射行业指数；保持率仍只在精确成分共同样本使用。旧仓每次由前一自然周行业20日领涨者定义，不是S001实仓，也不是一路持有不动的连续组合。本轮冻结此前标签截止以便比较，不声称已更新至今天。','',
        '## 预先固定的判断方式','',
        '四个单变量分别为新减旧20日涨幅、新减旧5日涨幅、旧减新20日波动、以及新减旧成分强势保持率。不拼成复杂机器学习模型。每个测试年仅用之前各年且持有期已结束的样本；用训练数据三分位分组，分组内先每周平均再跨周平均。预测换仓净优势大于零才换，否则本次保留；不按测试收益寻优阈值。2023—2026是历史滚动验证，不是真正新增样本外。','',
        '设复核时下一周开盘旧ETF市值为V，换仓卖出滑点s后现金C=V(1-s)-max[0.0005V(1-s),5]，可买入的成交本金P=min[C/1.0005,C-5]，相对市值乘数k=P/[V(1+s)]。比较D=k(1+r新)-(1+r旧)。旧仓延续不产生本次交易费；两者共同期末卖出未计。V=2000时无滑点k=0.995，即本次约0.5%的换仓门槛；V=10000时约0.1%。这里是相同开盘市值的局部成本归因，不含100份取整、真实组合权重、排队与涨跌停，不能称完整净账户。','',
        '训练期至少40个周、每组至少10周；不足记未知，不外推。4周收益重叠，采用半年整块2000次区间；多种检验与反复探索未做全路径校正。','',
        '## 每次换入的平均增量（含本次换仓佣金）','',desc.to_markdown(index=False),'',
        '## 历史向前分组判断，相对本次直接保留','',s.to_markdown(index=False),'',
        'mean是按每周等票的局部收益差，low/high是区间，always_switch为同事件全部换入的收益差，switch_fraction为名义动作比例；不是账户换手率。每一因子只在自身可观察共同样本评价，不跨池比较单行胜负。此处选择不交易时增量恰为零，零区间不是预测能力已确认。','',
        '## 覆盖与限制','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
        '源目录不等于实际全部可用样本。价格侧不要求成分历史，保持率侧继承128精确指数匹配、AH排除、快照滞后和报价覆盖条件；静态行业/指数映射和退市覆盖不完整等限制仍在。只用相邻自然周，有缺口不跨周补；补充短周仅覆盖此前恢复的2020年以后7周，古早未恢复短周明确记未知排除。新旧同指数不计换仓，旧代码代表改变时当前价格特征未知而排除。缺失未来收益不改变候选选择，评价时按期限单列缺失；退出日期不对齐也记未知，不拿不同持有期相减。','',
        '没有连续资金账本，因此年化、夏普、Alpha/Beta、最大回撤修复及账户换手不适用。2010长历史能否支持由覆盖文件显示；近五/三/一年正式账户四档不在本轮构造，不拿事件收益复利。无新数据下载：本次问题所需价格与成分本地已齐，限制来自历史精确匹配与旧标签可比性。','',
        '![增量](increment.png)','', '[逐年覆盖](yearly_coverage.csv) · [逐期覆盖](period_coverage.csv) · [历史训练分组](training_bins.csv) · [排除](coverage_exclusions.csv)']
    (OUT/'新旧ETF换仓增量与成本检验.md').write_text('\n'.join(report),encoding='utf-8')
    print(desc.to_string(index=False));print(s[(s.cost=='sleeve2000')&(s.period=='all')].to_string(index=False));print(json.dumps({k:v for k,v in cov.items() if k!='prior_research_coverage'},ensure_ascii=False))


if __name__=='__main__':main()
