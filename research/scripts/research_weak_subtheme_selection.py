"""Within-industry ETF theme selection, separating opportunity oracles from prior signals."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'research/results/research_weak_industry_participation_results'
OUT=ROOT/'research/results/research_weak_subtheme_selection_results'


def summarize(d,keys,columns):
    rows=[]
    for key,g in d.groupby(keys):
        key=key if isinstance(key,tuple) else (key,)
        row=dict(zip(keys,key));row['dates']=len(g)
        for c in columns:
            row[c]=g[c].mean()
            lo,hi=block_interval(g,c);row[c+'_low']=lo;row[c+'_high']=hi
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(question='Within industries with expanding participation, can prior price leaders identify profitable ETF subthemes?',
        source='Same full1283 domestic ETF directory, same139 mapped index groups and historical industry proxy; source eligibility unchanged',
        signal='Within each industry choose largest prior20 return, ties prior liquidity then code. No future label in ranking; no parameter grid',
        contexts='All industry-dates; positive20 industries; original positive20 and highDelta20 context membership frozen before subtheme selection',
        controls='Same industry-date entire index-group mean; singleton industries give no selection choice; multi-index-only separately reported',
        outcomes='Next1/4 natural weeks first open to last close, original representative retained; all asof group labels must be present for common diagnostic',
        inference='Each date equal weight across industries; half-year2000block intervals, overlapping fourweek labels, exploratory not newOOS',
        oracle='Best future ETF and fraction positive are ex-post opportunity diagnostics, never buy candidates',
        no_live_change=True,not_cash_backtest=True,no_new_OOS=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    z=pd.read_parquet(SOURCE/'broad_ETF_proxy_panel.parquet')
    good=z[z.finite_features&z.breadth20.notna()].copy()
    parent=pd.read_parquet(SOURCE/'industry_date_panel.parquet');parent=parent[parent.scope.eq('dynamic')].copy()
    assert not good.duplicated(['signal','key']).any()
    contexts=[]
    for signal,g in parent.groupby('signal'):
        positive=g.past20.gt(0);median=g.loc[positive,'breadth20_change'].median()
        high=positive&g.breadth20_change.gt(median)
        valid_split=high.sum()>=3 and (positive&~high).sum()>=3
        # Keep exactly the prior study's high/low context, not recomputed after theme selection.
        for q in g.itertuples():contexts.append(dict(signal=signal,industry=q.industry,
            positive20=q.past20>0,expansion_high=(q.past20>0 and q.breadth20_change>median),valid_split=valid_split))
    context=pd.DataFrame(contexts)
    rows=[];exclusions=[]
    for (signal,industry),g in good.groupby(['signal','industry']):
        ordered=g.sort_values(['past20','liquidity','code'],ascending=[False,False,True]);chosen=ordered.iloc[0]
        for h in [1,4]:
            col=f'return_{h}';valid=g[col].notna().all()
            exclusions.append(dict(signal=signal,industry=industry,horizon=h,groups=len(g),missing_labels=int(g[col].isna().sum()),valid=valid))
            if not valid:continue
            base=g[col].mean();value=float(chosen[col]);best=g[col].max();n=len(g)
            # Exact future best key, with deterministic code tie break; never a signal.
            bestrow=g.sort_values([col,'code'],ascending=[False,True]).iloc[0]
            rows.append(dict(signal=signal,industry=industry,horizon=h,groups=n,
                baseline=base,selected=value,selection_increment=value-base,
                baseline_positive=g[col].gt(0).mean(),selected_positive=float(value>0),
                positive_increment=float(value>0)-g[col].gt(0).mean(),
                any_positive=float(g[col].gt(0).any()),oracle=best,oracle_gap=best-base,
                best_hit=float(chosen.key==bestrow.key),best_random=1/n,
                selected_code=chosen.code,selected_key=chosen.key,prior20=float(chosen.past20),
                selected_vol20=float(chosen.vol20),baseline_vol20=float(g.vol20.mean()),
                market_future4=g.market_future4.iloc[0]))
    r=pd.DataFrame(rows).merge(context,on=['signal','industry'],how='left',validate='many_to_one')
    r.to_parquet(OUT/'industry_selection_details.parquet',index=False)
    pd.DataFrame(exclusions).to_csv(OUT/'label_coverage.csv',index=False)
    # Verify identical parent means, including all missing-label rules.
    check=r.merge(parent[['signal','industry','return_1','return_4']],on=['signal','industry'],how='left',validate='many_to_one')
    expected=np.where(check.horizon.eq(1),check.return_1,check.return_4)
    assert np.allclose(check.baseline,expected,equal_nan=False)
    date_rows=[];full_context_dates={}
    for (signal,h),g in r.groupby(['signal','horizon']):
        # A context with a missing whole industry remains incomplete, just like parent test.
        original=parent[parent.signal.eq(signal)]
        orig_positive=original[original.past20.gt(0)]
        context_complete=orig_positive[f'return_{h}'].notna().all()
        full_context_dates[(signal,h)]=context_complete
        for scope,mask in [('all_industries',np.ones(len(g),dtype=bool)),
            ('positive20',g.positive20),('positive20_expansion_high',g.positive20&g.expansion_high&g.valid_split),
            ('positive20_expansion_low',g.positive20&~g.expansion_high&g.valid_split)]:
            if scope.startswith('positive20_expansion') and not context_complete:continue
            for universe in ['all','multiple_themes']:
                a=g[mask];a=a[a.groups.ge(2)] if universe=='multiple_themes' else a
                if a.empty:continue
                row=dict(signal=signal,horizon=h,scope=scope,universe=universe,industries=len(a),groups=int(a.groups.sum()))
                for col in ['baseline','selected','selection_increment','baseline_positive','selected_positive','positive_increment','any_positive','oracle','oracle_gap','best_hit','best_random']:
                    row[col]=a[col].mean()
                row['best_uplift']=row['best_hit']-row['best_random'];row['market_future4']=a.market_future4.iloc[0]
                date_rows.append(row)
    d=pd.DataFrame(date_rows);d.to_csv(OUT/'selection_dates.csv',index=False)
    sm=summarize(d,['scope','universe','horizon'],['baseline','selected','selection_increment','selected_positive','positive_increment','any_positive','oracle','best_uplift'])
    sm.to_csv(OUT/'summary.csv',index=False)
    yearly=d.assign(year=d.signal.dt.year).groupby(['scope','universe','horizon','year']).agg(dates=('signal','size'),baseline=('baseline','mean'),selected=('selected','mean'),increment=('selection_increment','mean'),positive=('selected_positive','mean')).reset_index()
    yearly.to_csv(OUT/'yearly.csv',index=False)
    # Confirm old high/low80-week sample and unchanged opportunity baseline.
    old=pd.read_csv(SOURCE/'positive_theme_pairs.csv',parse_dates=['signal'])
    old=old[old.scope.eq('dynamic')&old.factor.eq('breadth20_change')]
    for h in [1,4]:
        a=d[d.scope.eq('positive20_expansion_high')&d.universe.eq('all')&d.horizon.eq(h)]
        b=old[old.horizon.eq(h)]
        assert set(a.signal)==set(b.signal)
        merged=a.merge(b[['signal','high']],on='signal',validate='one_to_one')
        assert np.allclose(merged.baseline,merged.high)
    comparisons=[]
    main=d[d.scope.eq('positive20_expansion_high')&d.universe.eq('all')]
    for (h,down),g in main.groupby(['horizon',main.market_future4.lt(0)]):
        lo,hi=block_interval(g,'selection_increment')
        comparisons.append(dict(horizon=h,future4_index_down=bool(down),dates=len(g),baseline=g.baseline.mean(),
            selected=g.selected.mean(),increment=g.selection_increment.mean(),low=lo,high=hi,
            selected_positive=g.selected_positive.mean(),oracle=g.oracle.mean(),any_positive=g.any_positive.mean()))
    states=pd.DataFrame(comparisons);states.to_csv(OUT/'future_market_states.csv',index=False)
    # Decompose the old high-minus-low result using original per-side denominators.
    # Absence of singleton/multiple class contributes zero, not a zero ETF return.
    contribution=[]
    for (signal,h),g in r.groupby(['signal','horizon']):
        if not full_context_dates[(signal,h)] or not g.valid_split.all():continue
        a=g[g.positive20&g.expansion_high];b=g[g.positive20&~g.expansion_high]
        if min(len(a),len(b))<3:continue
        row=dict(signal=signal,horizon=h,total_difference=a.baseline.mean()-b.baseline.mean())
        for label,predicate in [('single',lambda x:x.groups.eq(1)),('multiple',lambda x:x.groups.ge(2))]:
            row[label+'_contribution']=a.loc[predicate(a),'baseline'].sum()/len(a)-b.loc[predicate(b),'baseline'].sum()/len(b)
            row[label+'_high_share']=predicate(a).mean();row[label+'_low_share']=predicate(b).mean()
        assert np.isclose(row['total_difference'],row['single_contribution']+row['multiple_contribution'])
        contribution.append(row)
    contribution=pd.DataFrame(contribution);contribution.to_csv(OUT/'original_effect_contribution_dates.csv',index=False)
    contribution_summary=summarize(contribution,['horizon'],['total_difference','single_contribution','multiple_contribution','single_high_share','single_low_share'])
    contribution_summary.to_csv(OUT/'original_effect_contribution_summary.csv',index=False)
    # Oracle only: how much future opportunity does the as-of high-expansion filter retain?
    opportunity=[]
    for q in main[main.horizon.eq(4)].itertuples():
        g=good[good.signal.eq(q.signal)].merge(context,on=['signal','industry'],how='left',validate='many_to_one')
        known=g[g.return_4.notna()];allowed=known[known.positive20&known.expansion_high]
        if allowed.empty:continue
        best=known.sort_values(['return_4','code'],ascending=[False,True]).iloc[0]
        opportunity.append(dict(signal=q.signal,known_groups=len(known),filtered_groups=len(allowed),
            asof_filter_share=len(allowed)/len(known),best_all=known.return_4.max(),best_filtered=allowed.return_4.max(),
            best_retained=float(best.key in set(allowed.key)),positive_all=known.return_4.gt(0).mean(),
            positive_filtered=allowed.return_4.gt(0).mean(),future_market4=q.market_future4,
            best_key=best.key,best_industry=best.industry))
    opportunity=pd.DataFrame(opportunity);opportunity.to_csv(OUT/'opportunity_retention_oracle.csv',index=False)
    opportunity['best_retention_uplift']=opportunity.best_retained-opportunity.asof_filter_share
    opportunity['positive_fraction_uplift']=opportunity.positive_filtered-opportunity.positive_all
    opportunity.to_csv(OUT/'opportunity_retention_oracle.csv',index=False)
    opportunity_summary=summarize(opportunity.assign(scope='all'),['scope'],['asof_filter_share','best_retained','best_retention_uplift','best_all','best_filtered','positive_all','positive_filtered','positive_fraction_uplift'])
    opportunity_summary.to_csv(OUT/'opportunity_retention_summary.csv',index=False)
    leave=[]
    for h,g in main.groupby('horizon'):
        for year in sorted(g.signal.dt.year.unique()):
            a=g[g.signal.dt.year.ne(year)]
            leave.append(dict(horizon=h,omit_year=year,dates=len(a),increment=a.selection_increment.mean(),selected=a.selected.mean()))
    pd.DataFrame(leave).to_csv(OUT/'leave_year.csv',index=False)
    mapping=pd.read_csv(SOURCE/'ETF_theme_mapping.csv')
    good.groupby(good.signal.dt.year).agg(ETF=('code','nunique'),groups=('key','nunique'),industries=('industry','nunique'),dates=('signal','nunique')).to_csv(OUT/'coverage_yearly.csv')
    good.groupby('signal').agg(ETF=('code','nunique'),groups=('key','nunique'),industries=('industry','nunique')).to_csv(OUT/'coverage_dates.csv')
    coverage=dict(source_ETF=1283,actual_ETF=int(good.code.nunique()),index_groups=int(good.key.nunique()),industries=int(good.industry.nunique()),
        dates=int(good.signal.nunique()),first_signal=str(good.signal.min().date()),last_signal=str(good.signal.max().date()),
        label_end=str(good.exit_4.max().date()),single_theme_industry_dates=int(parent.index_groups.eq(1).sum()),
        multi_theme_industry_dates=int(parent.index_groups.ge(2).sum()),
        excluded_unmapped_groups=int(z.loc[z.industry.isna(),'key'].nunique()),
        excluded_mapped_missing_stock_rows=int((z.industry.notna()&z.breadth20.isna()).sum()),
        excluded_mapped_missing_price_rows=int((z.industry.notna()&~z.finite_features).sum()),
        new_data='Broader index reference and2019+historical index weights, not used in this price-selection result',no_new_OOS=True,no_live_change=True)
    data_root=ROOT/'data/etf_index_reference_20261120'
    new_data={}
    if (data_root/'weight_manifest.json').exists():
        new_data=json.loads((data_root/'weight_manifest.json').read_text(encoding='utf-8'))
        w=pd.read_parquet(data_root/'historical_index_weights.parquet')
        assert not w.duplicated(['index_code','con_code','trade_date']).any()
        assert np.isfinite(w.weight).all() and w.weight.gt(0).all()
        snapshots=w.groupby(['index_code','trade_date']).agg(stocks=('con_code','nunique'),weight_sum=('weight','sum')).reset_index()
        assert snapshots.weight_sum.between(98,102).all()
        snapshots['date']=pd.to_datetime(snapshots.trade_date)
        snapshots.to_csv(OUT/'new_index_weight_snapshot_audit.csv',index=False)
        gaps=[]
        for index,a in snapshots.groupby('index_code'):
            months=set(a.date.dt.to_period('M'));expected=set(pd.period_range(a.date.min(),a.date.max(),freq='M'))
            gaps.append(dict(index=index,snapshots=len(a),first=str(a.date.min().date()),last=str(a.date.max().date()),
                missing_months_inside_observed_history=len(expected-months),
                missing_months=';'.join(map(str,sorted(expected-months)))))
        pd.DataFrame(gaps).to_csv(OUT/'new_index_weight_month_coverage.csv',index=False)
        new_data['snapshots']=len(snapshots);new_data['first_snapshot']=str(snapshots.date.min().date());new_data['last_snapshot']=str(snapshots.date.max().date())
        new_data['indexes_with_internal_month_gaps']=sum(r['missing_months_inside_observed_history']>0 for r in gaps)
        hk=w[w.con_code.str.endswith('.HK')]
        cross=hk.groupby('index_code').agg(HK_records=('con_code','size'),HK_stocks=('con_code','nunique')).reset_index()
        refs=pd.read_csv(data_root/'weight_download_universe.csv')
        cross=cross.merge(refs[['key','index_codes']],left_on='index_code',right_on='index_codes',how='left',validate='one_to_one')
        cross.to_csv(OUT/'cross_market_index_audit.csv',index=False,encoding='utf-8-sig')
        new_data['indexes_with_HK_constituents']=len(cross);new_data['HK_constituent_stocks']=int(hk.con_code.nunique())
        # This is a fixed-context sensitivity audit, not a newly fitted entry filter.
        # AH is explicit in the benchmark name; do not use future holdings to create a live filter.
        known_mixed=set(cross.loc[cross.key.str.contains('AH',case=False,na=False),'key'])
        sensitivity=[]
        for (signal,h),oldgroup in main.groupby(['signal','horizon']):
            current=[]
            for industry,g in good[good.signal.eq(signal)&~good.key.isin(known_mixed)].groupby('industry'):
                ctx=context[context.signal.eq(signal)&context.industry.eq(industry)].iloc[0]
                if not (ctx.positive20 and ctx.expansion_high and ctx.valid_split):continue
                col=f'return_{h}'
                if not g[col].notna().all():continue
                chosen=g.sort_values(['past20','liquidity','code'],ascending=[False,False,True]).iloc[0]
                current.append((g[col].mean(),chosen[col]))
            if len(current)!=int(oldgroup.industries.iloc[0]):continue
            a=np.array(current)
            sensitivity.append(dict(signal=signal,horizon=h,baseline=a[:,0].mean(),selected=a[:,1].mean(),increment=(a[:,1]-a[:,0]).mean()))
        sensitivity=pd.DataFrame(sensitivity);sensitivity.to_csv(OUT/'exclude_explicit_AH_fixed_context_dates.csv',index=False)
        sensitivity_summary=summarize(sensitivity,['horizon'],['baseline','selected','increment'])
        sensitivity_summary.to_csv(OUT/'exclude_explicit_AH_fixed_context_summary.csv',index=False)
        new_data['known_mixed_keys']=sorted(known_mixed)
        new_data['not_used_in_current_historical_selection_result']=True
        (OUT/'new_data_audit.json').write_text(json.dumps(new_data,ensure_ascii=False,indent=2),encoding='utf-8')
        coverage['new_weights']=new_data
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2),encoding='utf-8')
    (OUT/'checks.json').write_text(json.dumps(dict(parent_industry_means_reproduced=True,
        original_high_expansion_context_dates_and_returns_reproduced=True,
        selection_before_label_filter=True,no_missing_label_replacement=True,one_industry_vote_per_date=True,
        new_weight_snapshot_keys_and_weight_sums_checked=bool(new_data),
        best_future_never_used_as_signal=True,no_live_change=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    focus=sm[sm.universe.eq('all')&sm.scope.isin(['positive20_expansion_high','positive20_expansion_low'])]
    for h,shift in [(1,-.1),(4,.1)]:
        t=focus[focus.horizon.eq(h)].set_index('scope').reindex(['positive20_expansion_high','positive20_expansion_low'])
        axs[0].errorbar(np.arange(2)+shift,t.selection_increment*100,
            yerr=[(t.selection_increment-t.selection_increment_low)*100,(t.selection_increment_high-t.selection_increment)*100],fmt='o',capsize=4,label=f'随后{h}周')
    axs[0].set_xticks([0,1],['参与面扩张较多','参与面扩张较少']);axs[0].set_ylabel('选行业内20日领涨ETF的增量（百分点）');axs[0].legend();axs[0].axhline(0,color='gray',lw=.8)
    t=yearly[yearly.scope.eq('positive20_expansion_high')&yearly.universe.eq('all')&yearly.horizon.eq(4)]
    axs[1].plot(t.year,t.baseline*100,marker='o',label='行业全部主题平均');axs[1].plot(t.year,t.selected*100,marker='o',label='事前选20日领涨主题')
    axs[1].set_ylabel('每年条件周的四周平均毛收益（%）');axs[1].legend(fontsize=8);axs[1].axhline(0,color='gray',lw=.8)
    axs[0].set_title('行业方向较好，追内部领涨者有帮助吗？');axs[1].set_title('扩张较多组｜2020仅1次观察')
    fig.suptitle('弱市细分ETF选择｜历史代理诊断，非净账户回测');fig.savefig(OUT/'subtheme_selection.png',dpi=160);plt.close(fig)
    columns=['scope','universe','horizon','dates','baseline','selected','selection_increment','selection_increment_low','selection_increment_high','selected_positive','any_positive','oracle']
    report=['# 弱市行业内部的细分ETF选择','',
        '固定上一轮行业参与面及候选资格，检验行业内部过去20日涨幅领先的ETF指数主题能否把相对抗跌变成上涨机会。事前只选最大过去20日收益，同值按过去流动性、代码排序；没有事后挑赢家。','',
        '## 主要发现','',
        '参与面扩张较多的正涨幅行业中，80个条件周的行业主题平均随后四周毛收益为+0.59%，事前每个行业只选过去20日最强主题为+0.74%，增量仅+0.15个百分点，半年分块95%探索区间约-0.15至+0.46个百分点，不能确认稳定改善。只看当时确有多个主题的行业，增量仍不确定。一周结果偏负。','',
        '2026这13个条件周，行业均值-1.26%，选择内部20日最强主题后为-1.82%；2022也仍约-1.89%。未来四周大盘继续下跌49周时，行业均值-1.15%，所选主题-1.12%，基本没有改变亏损性质。高扩张组所选ETF四周上涨比例约47.8%，不是稳定胜率或账户胜率。','',
        '参与面过滤仍有缩小机会范围的信息：在这80周的已知收益主题中，事前筛出的正涨幅高扩张行业平均只占约19.8%的指数主题，却保留37.5%的事后全池第一名；池内上涨比例约45.3%，全池约42.3%。但它不能告诉我们当时到底哪只会成为赢家；前述事前追强规则没有稳定识别到它们。最大收益比较是事后上界，较大的候选池天然更容易有极值，不能拿来承诺收益。','',
        '80周为满足原同周高低组至少各3行业的条件子样本，不是全部156个弱市周；极端弱市可能没有足够上涨行业，不能将本结论直接外推到那里。','',
        '原行业高低扩张四周差+0.91个百分点中，按原每侧行业总数作分母，多主题行业的直接贡献约+0.62、单主题约+0.28个百分点，严格相加复现旧结果；这不等于证明多主题或单主题行业更优，因为贡献混合了行业权重与构成。不能据ETF产品数量筛行业。','',
        '目前应把“筛行业”和“选行业里的细分ETF”分开研究；一级行业参与面有局部范围信息，但复制同一个行业参与面到创新药/医疗器械等不同主题无法描述它们各自的股票扩散。下一步用更广泛的精确历史指数成分检查主题自身参与面，保留价格追强失败结果，不新增未经验证的实盘叠加规则。','',
        '## 研究协议','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
        '## 同池结果','',sm[columns].to_markdown(index=False),'',
        'baseline为相同行业全部合格指数主题等权平均；selected为信号时20日领先主题的下一期收益；selection_increment为二者差。selected_positive为每周各行业所选ETF上涨比例的平均，不是账户胜率。any_positive和oracle分别是事后是否至少一只上涨及最好主题收益，仅说明机会空间，不能当买入能力。所有比例按行业每周等票再按日期平均，不让医药等ETF多的行业放大权重。','',
        'all保留只有一个主题的行业，这时选与不选完全相同；multiple_themes仅限当时至少两个不同指数文本组，另列以避免无选择行业稀释结果。指数文本不同不代表持仓独立，仍可能高度重叠。','',
        '## 大盘继续下跌时','',states.to_markdown(index=False),'',
        '按未来四周沪深300方向事后拆分，只为描述收益来源，不能提前选择这些日期；一周行也沿用同一四周环境标签。重点同时看相对增量和所选ETF的绝对收益，不把少跌等同盈利。','',
        '## 原参与面差异来自哪些行业观察','',contribution_summary.to_markdown(index=False),'',
        '按当期行业可用指数主题数分单主题/多主题，沿用原高低组总行业数作分母，两个贡献严格相加等于原高减低差。无该类型只表示该类型贡献为零，不把未知ETF收益填零。贡献还混合行业构成、组内收益及权重差，不能由此推出ETF少的行业更好，也不按产品数量改入池规则。','',
        '## 过滤后保留多少机会','',opportunity_summary.to_markdown(index=False),'',
        '只在原80个四周条件周，比较有标签的全部映射主题与事前正涨幅高扩张行业中的主题。best_retained是事后全池最好主题是否在当时过滤池内；asof_filter_share为过滤池占比，用于理解池子变小天然会漏赢家。best_all和best_filtered都属于不可事前取得的上界，较大池天然容易有更大最大值，不代表可赚到；不使用这些赢家回填。已知标签组与缺失标签另列，结论不涵盖未映射的252组。','',
        '## 逐年结果','',yearly[yearly.scope.eq('positive20_expansion_high')&yearly.universe.eq('all')].to_markdown(index=False),'',
        '这是各年符合条件周的下一期平均毛收益，不是各年全年账户收益，四周标签重叠；2020只有1个条件周，不可推广。剔除年份结果随附，所有旧历史被重复使用，不是新增样本外。','',
        '## 覆盖与时点','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '从1283境内股票ETF历史目录出发，沿用事前流动性指数文本代表。行业成员为历史申万一级代理，信号前40日冻结；它不等于ETF真实成分，当前目录及历史行业区间仍有修订/更名限制。宽基、多行业和无明确行业映射者不硬匹配，排除原因继承前轮审计。','',
        '信号为周末收盘，交易标签从下周首个交易日开盘到第1/4个自然周末收盘；选出的代表始终不换成未来代表。先决定领先主题，再检查全行业未来标签完整性；缺失保留记录，不补入其他主题。已逐项复现上一轮80个四周高扩张日期及行业平均收益。','',
        '## 新增精确指数权重数据','', '```json',json.dumps(new_data,ensure_ascii=False,indent=2),'```','',
        '新增数据来自全部139个已映射主题中按全名能唯一匹配的128个指数，没有按回测收益选下载对象。其余6个代码歧义、5个未匹配保留，未猜测补入。请求2019-01-01至2026-11-13，各指数实际覆盖不同；不能将2019或2020尚无产品/成分的指数回填到当时。','',
        '成分审计发现原池“中证银行AH价格优选指数”含港股成分，说明原文字筛选未完全排除混合市场暴露。其余已下载成分按交易所记录分层；3778只成分证券包含15只港股，并非全部是A股。下表固定原行业条件，只从行业候选中剔除名称明确AH且成分验证有港股的指数，再比较所选和基准，避免把改信号条件与去掉混合市场收益同时混在一起。未来纯A股成分检验将排除该混合指数；余11个未解决匹配者不宣称成分已审计。','',
        sensitivity_summary.to_markdown(index=False) if new_data else '精确成分数据尚不可用。','',
        '剔除已知AH主题并固定原行业条件后，四周追强增量约+0.17个百分点，区间约-0.13至+0.46个百分点，仍不能确认改善。该敏感性不等于已经重建纯A股全流程，主结果保留原池以便复现。980022.SZ的2023年4—9月缺口已逐月补查，接口六次均为空，保留缺失，不将最近快照无限前填。','',
        '下载保存原始分段响应，观测到服务端7000行截断，按4000行以下递归分段；已检查指数、日期、唯一键、正权重和每快照权重和。内部缺月另存，不前向填充成完整历史。权重为月度快照，数据定义见[Tushare官方指数成分说明](https://tushare.pro/document/2?doc_id=96)。','',
        '这些是指数成分权重，仍非ETF每日真实持仓，也没有原始发布日期版本。下一步采用明确的快照滞后、年龄及报价覆盖要求；本轮价格排序结果尚未使用新权重，不把新下载量等同于策略通过验证。当前目录用于身份匹配，不作为历史时点可投资资格。','',
        '该研究为机制与排序诊断，未扣佣金、滑点或整手约束，不虚构年化/夏普/Alpha/Beta/最大回撤等账户指标。实盘S001和每日看板不变。','',
        '![细分主题选择](subtheme_selection.png)','',
        '[逐年](yearly.csv) · [逐周](selection_dates.csv) · [每个行业所选主题及收益](industry_selection_details.parquet) · [覆盖](coverage_dates.csv) · [缺标签](label_coverage.csv)']
    (OUT/'弱市行业内部细分ETF选择研究.md').write_text('\n'.join(report),encoding='utf-8')
    print('SUMMARY\n',sm[columns].to_string(index=False));print('MARKET STATES\n',states.to_string(index=False));print('COVERAGE',coverage)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
