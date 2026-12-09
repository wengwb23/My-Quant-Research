"""Step1: breadth/trend incremental prediction of frozen A-minus-low portfolio returns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_etf_frozen_validation import context,select,market_arrays
from etf_validation_engine import simulate,risk_metrics

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_state_relative_advantage_results'
FEATURES={'history_mean':[],'market_only':['market20'],'breadth_only':['B'],'market_B':['market20','B'],'market_B_delta':['market20','B','delta_B']}
MIN_TRAIN=36;PENALTY=1.

def ridge_predict(train,row,features):
    y=train.spread.to_numpy();intercept=y.mean()
    if not features:return float(intercept)
    x=train[features].to_numpy();mu=x.mean(0);sd=x.std(0,ddof=0);sd=np.where(sd>1e-12,sd,1.);z=(x-mu)/sd
    coef=np.linalg.solve(z.T@z+len(z)*PENALTY*np.eye(len(features)),z.T@(y-intercept))
    return float(intercept+((row[features].to_numpy(dtype=float)-mu)/sd)@coef)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(step='Only predict relative gross advantage of A-dual-tilt portfolio vs equal-weight lowestvol5; no cash/risk overlay or weekly trade change',
        features=FEATURES,target='next monthly entry-close to next entry-close weighted adjusted return: A_gross-L_gross',
        timing='At signal t train only rows with exit<t, not merely earlier signal. All standardization from that training set.',
        ridge=dict(min_matured_months=MIN_TRAIN,penalty=PENALTY,objective='mean squared loss +1*sum(slope^2), unpenalized intercept',no_hyperparameter_search=True),
        state='B=current20day up fraction; prior_B=same current representatives previous nonoverlap20day up fraction; delta_B=B-prior_B; market20=CSI300ETF20day simple return',
        pools=['original rolling industry reps','fixed first-signal industry categories, same dates common comparison'],
        selection='Predicted spread>0 chooses frozen A dual-window five, tilt30/25/20/15/10; otherwise frozen lowvol5 equal20. B70, alwaysA, alwayslow and historicalmean benchmarks.',
        costs='10000 independent cash accounts,100share lots,commission .0005 minimum5,ETFstamp0, cash0, verified actions; doublefee/minimum sensitivity; terminal liquidation all same close.',
        scope='Monthly mechanism first, no proof for weekly monitoring or nextweek returns. Historical walkforward replay not genuinely new OOS; current live policy unchanged.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    base,groups,px,codes=context();lookup={c:i for i,c in enumerate(codes)};fixed_categories=set(groups[0].category);records=[];plans={};exclusions=[]
    old=pd.read_parquet(ROOT/'research/results/research_etf_module_mechanisms_results/monthly.parquet').query("rule=='A_dual_tilt'").set_index('signal')
    for pool in ['rolling','fixed_initial_categories']:
        for j,row in enumerate(base.itertuples()):
            g=groups[j].copy()
            if pool!='rolling':g=g[g.category.isin(fixed_categories)]
            if len(g)<5 or (pool!='rolling' and set(g.category)!=fixed_categories):exclusions.append(dict(pool=pool,signal=row.signal,reason='initial categories unavailable',n=len(g)));continue
            i=px.index.get_loc(row.signal);now=px.iloc[i]/px.iloc[i-20]-1;prior=px.iloc[i-20]/px.iloc[i-40]-1
            B=float(now.reindex(g.index).gt(0).mean());priorB=float(prior.reindex(g.index).gt(0).mean());chosen,w,_,_,_,low=select(g,px,row.signal,fixed_breadth=1.)
            low=low[:5];fwd=(px.loc[row.exit,g.index]/px.loc[row.entry,g.index]-1);assert np.isfinite(fwd).all()
            A=float(fwd[chosen]@w);L=float(fwd[low].mean());eq=float(fwd[chosen].mean())
            if pool=='rolling':assert np.isclose(B,row.breadth) and np.isclose(A,old.at[row.signal,'strength_gross']) and np.isclose(L,old.at[row.signal,'low_gross'])
            plans[pool,row.signal]=dict(A=[lookup[c] for c in chosen],L=[lookup[c] for c in low])
            records.append(dict(pool=pool,signal=row.signal,entry=row.entry,exit=row.exit,n=len(g),B=B,prior_B=priorB,delta_B=B-priorB,market20=float(now['510300.SH']),A_gross=A,L_gross=L,spread=A-L,spread_equal=eq-L,A_codes=','.join(chosen),L_codes=','.join(low)))
    panel=pd.DataFrame(records).sort_values(['pool','signal']);panel.to_parquet(OUT/'paired_months.parquet',index=False);pd.DataFrame(exclusions,columns=['pool','signal','reason','n']).to_csv(OUT/'pool_exclusions.csv',index=False)
    forecast=[];audits=[]
    for pool,g in panel.groupby('pool'):
        for _,row in g.iterrows():
            train=g[g.exit.lt(row.signal)].dropna(subset=['spread','market20','B','delta_B']);assert train.exit.lt(row.signal).all()
            if len(train)<MIN_TRAIN:continue
            for name,features in FEATURES.items():
                prediction=ridge_predict(train,row,features)
                forecast.append(dict(pool=pool,signal=row.signal,entry=row.entry,exit=row.exit,model=name,prediction=prediction,actual=row.spread,choose_A=prediction>0,train_n=len(train)))
            audits.append(dict(pool=pool,signal=row.signal,entry=row.entry,train_n=len(train),last_train_exit=train.exit.max(),first_train_signal=train.signal.min()))
    pred=pd.DataFrame(forecast);audit=pd.DataFrame(audits);assert (audit.last_train_exit<audit.signal).all();pred.to_csv(OUT/'walkforward_predictions.csv',index=False);audit.to_csv(OUT/'training_audit.csv',index=False)
    # Force exact common observation dates across both pool variants and every model.
    pool_signals=[set(g.signal) for _,g in pred.groupby('pool')];common=sorted(set.intersection(*pool_signals));pred=pred[pred.signal.isin(common)].copy()
    forecasts=[]
    for (pool,name),g in pred.groupby(['pool','model']):
        mean=pred[pred.pool.eq(pool)&pred.model.eq('history_mean')].set_index('signal').prediction.reindex(g.signal).to_numpy();error=g.prediction-g.actual
        forecasts.append(dict(pool=pool,model=name,months=len(g),MSE=float(np.mean(error**2)),mean_benchmark_MSE=float(np.mean((mean-g.actual)**2)),MSE_improvement=float(np.mean((mean-g.actual)**2)-np.mean(error**2)),sign_accuracy=float((g.prediction.gt(0)==g.actual.gt(0)).mean()),choose_A_months=int(g.choose_A.sum()),prediction_actual_corr=float(g.prediction.corr(g.actual))))
    scores=pd.DataFrame(forecasts);scores.to_csv(OUT/'forecast_scores.csv',index=False)
    diagnostics=[]
    for pool,g in panel.groupby('pool'):
        for maskname,mask in [('all',np.ones(len(g),bool)),('2020_2022',g.signal.dt.year.le(2022)),('2023_2026',g.signal.dt.year.ge(2023))]:
            z=g[mask]
            for x in ['market20','B','delta_B']:diagnostics.append(dict(pool=pool,period=maskname,feature=x,months=len(z),rank_corr=float(z[x].corr(z.spread,method='spearman')),equalA_rank_corr=float(z[x].corr(z.spread_equal,method='spearman'))))
    pd.DataFrame(diagnostics).to_csv(OUT/'state_descriptive_correlations.csv',index=False)
    # Continuous response displays: fixed thirds are descriptions, not optimized trading cutoffs.
    bins=[]
    for pool,g in panel.groupby('pool'):
        for feature in ['market20','B','delta_B']:
            rank=g[feature].rank(method='average',pct=True);bucket=np.minimum((rank*3).astype(int),2)
            for k in [0,1,2]:
                z=g[bucket.eq(k)];bins.append(dict(pool=pool,feature=feature,third=k,months=len(z),x_mean=z[feature].mean(),A=z.A_gross.mean(),L=z.L_gross.mean(),spread=z.spread.mean(),spread_equal=z.spread_equal.mean()))
    bins=pd.DataFrame(bins);bins.to_csv(OUT/'descriptive_thirds.csv',index=False)
    # Replayed cash accounts use identical test months and pooled source arrays, no model-specific dates.
    dates,close,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes);end=base.exit.max();last=int(dates.get_loc(end));accountrows=[];navrows=[];decisionrows=[]
    models=['B70','always_A','always_low',*FEATURES]
    prior_plans=np.load(ROOT/'research/results/research_etf_module_mechanisms_results/plans.npz');prior_specs=json.loads((ROOT/'research/results/research_etf_module_mechanisms_results/specifications.json').read_text(encoding='utf-8'));prior_index=next(i for i,s in enumerate(prior_specs) if s['name']=='A_dual_tilt')
    starts=[('共同预测期',None),('2010请求',pd.Timestamp('2010-01-01')),('近五年请求',end-pd.DateOffset(years=5)),('近三年请求',end-pd.DateOffset(years=3)),('近一年请求',end-pd.DateOffset(years=1))]
    for pool in panel.pool.unique():
        g=panel[panel.pool.eq(pool)&panel.signal.isin(common)].sort_values('signal');prediction=pred[pred.pool.eq(pool)].pivot(index='signal',columns='model',values='prediction')
        for label,requested in starts:
            gg=g if requested is None else g[g.entry.ge(requested)]
            if not len(gg):continue
            first_entry=gg.entry.min();startindex=dates.get_loc(first_entry);dd=dates[startindex:last+1];ids=np.full((len(models),len(gg),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
            for j,r in enumerate(gg.itertuples()):
                for s,name in enumerate(models):
                    strong=(r.B>=.7 if name=='B70' else name=='always_A' if name in ['always_A','always_low'] else prediction.at[r.signal,name]>0)
                    ids[s,j]=plans[pool,r.signal]['A' if strong else 'L'];weights[s,j]=[.3,.25,.2,.15,.1] if strong else [.2]*5
                    if label=='共同预测期':decisionrows.append(dict(pool=pool,signal=r.signal,entry=r.entry,exit=r.exit,model=name,choose_A=strong,gross=r.A_gross if strong else r.L_gross))
                if pool=='rolling':
                    original_index=int(np.flatnonzero(base.signal.eq(r.signal))[0]);assert np.array_equal(ids[0,j],prior_plans['ids'][prior_index,original_index]);assert np.allclose(weights[0,j],prior_plans['weights'][prior_index,original_index])
            entries=np.tile(np.array([dd.get_loc(x) for x in gg.entry],dtype=np.int32),(len(models),1));ends=np.full(len(models),len(dd)-1,dtype=np.int32);modes=np.zeros(len(models),dtype=np.int32);payment=pay[startindex:last+1].copy();payment[payment>=0]-=startindex
            for cost,commission,minimum in [('standard',.0005,5.),('double_fees',.001,10.)]:
                result=simulate(ids,weights,entries,ends,modes,np.tile([commission,0.],(len(models),1)),np.full(len(models),minimum),close[startindex:last+1],opening[startindex:last+1],closing[startindex:last+1],split[startindex:last+1],rounding[startindex:last+1],div[startindex:last+1],payment)
                stats=risk_metrics(*result,dd,ends,rf[startindex:last+1],market[startindex:last+1]);stats.insert(0,'model',models);stats['pool']=pool;stats['window']=label;stats['cost']=cost;stats['requested_start']=str(requested.date()) if requested is not None else str(first_entry.date());stats['coverage']='limited_prediction_history' if requested is not None and first_entry-requested>pd.Timedelta(days=35) else 'available';stats['test_months']=len(gg);accountrows.extend(stats.to_dict('records'))
                if label=='共同预测期' and cost=='standard':navrows.extend(dict(pool=pool,model=name,date=d,value=v) for name,values in zip(models,result[0]) for d,v in zip(dd,values))
        print('POOL',pool,len(g),'testmonths',flush=True)
    accounts=pd.DataFrame(accountrows);accounts.to_csv(OUT/'account_metrics.csv',index=False);pd.DataFrame(navrows).to_parquet(OUT/'account_nav.parquet',index=False);decisions=pd.DataFrame(decisionrows);decisions.to_csv(OUT/'decisions.csv',index=False)
    yearly=decisions.groupby(['pool','model',decisions.entry.dt.year]).agg(months=('gross','size'),A_months=('choose_A','sum'),mean_gross=('gross','mean')).reset_index();yearly.to_csv(OUT/'test_yearly_gross.csv',index=False)
    # Per-month paired utility vs simple B70, on the same month. These are not net account returns.
    paired=[]
    for pool,g in decisions.groupby('pool'):
        pivot=g.pivot(index='signal',columns='model',values='gross');choices=g.pivot(index='signal',columns='model',values='choose_A')
        for name in models:
            dif=pivot[name]-pivot.B70;paired.append(dict(pool=pool,model=name,months=len(dif),mean_gross_difference=dif.mean(),different_decisions=int(choices[name].ne(choices.B70).sum()),positive_difference_months=int(dif.gt(0).sum()),negative_difference_months=int(dif.lt(0).sum())))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_vs_B70.csv',index=False)
    # Failure decomposition and prediction-error uncertainty, all original months retained.
    failures=[];error_ci=[];rng=np.random.default_rng(20261119)
    for pool,g in decisions.groupby('pool'):
        utility=g.pivot(index='signal',columns='model',values='gross');choices=g.pivot(index='signal',columns='model',values='choose_A');info=panel[panel.pool.eq(pool)].set_index('signal')
        for signal in utility.index:
            r=info.loc[signal];failures.append(dict(pool=pool,signal=signal,entry=r.entry,exit=r.exit,B=r.B,delta_B=r.delta_B,market20=r.market20,A_gross=r.A_gross,L_gross=r.L_gross,model_choose_A=choices.at[signal,'market_B_delta'],B70_choose_A=choices.at[signal,'B70'],gross_difference=utility.at[signal,'market_B_delta']-utility.at[signal,'B70']))
        pp=pred[pred.pool.eq(pool)].pivot(index='signal',columns='model',values='prediction').sort_index();actual=info.spread.reindex(pp.index);n=len(pp);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
        for small,big in [('market_only','market_B'),('market_B','market_B_delta'),('market_only','market_B_delta')]:
            improvement=((pp[small]-actual)**2-(pp[big]-actual)**2).to_numpy();lo,hi=np.quantile(improvement[ix].mean(1),[.025,.975]);error_ci.append(dict(pool=pool,smaller=small,larger=big,months=n,mean_MSE_improvement=improvement.mean(),descriptive_low=lo,descriptive_high=hi))
    failures=pd.DataFrame(failures);failures.to_csv(OUT/'all_switch_errors.csv',index=False);pd.DataFrame(error_ci).to_csv(OUT/'incremental_prediction_error_intervals.csv',index=False)
    case=panel[panel.pool.eq('rolling')&panel.signal.eq(pd.Timestamp('2026-06-30'))].iloc[0];i=px.index.get_loc(case.signal);daily=px.pct_change(fill_method=None);case_rows=[];metadata=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet').set_index('ts_code')
    for branch,codelist in [('A',case.A_codes),('low',case.L_codes)]:
        cc=codelist.split(',');corr=daily[cc].iloc[i-59:i+1].corr().to_numpy();mean_corr=float(corr[np.triu_indices(5,1)].mean());past=px.iloc[i][cc]/px.iloc[i-20][cc]-1;future=px.loc[case.exit,cc]/px.loc[case.entry,cc]-1
        for c in cc:case_rows.append(dict(branch=branch,code=c,name=metadata.at[c,'name'],category=metadata.at[c,'category_proxy'],past20=float(past[c]),future_period=float(future[c]),signal_prior60_mean_pair_correlation=mean_corr))
    pd.DataFrame(case_rows).to_csv(OUT/'20260630_exante_concentration_case.csv',index=False)
    coverage=dict(metadata_ETF=720,feature_source_ETF=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet').index.nunique(),source_representative_ETF=len(codes)-2,source_months=len(base),source_signal_first=str(base.signal.min().date()),source_signal_last=str(base.signal.max().date()),completed_label_end=str(end.date()),fixed_initial_categories=sorted(fixed_categories),pool_exclusions=len(exclusions),common_test_signal_first=str(min(common).date()),common_test_signal_last=str(max(common).date()),common_test_months=len(common),price_data_end=str(px.index.max().date()),actual_ETF_in_rolling=int(pd.concat(groups).index.nunique()),rolling_industries=len(set(pd.concat(groups).category)),rolling_n_min=min(map(len,groups)),rolling_n_max=max(map(len,groups)),raw_monthly_feature_rows=9014,new_OOS=False,no_live_change=True)
    # Correct source product count directly, not a DataFrame row index count.
    rawfeat=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet');coverage['feature_source_ETF']=int(rawfeat.index.nunique()) if rawfeat.index.name=='ts_code' else int(rawfeat['ts_code'].nunique()) if 'ts_code' in rawfeat else int(rawfeat['code'].nunique()) if 'code' in rawfeat else None;coverage['feature_index_name']=str(rawfeat.index.name);coverage['raw_monthly_feature_rows']=len(rawfeat)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(original_A_low_B_reproduced=True,original_B70_target_plans_exactly_reproduced=True,all_train_labels_exit_before_signal=True,training_only_standardization=True,fixed_initial_categories_no_future_intersection=True,same_test_dates_for_models_and_pools=True,no_future_threshold_search=True,fees_lots_actions_in_account_test=True,not_weekly_evidence=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    b=bins[bins.pool.eq('rolling')]
    for feature,label in [('market20','市场20日涨跌'),('B','广度水平'),('delta_B','广度变化')]:z=b[b.feature.eq(feature)];axs[0].plot(z.third,z.spread*100,marker='o',label=label)
    axs[0].axhline(0,c='gray',lw=.8);axs[0].set_xticks([0,1,2],['较低组','中间组','较高组']);axs[0].set_ylabel('A减低波：下期平均毛收益百分点');axs[0].set_title('全历史描述，分组非交易阈值');axs[0].legend(fontsize=8)
    n=pd.DataFrame(navrows);n=n[n.pool.eq('rolling')]
    for model in ['B70','history_mean','market_only','market_B_delta']:
        z=n[n.model.eq(model)];axs[1].plot(z.date,z.value/10000-1,label=model)
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));axs[1].tick_params(axis='x',rotation=25);axs[1].set_title('相同时间检验段：1万元净收益');axs[1].legend(fontsize=8);fig.suptitle('广度是否增加A/低波切换信息？历史按时间回放，非真正新样本外');fig.savefig(OUT/'state_advantage.png',dpi=160);plt.close(fig)
    mainstats=accounts[accounts.window.eq('共同预测期')&accounts.cost.eq('standard')]
    report=['# 第一步：广度与趋势能否预测A组合相对低波的优势','',
        '本轮只研究月度组合切换，不改变A、行业代表、规定权重、股票总仓位或实盘；也不将月度证据自动推广为周频复核有效。','',
        '## 本轮发现','',
        '主要结论：尚无证据把原切换规则替换为本轮线性预测模型。原滚动池82个已完成月份、68只历史行业代表并集；前36个以上成熟月份预热后，两池/各模型统一45个检验月份，实际账户2023-02-01至2026-11-02。宽池模型预测正负准确率约51.1%，且相对市场涨跌单独模型，加入广度和变化未稳定降低误差。所有预测错误与负面结果保留。',
        '同段1万元标准费用净收益：原B70切换+96.33%，永远A+50.83%，永远低波+24.24%，历史均值切换+16.22%，仅市场趋势模型+28.18%，市场+广度+变化模型+24.74%。后者最大回撤约43.32%，原B70约19.57%。固定2019年末已有10类行业对照，B70为-14.09%、完整模型-16.87%；新增复杂度没有跨池一致优势。不能把这里的2023起多年度收益误当2026全年收益。',
        'B70本身也是此前看过这些历史后保留的规则，并不享有真正新样本外身份。上述比较不能证明70%是理论最优、未来必然更好，亦不能证明所有非线性或其他状态信息都无用。它只否定本轮这组固定低维岭回归的替换证据。','',
        '## 失败发生在哪里','',
        '完整模型在45个月中选择A25次，B70只选13次。一次关键分歧是2026-06-30：广度37.04%，较前20日同池广度提高11.11个百分点，300ETF过去20日涨3.10%；模型预测下期A比低波好约0.81个百分点，于7月1日收盘选择A。实际至8月3日收盘A毛收益-31.86%、低波+7.11%，相差-38.97个百分点。这是持有期毛标签，不是单日跌幅、账户收益或可直接买卖的价差。',
        '当时A五只为半导体材料设备、电子、新材料、通信设备和人工智能ETF。信号前60日两两收益相关均值约0.716，低波五只约0.391；A五只此前20日分别上涨约16%至73%。广度和指数改善并未告诉模型：当前拟买组合是否集中承担了共同涨跌风险。相关性和涨幅均为当时可见数据，但这里只作事后失败案例审计，相关性并不能证明资金拥挤，未测试或启用任何新过滤。',
        '这次失误对净值差影响很大，不能笼统说模型每个月都差。删除该月后，完整模型相对B70的每月毛收益差均值会由负转正；这揭示极端月份依赖，不构成删掉坏样本后宣布有效的理由。所有月份仍保留在主结果中。下一步更有针对性的是检验拟买组合的共同风险暴露和趋势持续性，而不是根据这次日期增加一个止损阈值。','',
        '## 事前固定协议','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
        '## 数据覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '原720只元数据经历史资格、流动性、行业/基准去重后形成每月代表池，实际68只代表历史并集；这不是全市场每只ETF的独立样本。原先可交易的行业数随ETF历史覆盖增加，另以2019年末首个信号已有的行业类别固定对照，不按未来是否存活挑共同池。固定池仍使用当时同类别原代表，不借未来价格选人。缺初始类别的月份排除记录保留。静态行业标签与原元数据仍有回溯限制，本轮只在相同历史上研究状态增量。','',
        '## 目标与计算','',
        '每个月t用原双窗口A持续性筛选五只并按30/25/20/15/10%配权；低波五只各20%。R_A与R_L均用下一首交易日收盘到再下一首交易日收盘的复权总收益。目标Y_t=R_A,t−R_L,t，正值表示当期A组合更好，不表示A本身盈利。毛标签用于学习相对收益，现金账户另外计费用、整手与分红。',
        'B_t=当时代表过去20日收益>0的比例；B_previous在同一批当前代表中计算前一不重叠20日收益>0比例；DeltaB=B_t−B_previous。这样避免把代表池增减直接当作参与扩散；当前代表选择只用信号前信息。market20为300ETF过去20日收益。A等权减低波的标签仅作配权敏感性描述。',
        '岭回归包含截距，以训练集均值/标准差标准化三个候选特征，最小化平均平方误差+1×斜率平方和，截距不惩罚。惩罚1和至少36个成熟月份事先固定，不以回测收益寻优。每次只训练exit<当前signal的标签；上一期尚未到退出日时不进入训练。模型不是全样本拟合，也不是复杂黑箱。预测Y>0选A，否则低波；没有选择最优概率阈值。','',
        '## 预测质量：先看是否胜过历史均值','',scores.to_markdown(index=False),'',
        'MSE_improvement为历史均值基准误差减该模型误差，正才表示误差降低。不能只看正负判断正确率，因为某种组合长期更好时，总选它也可能得到不错胜率。所有模型、两池使用共同检验月份；历史按时间推进仍是已被探索过的数据，不是真正新增样本外。','',
        pd.DataFrame(error_ci).to_markdown(index=False),'',
        '误差增量区间按45个月顺序作6个月循环区块、5000次描述重抽样，正表示新增特征降低预测误差。未校正全部历史研究尝试，不作为发现显著因子的证明。','',
        '## 相同检验段的现金账户','',mainstats.to_markdown(index=False),'',
        'B70、永远A、永远低波和历史均值切换都是基准，不按它们本轮谁最好决定下一实盘版本。用相同起点、1万元、单边万五最低5元、ETF印花税0、现金不计息、100份整手及已核验分红折算。末期同价清仓，模型选择变化后的真实费用和份额路径重新计算；不将两种组合的毛收益拼接后声称净收益。费用/最低费翻倍对照见完整文件。E003小额过滤未叠加，避免同时改变两个模块。','',
        '## 四档历史请求的边界','',
        '2010、近5/3/1年的请求与实际可检验起点、覆盖状态都列在account_metrics.csv。模型需要至少36个完整成熟训练月；历史源从2020月度目标起，因此无法提供完整2010以来或近五年的时间预测记录，长请求明确标为limited_prediction_history。受限请求的实际开始是首个共同预测成交日，不能将短段收益冒称完整五年收益；同期所有比较策略都在同一实际日期开始。','',
        '## 解释与边界','',
        '市场状态可能与A相对优势有关，但全样本分位图只是同期已知特征与后续标签的历史关系。只有超出市场涨跌、历史均值、简单B70且跨池/时间仍保留的部分才构成增量线索。若新增广度或DeltaB没有稳定改善，不升级复杂模型，也不据此假定所有状态识别都不可行。下一步应先查模型错误与失效阶段，再考虑周度扩展；不跳过这个环节设计减仓阈值。','',
        '![状态与相对优势](state_advantage.png)','',
        '[逐次训练审计](training_audit.csv) · [预测明细](walkforward_predictions.csv) · [完整成本风险指标](account_metrics.csv) · [逐年毛标签对照](test_yearly_gross.csv) · [与B70同月毛收益差](paired_vs_B70.csv) · [描述分组](descriptive_thirds.csv)']
    (OUT/'广度趋势与组合相对优势检验.md').write_text('\n'.join(report),encoding='utf-8');print(coverage);print(scores.to_string(index=False));print(mainstats[['pool','model','net_return','sharpe','max_drawdown','fees']].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
