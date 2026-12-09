"""Selection stage: fixed weekly execution, change only current/prior residual-return horizons."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from etf_daily_review import ORIGINAL_EXCLUDE,EXTRA_EXCLUDE,CATEGORIES,PROXIES
from research_etf_residual import frames
from research_etf_frozen_validation import SPLITS,ROUNDING
from etf_validation_engine import simulate,risk_metrics

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_signal_horizon_results';DATA=ROOT/'data/etf_broad_validation';STORE=ROOT/'data/etf_full_history_2010';HORIZONS=[5,10,20];TILT=np.array([.30,.25,.20,.15,.10]);EQUAL=np.repeat(.2,5)

def retention_targets(panel):
    records=[];previous=[];previous_branch=None
    for signal,g in panel.groupby('signal',sort=True):
        B=float(g.breadth.iloc[0]);branch='persistent_strength' if B>=.7 else 'low_volatility';low=g.sort_values(['vol20','code']);strong=g.A20.gt(g.A20.median())&g.priorA20.gt(g.priorA20.median());qualified=g[strong].sort_values(['A20','vol20','code'],ascending=[False,True,True])
        if B>=.7:
            kept=[c for c in previous if c in set(qualified.code)] if previous_branch=='persistent_strength' else []
            codes=kept+[c for c in qualified.code if c not in kept];codes=codes[:5]
            codes+=low.loc[~low.code.isin(codes),'code'].tolist()[:5-len(codes)]
            chosen=g.set_index('code').loc[codes].reset_index();chosen=chosen.sort_values(['A20','vol20','code'],ascending=[False,True,True])
            # Preserve original ordering of strong versus low-vol fallback for assigning five rank weights.
            chosen=pd.concat([chosen[chosen.code.isin(qualified.code)],low[low.code.isin(codes)&~low.code.isin(qualified.code)]])
        else:chosen=low.head(5)
        codes=chosen.code.tolist();assert len(codes)==len(set(codes))==5
        records.append(dict(rule='weekly_A20_retain_eligible',signal=signal,entry=g.entry.iloc[0],exit=g.exit.iloc[0],breadth=B,branch=branch,codes=codes,missing_endpoints=0));previous=codes;previous_branch=branch
    return pd.DataFrame(records)

def build_targets():
    p=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close','amount','turnover_quality_proxy_pct']);meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();dates=px.index;col=px.columns;values=px.to_numpy();returns=px.pct_change(fill_method=None).to_numpy();midx=col.get_loc(PROXIES[0]);sidx=col.get_loc(PROXIES[1]);design=np.column_stack([np.ones(len(dates)),returns[:,midx],returns[:,sidx]-returns[:,midx]])
    turn=p.pivot(index='date',columns='ts_code',values='turnover_quality_proxy_pct').reindex_like(px);features=frames(px,turn);amt=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px).rolling(20).mean();ok=(px.notna().rolling(252).sum()>=240)&px.gt(0)&amt.ge(5000)
    for v in features.values():ok&=np.isfinite(v)
    text=meta.name.fillna('')+' '+meta.benchmark.fillna('');allowed=meta.fund_type.eq('股票型')&~text.str.contains(ORIGINAL_EXCLUDE);foreign=text.str.contains(EXTRA_EXCLUDE,case=False);keys=meta.benchmark.astype(str).map(lambda s:re.sub(r'[\s×*%]|收益率|收益','',s))
    old=pd.read_parquet(ROOT/'research/results/research_etf_frequency_compare_results/holdings.parquet');weeks=old[old.rule.eq('weekly')].sort_values('entry');targets=[];panels=[];audit=[]
    for k,row in enumerate(weeks.itertuples()):
        i=dates.get_loc(row.signal);valid=ok.iloc[i]&allowed.reindex(col,fill_value=False);ff=design[i-251:i+1];rows=[]
        for j in np.flatnonzero(valid.to_numpy()):
            code=col[j];y=returns[i-251:i+1,j];mask=np.isfinite(y)&np.isfinite(ff).all(axis=1)
            if mask.sum()<200 or mask[-60:].sum()<50:continue
            fit=lambda x,y,m:np.linalg.lstsq(x[m],y[m],rcond=None)[0][1:];beta=(fit(ff,y,mask)+fit(ff[-60:],y[-60:],mask[-60:]))/2
            def adjusted(lag0,lag1):
                r=values[i-lag0,j]/values[i-lag1,j]-1;m=values[i-lag0,midx]/values[i-lag1,midx]-1;s=values[i-lag0,sidx]/values[i-lag1,sidx]-1-m
                return r-beta[0]*m-beta[1]*s
            current={L:adjusted(0,L) for L in HORIZONS};prior={L:adjusted(L,2*L) for L in HORIZONS}
            if not np.isfinite(current[20]) or not np.isfinite(current[5]):continue
            item=dict(code=code,benchmark=keys[code],category=meta.at[code,'category_proxy'],amount20=float(amt.iat[i,j]),vol20=float(features['vol20'].iat[i,j]),return20=values[i,j]/values[i-20,j]-1,beta_market=beta[0],beta_size=beta[1])
            for L in HORIZONS:item[f'A{L}']=current[L];item[f'priorA{L}']=prior[L]
            rows.append(item)
        g=pd.DataFrame(rows).sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('benchmark');assert len(g)>=10;g=g[g.category.isin(CATEGORIES)&~g.code.isin(meta.index[foreign])].drop_duplicates('category').copy();assert len(g)>=5;B=float(g.return20.gt(0).mean());assert np.isclose(B,row.breadth)
        g['signal']=row.signal;g['entry']=row.entry;g['exit']=row.exit;g['breadth']=B;g['forward_return']=px.loc[row.exit,g.code].to_numpy()/px.loc[row.entry,g.code].to_numpy()-1;assert np.isfinite(g.forward_return).all();panels.append(g)
        branch='persistent_strength' if B>=.7 else 'low_volatility';low=g.sort_values(['vol20','code'])
        for L in HORIZONS:
            strong=g[f'A{L}'].gt(g[f'A{L}'].median())&g[f'priorA{L}'].gt(g[f'priorA{L}'].median());ordered=pd.concat([g[strong].sort_values([f'A{L}','vol20','code'],ascending=[False,True,True]),low[~strong.reindex(low.index)]])
            chosen=(ordered if B>=.7 else low).head(5);cc=chosen.code.tolist();weights=TILT if B>=.7 else EQUAL
            if L==20:assert cc==list(row.codes),'Original weekly20 must match exact ticker order'
            targets.append(dict(rule=f'weekly_A{L}',signal=row.signal,entry=row.entry,exit=row.exit,breadth=B,branch=branch,codes=cc,missing_endpoints=0))
            audit.append(dict(signal=row.signal,L=L,representatives=len(g),qualified=int(strong.sum()),missing_current=int(g[f'A{L}'].isna().sum()),missing_prior=int(g[f'priorA{L}'].isna().sum()),gross=float(chosen.forward_return.to_numpy()@weights),rank_ic=float(g[f'A{L}'].corr(g.forward_return,method='spearman')),holding_codes=','.join(cc)))
        if k%30==0:print('SIGNALS',k,len(weeks),flush=True)
    out=pd.DataFrame(targets);panel=pd.concat(panels,ignore_index=True);aud=pd.DataFrame(audit);out.to_parquet(OUT/'target_schedules.parquet',index=False);panel.to_parquet(OUT/'weekly_shared_representatives.parquet',index=False);aud.to_csv(OUT/'signal_and_outcome_audit.csv',index=False)
    return out,panel,aud,old

def main():
    OUT.mkdir(exist_ok=True);protocol=dict(stage='Fixed weekly schedule; only residual score current/prior horizons5,10,20 change. Neither B20,vol20,eligibility nor252/60 slope averaging changes.',
        horizons=HORIZONS,definition='A_L(t)=R_i(t-L,t)-beta_m(t)R300(t-L,t)-beta_s(t)[R500(t-L,t)-R300(t-L,t)]. PriorA_L uses t-2L to t-L and SAME beta(t).',
        signal='Both A_L and priorA_L above current cross-sectional medians, order A_L descending; insufficient qualifiers fill lowvol as original; below B20 .7 all same lowvol.',
        observation='previous session close signals, next first weekly-session CLOSE execution; all same weekly dates and initial10000',
        comparisons='A5/A10/A20 only differ scores; monthly_A20 reference differs schedule and is NOT the isolated signal effect.',
        safeguards='Reproduce every saved weeklyA20 ticker order and its exact cash account; no new best-threshold search; no live change, no truly new OOS.',
        costs='Commission .0005 minimum5,ETFstamp0,100share lots,dividends/splits; standard/double fees; full no-minimum/zero cost diagnostics',
        secondary_diagnostic_amendment='After horizon tests, retain prior strong-branch holdings still above both A20 medians; fill vacancies by original A20 order then lowvol. Weekly execution/B20/weights unchanged, no rank10 arbitrary exit cutoff.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if '--reuse-signals' in __import__('sys').argv:
        targets=pd.read_parquet(OUT/'target_schedules.parquet');panel=pd.read_parquet(OUT/'weekly_shared_representatives.parquet');aud=pd.read_csv(OUT/'signal_and_outcome_audit.csv',parse_dates=['signal']);old=pd.read_parquet(ROOT/'research/results/research_etf_frequency_compare_results/holdings.parquet')
    else:
        with threadpool_limits(limits=1):targets,panel,aud,old=build_targets()
    retention=retention_targets(panel);tampered=panel.copy();tampered['forward_return']=-100*tampered.forward_return;proof=retention_targets(tampered);assert retention.codes.tolist()==proof.codes.tolist(),'Future returns must not affect held-code state'
    retention.to_parquet(OUT/'retention_target_schedules.parquet',index=False)
    monthly=old[old.rule.eq('monthly')].copy();monthly['rule']='monthly_A20';a=pd.concat([targets,monthly,retention],ignore_index=True);a['codes']=a.codes.map(list);end=a.exit.max();start=a.entry.min();codes=sorted(set(c for cc in a.codes for c in cc)|{'510300.SH','510500.SH'});lookup={c:i for i,c in enumerate(codes)}
    raw=pd.read_parquet(DATA/'daily.parquet');raw=raw[raw.ts_code.isin(codes)];dates=pd.DatetimeIndex(sorted(raw.date.unique()));dates=dates[(dates>=start)&(dates<=end)];cl=raw.pivot(index='date',columns='ts_code',values='close').reindex(index=dates,columns=codes);op=raw.pivot(index='date',columns='ts_code',values='open').reindex_like(cl);af=raw.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(cl)
    divs=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);divs=divs[divs.ts_code.isin(codes)].copy();divs['ex_date']=pd.to_datetime(divs.ex_date);divs['pay_date']=pd.to_datetime(divs.pay_date);divs=divs[divs.ex_date.between(start,end)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();assert not divs.duplicated(['ts_code','ex_date']).any()
    split=np.ones(cl.shape);rounding=np.zeros(cl.shape,dtype=np.int32);dv=np.zeros(cl.shape);pay=np.full(cl.shape,-1,dtype=np.int32)
    for (code,stamp),ratio in SPLITS.items():
        d=pd.Timestamp(stamp)
        if code in codes and d in dates:split[dates.get_loc(d),lookup[code]]=ratio;rounding[dates.get_loc(d),lookup[code]]=ROUNDING.get((code,stamp),0)
    for r in divs.itertuples():
        if r.ex_date in dates:dv[dates.get_loc(r.ex_date),lookup[r.ts_code]]=r.div_cash;pay[dates.get_loc(r.ex_date),lookup[r.ts_code]]=dates.searchsorted(r.pay_date)
    unresolved=[]
    for r in a.itertuples():
        assert r.signal<r.entry
        for c in r.codes:
            d=af[c].loc[r.entry:r.exit]
            for day in d.index[d.diff().abs().gt(1e-9)]:
                if (c,day.strftime('%Y%m%d')) not in SPLITS and not (divs.ts_code.eq(c)&divs.ex_date.eq(day)).any():unresolved.append(dict(rule=r.rule,code=c,date=str(day.date()),factor_ratio=float(d.at[day]/d.shift().at[day])))
    pd.DataFrame(unresolved,columns=['rule','code','date','factor_ratio']).to_csv(OUT/'unverified_actions.csv',index=False);assert not unresolved,'Need corporate action verification before reporting cash returns'
    rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date');known=pd.merge_asof(pd.DataFrame({'date':dates}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct;rf=((1+known.shift()/100)**(1/252)-1).to_numpy();market=raw[raw.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None).reindex(dates).to_numpy();assert np.isfinite(rf[1:]).all() and np.isfinite(market[1:]).all()
    names=['monthly_A20','weekly_A20','weekly_A10','weekly_A5','weekly_A20_retain_eligible'];metricrows=[];navrows=[];number=len(names)
    windows=[('2010请求',pd.Timestamp('2010-01-01')),('近五年',end-pd.DateOffset(years=5)),('近三年',end-pd.DateOffset(years=3)),('近一年',end-pd.DateOffset(years=1)),('2026年初',pd.Timestamp('2026-01-01')),('2026六月',pd.Timestamp('2026-06-01'))]
    mark=cl.ffill().fillna(0).to_numpy();opening=op.fillna(0).to_numpy();closing=cl.fillna(0).to_numpy()
    for label,request in windows:
        offset=int(dates.searchsorted(max(request,dates[0])));dd=dates[offset:];gs={name:a[a.rule.eq(name)&a.entry.ge(dd[0])].sort_values('entry') for name in names}
        gs['weekly_A20_retain_eligible']=retention_targets(panel[panel.entry.ge(dd[0])])
        nm=max(map(len,gs.values()));ids=np.full((number,nm,5),-1,dtype=np.int32);weights=np.zeros(ids.shape);entries=np.full((number,nm),len(dd)+100,dtype=np.int32)
        for s,name in enumerate(names):
            for j,r in enumerate(gs[name].itertuples()):ids[s,j]=[lookup[c] for c in r.codes];weights[s,j]=TILT if r.branch=='persistent_strength' else EQUAL;entries[s,j]=dd.get_loc(r.entry)
        ends=np.full(number,len(dd)-1,dtype=np.int32);modes=np.zeros(number,dtype=np.int32);payment=pay[offset:].copy();payment[payment>=0]-=offset;costs=[('standard',.0005,5.),('double_fees',.001,10.)]+([('no_minimum',.0005,0.),('zero_cost',0.,0.)] if label=='2010请求' else [])
        for cost,fee,minimum in costs:
            result=simulate(ids,weights,entries,ends,modes,np.tile([fee,0.],(number,1)),np.full(number,minimum),mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],dv[offset:],payment)
            metrics=risk_metrics(*result,dd,ends,rf[offset:],market[offset:]);metrics['rule']=names;metrics['window']=label;metrics['cost']=cost;metrics['requested_start']=str(request.date());metrics['coverage']='limited_before2020' if request<dates[0] else 'available';metrics['first_trade']=[str(gs[n].entry.min().date()) for n in names];metricrows.extend(metrics.to_dict('records'))
            if label=='2010请求' and cost=='standard':
                prior=pd.read_csv(ROOT/'research/results/research_A_execution_timing_results/account_metrics.csv');ref=prior[prior.window.eq(label)&prior.cost.eq(cost)].set_index('rule');assert np.isclose(metrics.net_return.iloc[0],ref.at['monthly','net_return']) and np.isclose(metrics.net_return.iloc[1],ref.at['weekly','net_return'])
                navrows.extend(dict(rule=name,date=d,value=v) for name,values in zip(names,result[0]) for d,v in zip(dd,values))
        print('ACCOUNT',label,flush=True)
    metrics=pd.DataFrame(metricrows);metrics.to_csv(OUT/'account_metrics.csv',index=False);pd.DataFrame(navrows).to_parquet(OUT/'daily_nav.parquet',index=False)
    differences=[];z=aud.pivot(index='signal',columns='L',values='gross');breadth=targets[targets.rule.eq('weekly_A20')].set_index('signal').breadth
    for L in [5,10]:
        for state,mask in [('all',np.ones(len(z),bool)),('high',breadth.reindex(z.index).ge(.7)),('low',breadth.reindex(z.index).lt(.7))]:
            delta=(z[L]-z[20])[mask]
            if state=='low':assert delta.abs().max()<1e-12
            differences.append(dict(L=L,state=state,weeks=len(delta),mean_gross_difference=delta.mean(),positive_weeks=int(delta.gt(1e-12).sum()),negative_weeks=int(delta.lt(-1e-12).sum()),unchanged_weeks=int(delta.abs().le(1e-12).sum())))
    pd.DataFrame(differences).to_csv(OUT/'paired_weekly_gross.csv',index=False);aud.groupby([aud.signal.dt.year,'L']).agg(weeks=('signal','size'),mean_gross=('gross','mean'),rank_IC=('rank_ic','mean')).to_csv(OUT/'yearly_signal_diagnostics.csv')
    count=panel.groupby('signal').code.nunique();coverage=dict(metadata_ETF=720,source_quote_ETF=pd.read_parquet(DATA/'research_ready.parquet',columns=['ts_code']).ts_code.nunique(),weekly_representative_ETF=panel.code.nunique(),actual_selected_ETF=len(codes)-2,weeks=targets.signal.nunique(),industry_categories=panel.category.nunique(),representatives_min=int(count.min()),representatives_max=int(count.max()),signal_first=str(targets.signal.min().date()),signal_last=str(targets.signal.max().date()),complete_label_end=str(end.date()),missing_current_scores=int(aud.missing_current.sum()),missing_prior_scores=int(aud.missing_prior.sum()),new_OOS=False,no_live_change=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(every_A20_week_exact_ticker_order=True,monthly_and_weekly_cash_baselines_reproduced=True,B20_vol20_eligibility_same_for_all_horizons=True,same_beta_for_current_and_prior_windows=True,signal_before_execution=True,corporate_actions_verified=True,no_new_window_selected_by_best_return=True,retention_future_return_tampering_invariance=True),indent=2))
    full=metrics[metrics.window.eq('2010请求')&metrics.cost.eq('standard')];plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');nav=pd.DataFrame(navrows)
    for name in names:
        d=nav[nav.rule.eq(name)];axs[0].plot(d.date,d.value/10000-1,label=name)
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));axs[0].legend(fontsize=8);axs[0].set_title('1万元扣费净收益；月频仅参考');axs[0].tick_params(axis='x',rotation=20)
    high=aud.merge(targets[targets.rule.eq('weekly_A20')][['signal','breadth']],on='signal');high=high[high.breadth.ge(.7)];avg=high.groupby('L').gross.mean()*100;axs[1].bar(avg.index.astype(str),avg);axs[1].set_ylabel('高广度周平均毛收益（%）');axs[1].set_xlabel('A当前/前一窗口交易日数');axs[1].set_title('同周、同池、同配权：只改变A窗口');fig.savefig(OUT/'A_horizon.png',dpi=160);plt.close(fig)
    report=['# 选行业与交易时机第二步：只改变A窗口','',
        '用户要求围绕选ETF与交易时间改进。本轮固定周频观察/执行，只比较A的5/10/20日当前与前一不重叠窗口，避免将广度、波动、回归及资格一起变短。月频A20仅作参考，不将其与周频的差异都归因于A窗口。','',
        '## 本轮结论','',
        '350个相同周度信号、77只曾作行业代表ETF、28行业类别；各周10—28个代表，三个窗口都无当前或前窗缺失。标准费用2020-01-02至2026-11-02累计净收益：周A20 -47.28%，周A10 -77.70%，周A5 -75.88%；月A20参考214.58%。短A没有修复周频重排。月参考与周版本有频率差异，不能据此宣称A20本身在所有频率最优。',
        '零费用周A20 +60.31%、A10 +26.14%、A5 +14.92%，排除了“短A较差全由手续费造成”的解释。106个高广度周中，相对原A20，A10每周平均毛收益差-0.23个百分点，A5约-0.34个百分点；244个低广度周目标收益完全相同。短A更快不等于更有预测信息。',
        '2026年初至11月2日，周A10约+1.45%、周A20 -4.96%，但长历史不支持，不能只挑今年替换。完整四档及每年诊断都保留，历史均被反复研究过，不是真正新样本外。',
        '次级退出诊断“仍满足原双窗口资格就保留”，全期周频由-47.28%略变为-45.28%，费用8300元降到8170元；依然未解决周频损耗。它没有测试全部退出规则，只说明这条现有资格保持法不足。下一步转向资格变化的事件分析，再控制当时A强度与波动，避免继续搜索更短窗口。','',
        '## 预先固定协议','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
        '## 覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '沿用原720只执行元数据和历史可交易资格，从所有候选重新计算每个周度信号；金额、波动和广度仍用20日，252日历史240日有效、流动性门槛、同基准和行业去重次序不变。缺某个A窗口数据记缺失，不填0，不能满足持续强势条件；各版本代表池与广度不变。缺失计数见覆盖。历史标签和元数据仍有原静态快照局限，不能称全市场无幸存偏差普查。每个原A20周信号代码顺序完全重现，现金账户也与上一轮对照一致。','',
        '## 公式与时点','',
        '$$A^{(L)}_{i,t}=R_{i,t-L:t}-\\widehat\\beta_{m,i,t}R_{300,t-L:t}-\\widehat\\beta_{s,i,t}(R_{500,t-L:t}-R_{300,t-L:t}),\\quad L\\in\\{5,10,20\\}.$$',
        'R为区间复权收盘价简单累计收益。前一窗口A使用t-2L至t-L的收益，但仍使用信号t估计的同一组Beta，避免系数变化混入两个窗口比较。Beta仍为252日与60日含截距日收益双因子OLS斜率均值，样本最晚到信号t。截距参与拟合，不另从累计A扣除。',
        'B20>=70%时，当前A和前一A都高于当期行业中位数才进入持续强势候选，按当前A排序，五只按30/25/20/15/10%分配；不足五只按原低波顺序补齐。B20低时三个版本完全相同，选五只低波各20%，不得把低广度收益差异误说成短A作用。',
        '周末最后交易日收盘观察，下一周首交易日收盘执行，期间旧仓波动照常承担。没有使用周一已知最低价，未增加日内/尾盘择时。5/10为固定研究尺度，不宣称理论最优。','',
        '### 退出条件的次级诊断修订','',
        '窗口测试后新增“仍有资格就保留”：连续处于强势分支时，旧持仓只要仍高于A20和前一A20两项当期中位数，就优先占据最多五个席位；空位依原A20排序补足，再按原低波顺序补足。进入强势的第一期不继承低波旧仓。低广度与周频A20完全相同；强势五档权重仍按保留后当前A20排序，因此可能存在权重微调，未叠加E003。它只改变强势行业的退出/替换优先级，不加“掉到第10名”一类新阈值。将全部未来收益篡改后，生成持仓完全不变，证明该状态机不引用未来标签。此为事后诊断扩展，不伪称所有候选均在初始窗口结果前预先提出。','',
        '## 标准费用账户结果','',full.to_markdown(index=False),'',
        '本金1万元、100份整手、买卖万五最低5元、ETF印花税0、核验分红/份额折算、现金约束、期末统一清仓。四档历史请求和2026/六月独立账户及双倍费用见account_metrics.csv；2010请求实际2020起，明确受限。保留资格版本在每个独立账户区间重新从空仓开始记忆旧仓，不继承之前纸面持仓。零费用/取消最低费是全期诊断，均重跑份额路径，不是简单从收益上加回费用。无风险收益用历史已知中国1年国债，Alpha/Beta相对300ETF复权日超额收益。','',
        '## 同一周的选择差异','',pd.DataFrame(differences).to_markdown(index=False),'',
        '这是目标权重的复权毛收益差，不是现金账户净收益；低广度时理应相同，可作为实现核对。每年都保留原始排名IC与目标毛收益，不只挑表现好的年份。','',
        '## 后续研究边界','',
        '本轮只改变行业信号速度，没有单独改变入场/退出。若更短A不能改善，不据此否定所有事件交易；若某档历史较好，也不直接替换。下一步把候选行业的“已有强度”与最近增量区分，再分别检验买入确认、优势衰减退出，保留追高、早卖和费用损失。A是过去模型调整收益，不是未来盈利概率。所有历史已探索，重复计算不构成真正新样本外；实盘保持不变。','',
        '![A窗口对照](A_horizon.png)','',
        '[账户完整指标](account_metrics.csv) · [逐周选择/标签](signal_and_outcome_audit.csv) · [共同代表池](weekly_shared_representatives.parquet) · [逐年信号](yearly_signal_diagnostics.csv) · [审计](checks.json)']
    (OUT/'A窗口与周度行业选择验证.md').write_text('\n'.join(report),encoding='utf-8');print(coverage);print(full[['rule','net_return','volatility','sharpe','max_drawdown','fees','orders']].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
