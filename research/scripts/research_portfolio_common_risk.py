"""Portfolio-risk audit and same-five covariance-based permutation of frozen five weights."""
from pathlib import Path
from itertools import permutations
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_etf_frozen_validation import context,select,market_arrays
from etf_validation_engine import simulate,risk_metrics

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_portfolio_common_risk_results'
RANK=np.array([.30,.25,.20,.15,.10]);PERM=np.array(list(permutations(RANK)));EQUAL=np.repeat(.2,5)

def risk_fields(cov,weights):
    var=float(weights@cov@weights);diagonal=float(np.sum(weights**2*np.diag(cov)));weighted=cov*np.outer(weights,weights);dimension=float(np.trace(weighted)**2/np.trace(weighted@weighted));std=np.sqrt(np.diag(cov));cor=cov/np.outer(std,std);rc=weights*(cov@weights)/var
    return dict(estimated_vol=np.sqrt(var*252),cross_fraction=(var-diagonal)/var,mean_correlation=float(cor[np.triu_indices(5,1)].mean()),effective_cov_dimension=dimension,max_risk_contribution=float(rc.max()))

def future_fields(px,entry,exit,chosen,weights):
    values=(px.loc[entry:exit,chosen]/px.loc[entry,chosen]).to_numpy()@weights;ret=values[1:]/values[:-1]-1
    complete=bool(np.isfinite(values).all())
    return dict(future_return=float(values[-1]-1),future_vol=float(np.std(ret,ddof=1)*np.sqrt(252)) if complete else np.nan,future_worst_day=float(ret.min()) if complete else np.nan,future_drawdown=float(np.min(values/np.maximum.accumulate(values)-1)) if complete else np.nan,future_risk_complete=complete)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(primary='Same five A-selected ETFs, same original five weight values; minimize estimated variance over120assignments. No new tickers/cash/shorting/correlation cutoff.',
        lookbacks=[60,120],primary_lookback=60,covariance='Sample covariance on joint complete prior daily adjusted returns ending signal, >=80%window; fixed completeness gate, no pairwise fill.',
        risk='variance=wTcovw; offdiagonal contribution not causal common-factor risk; eigen effective dimension descriptive, not independent economic factor count.',
        accounts='B70 risk variants only change strong branch; low branch still equal. Always-A variants separate diagnosis, not deployed hypothetical low-B trades.',
        weight_values=RANK.tolist(),no_return_tuned_parameters=True,no_live_change=True,fees='10000,commission .0005/minimum5,ETFstamp0; fee and minimum doubled sensitivity; cash0; lots100; verified actions; same terminal sale')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    base,groups,px,codes=context();lookup={c:i for i,c in enumerate(codes)};daily=px.pct_change(fill_method=None);rows=[];holdrows=[];plans={};excluded=[];valid=[]
    metadata=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet').set_index('ts_code')
    for j,r in enumerate(base.itertuples()):
        g=groups[j];chosen,w,_,_,_,low=select(g,px,r.signal,fixed_breadth=1.);low=low[:5];t=px.index.get_loc(r.signal);estimates={};okay=True
        for kind,cc in [('A',chosen),('low',low)]:
            for look in [60,120]:
                hist=daily[cc].iloc[t-look+1:t+1].dropna()
                if len(hist)<int(np.ceil(.8*look)):
                    excluded.append(dict(signal=r.signal,kind=kind,lookback=look,valid_days=len(hist)));okay=False;continue
                cov=hist.cov().to_numpy();assert np.linalg.eigvalsh(cov).min()>-1e-12;estimates[kind,look]=(cov,len(hist))
        if not okay:continue
        valid.append(j);plans[j]={}
        for kind,cc,weights in [('A',chosen,RANK),('low',low,EQUAL)]:
            cov,n=estimates[kind,60];rr=risk_fields(cov,weights);ff=future_fields(px,r.entry,r.exit,cc,weights)
            rows.append(dict(month=j,signal=r.signal,entry=r.entry,exit=r.exit,breadth=r.breadth,branch=kind,rule='original',valid_cov_days=n,**rr,**ff))
            if kind=='low':continue
            plans[j]['original']=(cc,weights)
            for k,c in enumerate(cc):holdrows.append(dict(month=j,signal=r.signal,rule='original',code=c,name=metadata.at[c,'name'],weight=float(weights[k])))
            for look in [60,120]:
                sigma,n=estimates[kind,look];variances=np.einsum('bi,ij,bj->b',PERM,sigma,PERM);idx=int(np.argmin(variances));new=PERM[idx].copy();assert new@sigma@new<=RANK@sigma@RANK+1e-12;assert np.allclose(np.sort(new),np.sort(RANK))
                name=f'cov{look}';plans[j][name]=(cc,new);rr=risk_fields(sigma,new);ff=future_fields(px,r.entry,r.exit,cc,new)
                rows.append(dict(month=j,signal=r.signal,entry=r.entry,exit=r.exit,breadth=r.breadth,branch=kind,rule=name,valid_cov_days=n,**rr,**ff))
                for k,c in enumerate(cc):holdrows.append(dict(month=j,signal=r.signal,rule=name,code=c,name=metadata.at[c,'name'],weight=float(new[k])))
            plans[j]['low']=(low,EQUAL)
    panel=pd.DataFrame(rows);panel.to_csv(OUT/'portfolio_risk_by_month.csv',index=False);pd.DataFrame(holdrows).to_csv(OUT/'same_five_weight_assignments.csv',index=False);pd.DataFrame(excluded,columns=['signal','kind','lookback','valid_days']).to_csv(OUT/'exclusions.csv',index=False)
    diagnostics=[]
    for (branch,rule),g in panel.groupby(['branch','rule']):
        for state,mask in [('all',np.ones(len(g),bool)),('B_high',g.breadth.ge(.7)),('B_low',g.breadth.lt(.7))]:
            z=g[mask];diagnostics.append(dict(branch=branch,rule=rule,state=state,months=len(z),future_risk_observations=int(z.future_risk_complete.sum()),estimated_vol=z.estimated_vol.mean(),future_vol=z.future_vol.mean(),mean_correlation=z.mean_correlation.mean(),cross_fraction=z.cross_fraction.mean(),effective_cov_dimension=z.effective_cov_dimension.mean(),max_risk_contribution=z.max_risk_contribution.mean(),future_return=z.future_return.mean(),worst_holding_return=z.future_return.min(),worst_day=z.future_worst_day.min()))
    diagnostics=pd.DataFrame(diagnostics);diagnostics.to_csv(OUT/'risk_diagnostic_summary.csv',index=False)
    # Paired future risk, never use the ex-ante objective's built-in improvement as proof.
    paired=[];rng=np.random.default_rng(20261120)
    orig=panel[panel.branch.eq('A')&panel.rule.eq('original')].set_index('month')
    for name in ['cov60','cov120']:
        new=panel[panel.rule.eq(name)].set_index('month');dif=new[['estimated_vol','future_vol','future_return','future_worst_day']]-orig[['estimated_vol','future_vol','future_return','future_worst_day']]
        for state,mask in [('all',np.ones(len(dif),bool)),('B_high',orig.breadth.ge(.7)),('B_low',orig.breadth.lt(.7))]:
            z=dif[mask];ix=((rng.integers(0,len(z),(5000,int(np.ceil(len(z)/6))))[:,:,None]+np.arange(6))%len(z)).reshape(5000,-1)[:,:len(z)]
            for metric in z:
                v=z[metric].to_numpy();lo,hi=np.quantile(np.nanmean(v[ix],axis=1),[.025,.975]);paired.append(dict(rule=name,state=state,metric=metric,months=len(z),observations=int(np.isfinite(v).sum()),mean_change=float(np.nanmean(v)),descriptive_low=float(lo),descriptive_high=float(hi)))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_risk_changes.csv',index=False)
    dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes);end=base.exit.max();last=dates.get_loc(end);names=['original_switch','cov60_switch','cov120_switch','original_always_A','cov60_always_A','cov120_always_A'];metricrows=[];navrows=[]
    windows=[('2010请求',pd.Timestamp('2010-01-01')),('近五年',end-pd.DateOffset(years=5)),('近三年',end-pd.DateOffset(years=3)),('近一年',end-pd.DateOffset(years=1)),('2026年初',pd.Timestamp('2026-01-01'))]
    for label,request in windows:
        selected=[j for j in valid if base.iloc[j].entry>=request];first=base.iloc[selected[0]].entry;offset=dates.get_loc(first);dd=dates[offset:last+1];ids=np.full((6,len(selected),5),-1,dtype=np.int32);ww=np.zeros(ids.shape)
        for jj,j in enumerate(selected):
            r=base.iloc[j]
            for s,name in enumerate(names):
                rule=name.split('_')[0];strong=name.endswith('always_A') or r.breadth>=.7;cc,w=plans[j][rule if strong else 'low'];ids[s,jj]=[lookup[c] for c in cc];ww[s,jj]=w
        entries=np.tile(np.array([dd.get_loc(base.iloc[j].entry) for j in selected],dtype=np.int32),(6,1));ends=np.full(6,len(dd)-1,dtype=np.int32);modes=np.zeros(6,dtype=np.int32);payment=pay[offset:last+1].copy();payment[payment>=0]-=offset
        for cost,fee,minimum in [('standard',.0005,5.),('double_fees',.001,10.)]:
            results=simulate(ids,ww,entries,ends,modes,np.tile([fee,0.],(6,1)),np.full(6,minimum),mark[offset:last+1],opening[offset:last+1],closing[offset:last+1],split[offset:last+1],rounding[offset:last+1],div[offset:last+1],payment)
            stats=risk_metrics(*results,dd,ends,rf[offset:last+1],market[offset:last+1]);stats['rule']=names;stats['window']=label;stats['cost']=cost;stats['requested_start']=str(request.date());stats['coverage']='limited_before_2020' if first-request>pd.Timedelta(days=35) else 'available';metricrows.extend(stats.to_dict('records'))
            if label=='2010请求' and cost=='standard':navrows.extend(dict(rule=name,date=d,value=v) for name,values in zip(names,results[0]) for d,v in zip(dd,values))
        print('ACCOUNT',label,flush=True)
    metrics=pd.DataFrame(metricrows);metrics.to_csv(OUT/'account_metrics.csv',index=False);pd.DataFrame(navrows).to_parquet(OUT/'daily_nav.parquet',index=False)
    if len(valid)==len(base):
        reference=pd.read_csv(ROOT/'research/results/research_etf_module_mechanisms_results/account_metrics.csv').query("name=='A_dual_tilt'").net_return.iloc[0];actual=metrics.query("window=='2010请求' and cost=='standard' and rule=='original_switch'").net_return.iloc[0];assert np.isclose(reference,actual,atol=1e-8)
    case=panel[panel.signal.eq(pd.Timestamp('2026-06-30'))];case.to_csv(OUT/'20260630_case.csv',index=False)
    coverage=dict(source_metadata_ETF=720,feature_source_ETF=260,historical_representatives=len(codes)-2,source_months=len(base),common_months=len(valid),excluded_checks=len(excluded),first_signal=str(base.iloc[valid[0]].signal.date()),last_signal=str(base.iloc[valid[-1]].signal.date()),complete_holding_end=str(end.date()),high_months=int(base.iloc[valid].breadth.ge(.7).sum()),no_live_change=True,no_new_OOS=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(same_five_each_candidate=True,same_original_weight_values=True,no_future_covariance=True,covariance_positive_semidefinite=True,exante_variance_nonincreasing_by_construction=True,same_common_dates=True,original_switch_account_reproduced=len(valid)==len(base),low_branch_remains_equal=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    sel=diagnostics[diagnostics.branch.eq('A')&diagnostics.state.eq('all')].set_index('rule').reindex(['original','cov60','cov120']);x=np.arange(3);axs[0].bar(x-.17,sel.estimated_vol*100,width=.34,label='信号时估计');axs[0].bar(x+.17,sel.future_vol*100,width=.34,label='随后实际');axs[0].set_xticks(x,['原配权','60日协方差','120日协方差']);axs[0].set_ylabel('平均年化波动率（%）');axs[0].set_title('同五只A组合，未必实际买入');axs[0].legend(fontsize=8)
    nv=pd.DataFrame(navrows)
    for name in ['original_switch','cov60_switch','cov120_switch']:
        z=nv[nv.rule.eq(name)];axs[1].plot(z.date,z.value/10000-1,label=name)
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));axs[1].set_title('原广度切换：仅强势分支改变配权');axs[1].legend(fontsize=8);axs[1].tick_params(axis='x',rotation=20);fig.suptitle('购买组合的共同风险：同ETF、同五档比例的最小改动');fig.savefig(OUT/'portfolio_risk.png',dpi=160);plt.close(fig)
    full=metrics[metrics.window.eq('2010请求')&metrics.cost.eq('standard')]
    report=['# 购买组合的共同风险：先测量，再验证配权','',
        '用户要求购买组合尽可能降低风险。本轮将目标具体化为：在相同ETF、相同权益总仓位和原五档比例下，检验重新分配权重能否减少随后实际组合风险，并报告收益代价。方差只度量风险的一面，不等于未来最大损失。原策略/看板不改。','',
        '## 本轮发现','',
        '同五只、同五档比例的60日协方差配权，确实降低了随后持有期波动，但代价明显。原广度切换策略2020-01-02至2026-11-02净收益214.58%、年波动21.03%、最大回撤23.53%；60日候选为117.09%、19.65%、24.12%，120日候选为106.16%、19.52%、23.60%。波动下降约1.4—1.5个百分点，没有带来全期回撤同步改善。所有数字均为该机制冻结池，非2026单年表现。',
        '五个A持仓的协方差有效维度历史平均约1.82，低波组合约2.32；A资金倾斜后的单ETF最大方差风险贡献平均约37.5%。这些是统计风险描述，不是识别了若干独立经济因子，也不证明哪类资金造成了风险。',
        '82个月中A五只平均两两相关约0.480，低波五只约0.484，并非A普遍更相关；A原配权估计年化波动约23.60%，低波约15.96%。单资产波动与权重集中也很重要，不能把6月末一个高相关案例外推成所有A失误的原因。只有81个A持有期具备完整逐日日价格风险标签，缺失的一期端点收益已知，仍保留月收益与现金账户结果，风险标签不填0。',
        '60日候选在24个真正高广度月份中，随后持有期年化波动平均下降约3.68个百分点，单期平均毛收益同时下降约1.51个百分点。风险较低与收益较高并不同时成立；原A排名靠前的高风险暴露也贡献了历史收益，不能把它全部当无用噪声。',
        '6月末假想A组合最小风险配权后，下一持有期仍亏约28%—29%，原配权亏31.86%。它稍微减轻损失，却无法消除同一篮子共同下跌；原广度规则当时实际选择低波，该案例不代表原策略实际买错。',
        '结论：不建议直接将5档A排名配权替换成这版最小方差排列。下一步更值得在选组合阶段检验重复风险暴露，或独立研究权益总仓位；这些均需先验证，不能凭一个极端坏月设定相关性阈值。若用户更重视波动，可把收益代价作为显式偏好选择，但不能将“更低波动”称为“全面更安全”。','',
        '## 覆盖与预注册','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',json.dumps(protocol,ensure_ascii=False,indent=2),'',
        '机制研究冻结池：元数据720只、特征覆盖260只、最终月度行业代表并集68只，82个月，去同指数/行业重复。首末信号2019-12-31至2026-09-30，完整持有标签截至2026-11-02。不是全市场独立ETF风险普查，亦不冒充2010年以来完整策略；2010请求实际从2020首次可执行期开始，四档请求与实际起点完整列出。仍有原元数据/行业分类回溯限制。','',
        '## 数学定义','',
        '信号时用此前L=60个交易日（含当日）五只ETF复权简单收益、联合有效行计算样本协方差Sigma；固定120日对照，不挑收益最高窗口。至少80%联合有效行，否则该月在所有版本共同排除。联合完整行保证协方差半正定，不用不同缺失集合逐对估计。',
        '$$\\sigma_p^2=w^\\top\\Sigma w=\\sum_iw_i^2\\sigma_i^2+2\\sum_{i<j}w_iw_j\\sigma_{ij}.$$',
        '前一项为个体方差项，后一项为共同涨跌的协方差项；后者占比可为负或超出通常概率范围，不能当作某个经济因子或国家队风险的因果占比。风险贡献RC_i=w_i(Sigma w)_i/(wT Sigma w)，可能为负，不等于资金权重。',
        '令K=diag(w)Sigma diag(w)，协方差有效维度d=(tr K)^2/tr(K^2)，在1到5之间。它是特征值分布的统计描述，不能解释为已经识别出d个独立经济因子。低相关不保证低波动；资产自身波动也影响总风险。',
        '候选只把原30/25/20/15/10%五档比例作120种排列，在同五只A组合中取估计wT Sigma w最小者。没有新增相关性阈值、风险收益惩罚系数、做空、杠杆或现金。等价于有严格离散配权约束的方差最小化；收益排序仍决定选哪五只，协方差决定五档比例给谁。历史估计风险下降是优化本身的必然结果，必须看随后风险是否下降。[组合方差理论](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x)。','',
        '## 原组合风险与同五只配权对照','',diagnostics.to_markdown(index=False),'',
        'future_vol等来自下一首交易日收盘至再下一首交易日收盘的同一五只、初始权重买入持有的复权合成路径；不含费用，只有下方现金账户才是实际净收益模拟。期中缺日价格时，端点收益可知而日波动/最差日未知；不补造风险标签，future_risk_observations及observations明确有效数，不因缺风险标签删除已知月收益。mean_correlation为信号前60日个体相关，cov120行则用120日；不能将不同窗口相关直接当作配权带来的变化。','',paired.to_markdown(index=False),'',
        '配对差=候选−原版，future_vol为负才是随后波动下降，future_return为负代表毛收益代价。描述区间按6个月循环区块5000次；条件子样本沿其自身月份顺序取块，存在稀疏状态限制，未进行全部历史尝试校正。','',
        '## 原广度策略与假想始终追强分开','',full.to_markdown(index=False),'',
        'switch只在广度≥70%时调整A配权，低广度依旧低波五只等权；always_A无论广度都买A，只是诊断。6月30日危险A组合是上一轮候选模型选择，原switch当时没有持有，不能把其亏损归给原策略。E003小额过滤不叠加，隔离本轮改动。完整近5/3/1年、2026及双倍费用指标见account_metrics.csv，含年化、夏普、alpha/beta、回撤修复、换手与调仓。','',
        '本金1万元，100份整手、现金不足约束；佣金万五每笔最低5元、ETF印花税0、核验分红折算，末期同价清仓。无风险收益采用历史已知中国1年国债，Alpha/Beta相对300ETF复权日超额收益OLS。标准及双倍费都重算真实份额，不把省钱和权重变化混作纯Alpha。','',
        '## 6月末共同风险案例','',case.to_markdown(index=False),'',
        '保持同五只意味着共同方向风险仍然存在。即使历史估计最小的配权，也不能保证逃过同涨同跌或行业趋势反转；若风险仍高，下一阶段才有理由研究候选集合、总仓位与组合相关约束。不能据这个已知坏月份直接找能躲开的参数。','',
        '![组合风险对照](portfolio_risk.png)','',
        '[完整账户指标](account_metrics.csv) · [逐月风险](portfolio_risk_by_month.csv) · [权重分配](same_five_weight_assignments.csv) · [配对变化](paired_risk_changes.csv) · [审计](checks.json)']
    (OUT/'购买组合共同风险与配权验证.md').write_text('\n'.join(report),encoding='utf-8');print(coverage);print(full[['rule','net_return','volatility','sharpe','max_drawdown','fees']].to_string(index=False));print(case[['branch','rule','estimated_vol','future_vol','future_return']].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
