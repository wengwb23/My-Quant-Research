"""Timing stage1: frozen A20 selection, correct rank weights and min-fee cash execution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_etf_frozen_validation import context,SPLITS,ROUNDING
from etf_validation_engine import simulate,risk_metrics

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_execution_timing_results';STORE=ROOT/'data/etf_full_history_2010'
WEIGHTS=np.array([.30,.25,.20,.15,.10]);EQUAL=np.repeat(.2,5)

def main():
    OUT.mkdir(exist_ok=True);protocol=dict(stage='Only refresh/execution schedule; keep A20/current+previous20 gate, regressions, B20>=.7 and five ETF weights unchanged',
        candidates=['monthly','biweekly_A','biweekly_B','weekly','monthly_plus_weekly_branch_change','monthly_low_weekly_strength'],
        timing='Signal last prior session close; entry next scheduled first session CLOSE, not previous Friday price. Weekly entry first session of W-SUN week; monthly first session. Endpoint close liquidation equal for all.',
        fees='10000 independent cash account,100share lots,commission .0005 minimum5,ETFstamp0; doublefee/minimum sensitivity',
        inputs='Saved historical frequency selector plans, verified monthly against frozen mechanism selections; only weights/accounting updated, no future reranking',
        scope='Historical same720metadata pool; no weekly evidence inferred from monthly; no event based on future turning point; no live change or true new OOS; no E003 filter in this stage',
        diagnostic_amendment='After initial frequency replay, isolate low-branch churn: weekly updates only when current or proposed branch is strong, retain monthly low updates. Add full-period no-minimum and zero-cost reruns to isolate costs. No new tuned thresholds or promotion by best result.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    src=ROOT/'research/results/research_etf_frequency_compare_results';a=pd.read_parquet(src/'holdings.parquet');a['codes']=a.codes.map(list);end=a.exit.max();start=a.entry.min()
    monthly=a[a.rule.eq('monthly')].set_index('entry');weekly=a[a.rule.eq('weekly')].set_index('entry');hybrid=[];branch=None
    for date in monthly.index.union(weekly.index).sort_values():
        if date==end:continue
        r=monthly.loc[date] if date in monthly.index else weekly.loc[date]
        if date in monthly.index or r.branch!=branch:
            hybrid.append(dict(rule='monthly_plus_weekly_branch_change',signal=r.signal,entry=date,exit=pd.NaT,breadth=r.breadth,branch=r.branch,codes=r.codes,missing_endpoints=0));branch=r.branch
    hybrid=pd.DataFrame(hybrid);hybrid['exit']=hybrid.entry.shift(-1).fillna(end)
    strength_only=[];active=None
    for date in monthly.index.union(weekly.index).sort_values():
        if date==end:continue
        r=monthly.loc[date] if date in monthly.index else weekly.loc[date]
        if date in monthly.index or active=='persistent_strength' or r.branch=='persistent_strength':
            strength_only.append(dict(rule='monthly_low_weekly_strength',signal=r.signal,entry=date,exit=pd.NaT,breadth=r.breadth,branch=r.branch,codes=r.codes,missing_endpoints=0));active=r.branch
    strength_only=pd.DataFrame(strength_only);strength_only['exit']=strength_only.entry.shift(-1).fillna(end)
    a=pd.concat([a,hybrid,strength_only],ignore_index=True);a.to_parquet(OUT/'target_schedules.parquet',index=False)
    base,groups,_,oldcodes=context();mh=a[a.rule.eq('monthly')].set_index('signal');module=json.loads((ROOT/'research/results/research_etf_module_mechanisms_results/specifications.json').read_text(encoding='utf-8'));oldplans=np.load(ROOT/'research/results/research_etf_module_mechanisms_results/plans.npz');original=next(i for i,s in enumerate(module) if s['name']=='A_dual_tilt');monthly_proof=[]
    for j,r in enumerate(base.itertuples()):
        saved=mh.loc[r.signal];reference=[oldcodes[c] for c in oldplans['ids'][original,j]];w=WEIGHTS if saved.branch=='persistent_strength' else EQUAL
        assert saved.codes==reference and np.allclose(w,oldplans['weights'][original,j]);assert r.signal<saved.entry;monthly_proof.append(dict(signal=r.signal,exact_codes_order_weights=True))
    pd.DataFrame(monthly_proof).to_csv(OUT/'monthly_target_parity.csv',index=False)
    codes=sorted(set(c for cc in a.codes for c in cc)|{'510300.SH','510500.SH'});lookup={c:i for i,c in enumerate(codes)}
    raw=pd.read_parquet(ROOT/'data/etf_broad_validation/daily.parquet');raw=raw[raw.ts_code.isin(codes)].copy();all_dates=pd.DatetimeIndex(sorted(raw.date.unique()));dates=all_dates[(all_dates>=start)&(all_dates<=end)]
    cl=raw.pivot(index='date',columns='ts_code',values='close').reindex(index=dates,columns=codes);op=raw.pivot(index='date',columns='ts_code',values='open').reindex_like(cl);af=raw.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(cl)
    divs=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);divs=divs[divs.ts_code.isin(codes)].copy();divs['ex_date']=pd.to_datetime(divs.ex_date);divs['pay_date']=pd.to_datetime(divs.pay_date);divs=divs[divs.ex_date.between(start,end)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();assert not divs.duplicated(['ts_code','ex_date']).any()
    split=np.ones(cl.shape);rounding=np.zeros(cl.shape,dtype=np.int32);dv=np.zeros(cl.shape);pay=np.full(cl.shape,-1,dtype=np.int32)
    for (code,stamp),ratio in SPLITS.items():
        d=pd.Timestamp(stamp)
        if code in codes and d in dates:split[dates.get_loc(d),lookup[code]]=ratio;rounding[dates.get_loc(d),lookup[code]]=ROUNDING.get((code,stamp),0)
    for row in divs.itertuples():
        if row.ex_date in dates:dv[dates.get_loc(row.ex_date),lookup[row.ts_code]]=row.div_cash;pay[dates.get_loc(row.ex_date),lookup[row.ts_code]]=dates.searchsorted(row.pay_date)
    unresolved=[]
    for r in a.itertuples():
        assert r.signal<r.entry
        for code in r.codes:
            d=af[code].loc[r.entry:r.exit];changed=d.diff().abs().gt(1e-9)
            for day in d.index[changed]:
                if (code,day.strftime('%Y%m%d')) not in SPLITS and not (divs.ts_code.eq(code)&divs.ex_date.eq(day)).any():unresolved.append(dict(rule=r.rule,code=code,date=str(day.date()),factor_ratio=float(d.at[day]/d.shift().at[day])))
    pd.DataFrame(unresolved,columns=['rule','code','date','factor_ratio']).to_csv(OUT/'unverified_actions.csv',index=False);assert not unresolved,'Unverified corporate action: inspect saved audit'
    rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date');known=pd.merge_asof(pd.DataFrame({'date':dates}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct;rf=((1+known.shift()/100)**(1/252)-1).to_numpy();market=raw[raw.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None).reindex(dates).to_numpy();assert np.isfinite(rf[1:]).all() and np.isfinite(market[1:]).all()
    names=['monthly','biweekly_A','biweekly_B','weekly','monthly_plus_weekly_branch_change','monthly_low_weekly_strength'];summary=[];navrows=[];evidence=[];number=len(names)
    windows=[('2010请求',pd.Timestamp('2010-01-01')),('近五年',end-pd.DateOffset(years=5)),('近三年',end-pd.DateOffset(years=3)),('近一年',end-pd.DateOffset(years=1)),('2026年初',pd.Timestamp('2026-01-01')),('2026六月',pd.Timestamp('2026-06-01'))]
    mark=cl.ffill().fillna(0).to_numpy();opening=op.fillna(0).to_numpy();closing=cl.fillna(0).to_numpy()
    for label,request in windows:
        offset=int(dates.searchsorted(max(request,dates[0])));dd=dates[offset:];gs={name:a[a.rule.eq(name)&a.entry.ge(dd[0])].sort_values('entry') for name in names};nm=max(map(len,gs.values()));ids=np.full((number,nm,5),-1,dtype=np.int32);weights=np.zeros(ids.shape);entries=np.full((number,nm),len(dd)+100,dtype=np.int32)
        for s,name in enumerate(names):
            for j,r in enumerate(gs[name].itertuples()):
                ids[s,j]=[lookup[c] for c in r.codes];weights[s,j]=WEIGHTS if r.branch=='persistent_strength' else EQUAL;entries[s,j]=dd.get_loc(r.entry)
        ends=np.full(number,len(dd)-1,dtype=np.int32);modes=np.zeros(number,dtype=np.int32);payment=pay[offset:].copy();payment[payment>=0]-=offset
        costs=[('standard',.0005,5.),('double_fees',.001,10.)]+([('no_minimum',.0005,0.),('zero_cost',0.,0.)] if label=='2010请求' else [])
        for cost,fee,minimum in costs:
            result=simulate(ids,weights,entries,ends,modes,np.tile([fee,0.],(number,1)),np.full(number,minimum),mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],dv[offset:],payment)
            metrics=risk_metrics(*result,dd,ends,rf[offset:],market[offset:]);metrics['rule']=names;metrics['window']=label;metrics['cost']=cost;metrics['requested_start']=str(request.date());metrics['coverage']='limited_before2020' if request<dates[0] else 'available';metrics['first_trade']=[str(gs[n].entry.min().date()) for n in names];summary.extend(metrics.to_dict('records'))
            if label=='2010请求' and cost=='standard':
                reference=pd.read_csv(ROOT/'research/results/research_etf_module_mechanisms_results/account_metrics.csv').query("name=='A_dual_tilt'").net_return.iloc[0];assert np.isclose(metrics.net_return.iloc[0],reference,atol=1e-8)
                navrows.extend(dict(rule=name,date=d,value=v) for name,values in zip(names,result[0]) for d,v in zip(dd,values))
        print('WINDOW',label,flush=True)
    metrics=pd.DataFrame(summary);metrics.to_csv(OUT/'account_metrics.csv',index=False);pd.DataFrame(navrows).to_parquet(OUT/'daily_nav.parquet',index=False)
    opportunities=[]
    for r in a[a.rule.eq('weekly')].itertuples():
        active=monthly.loc[monthly.index[monthly.index<=r.entry].max()];new=set(r.codes)-set(active.codes);lost=set(active.codes)-set(r.codes)
        opportunities.append(dict(signal=r.signal,entry=r.entry,weekly_branch=r.branch,monthly_branch=active.branch,branch_different=r.branch!=active.branch,new_codes=','.join(sorted(new)),removed_codes=','.join(sorted(lost)),new_count=len(new)))
    pd.DataFrame(opportunities).to_csv(OUT/'weekly_vs_monthly_opportunities.csv',index=False)
    coverage=dict(metadata_ETF=720,actual_traded_union=len(codes)-2,monthly_target_months=len(monthly),weekly_target_weeks=len(weekly),signal_first=str(a.signal.min().date()),last_complete_end=str(end.date()),raw_data_last=str(raw.date.max().date()),eligible_pool='same historical selector720metadata, liquidity/history/foreign/industry/index filters unchanged; static category snapshot limitation',no_new_OOS=True,no_live_change=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(monthly_exact_codes_order_weights_reproduced=True,monthly_cash_account_reproduced=True,all_signals_before_execution=True,held_corporate_actions_verified=True,current_minimum_fee_lots_used=True,A_lookback_not_shortened=True,biweekly_both_phases_retained=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,ax=plt.subplots(figsize=(11,5),layout='constrained');nav=pd.DataFrame(navrows)
    for name in names:
        z=nav[nav.rule.eq(name)];ax.plot(z.date,z.value/10000-1,label=name)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend(fontsize=8);ax.set_title('A20不变：月/双周/周复核与状态触发｜1万元扣费净收益');fig.savefig(OUT/'A_timing.png',dpi=160);plt.close(fig)
    full=metrics[metrics.window.eq('2010请求')&metrics.cost.eq('standard')]
    report=['# A的买卖时机：先只改变观察与交易时间','',
        '用户希望改善A的行业选择和买卖时机。本轮先把时点与信号定义分开：A仍用当前20日与此前不重叠20日持续性、原252/60日回归Beta、B20与70%阈值、五行业及强势30/25/20/15/10配权不变。暂不加风险配权或缩短A窗口。实盘/每日看板不改。','',
        '## 本轮发现','',
        '原机制冻结池、2020-01-02至2026-11-02，1万元标准费用累计净收益：月频214.58%，双周相位A28.87%、相位B-18.26%，每周-47.28%；月度加周度分支变化61.53%，低波月度/强势周度25.09%。更及时地执行原A20排序没有转化为更高净收益。两种双周相位差异很大，不能挑好的相位推广，也不能据此证明月初具有普遍最优性。',
        '周频费用8300元、1660笔订单，月频3025元、605笔，均为整个多年累计额，不是年费用。取消最低费后月频262.17%、周频40.92%；完全零费用后月频279.73%、周频60.31%。这些都重新计算现金与整手路径，不能相减称精确因果费用贡献；但已排除“差异完全来自最低费”的解释。',
        '隔离低波周度轮换后的“低波月度、强势周度”仍落后，说明不能将所有损耗归到低波分支。原A20的相对排名在更频繁观察下也会变化，但排名变化本身尚未证明是值得交易的新信息。',
        '2026年初至11月2日（含期末清仓，非11月18日市值）月频22.93%，周频-4.96%；六月独立账户月频-2.98%、周频-11.74%。这与上一份11月18日不强制平仓的24.46%/-1.76%不是同一区间和终点处理，不直接横比。',
        '结论：保留更频繁观察的研究方向，暂不将执行改为无条件每周重排。下一步分开研究A窗口/最近增量与买入触发，再研究退出；需要检验在仍保有有效趋势时是否被过早卖出、是否反复追逐短暂领先，并用成本后账户核对。本轮未证明这些具体机制，只提出可检验的解释。','',
        '## 旧结果为什么需要重算','',
        '旧频率研究大多是等权与比例费用，未完整加入1万元账户最低5元佣金与100份整手；不能作为现阶段五档倾斜策略的直接证据。本轮复用其事前信号和目标代码，逐期验证月频代码顺序与五档权重完全重现已核验原机制策略，再统一现金账户重算。','',
        '## 覆盖与执行','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '月度、周度都用执行日前最后一个交易日收盘产生信号，在下一计划执行日收盘成交；例如周五信号、下周一收盘买入，不能按周五已知最低价成交，也不能躲掉周一收盘前旧仓损失。双周保留两种起始相位，不挑表现更好的那个。月度+周度状态触发：月初正常重算，周度仅在强势/低波分支改变时提前切换；不根据事后大涨或大跌触发。',
        '诊断修订另加入“低波月度、强势周度”：月初照常；周度只有当前持有强势或新信号进入强势才执行，两者都低波时不动。这保留A组合提前买入、更新和退出，抑制与A无关的低波行业周度轮换。全期额外重跑取消最低费、零费用对照，仅用于区分成本与时点路径，不挑费用更有利的结果作实盘。','',
        '起始元数据720只，历史资格、流动性、境内行业和同指数去重沿用旧池。实际入选并集及期数如上，不是所有ETF全历史普查；更高频率可能更换代表，不能固定用今日赢家回填。数据实际截至2026-11-03，完整对照共同结束2026-11-02，不混入11月尚未完成目标。2010请求实际只能从2020开始，受限状态明确保留。','',
        '## 费用后结果','',full.to_markdown(index=False),'',
        '完整近5/3/1年、2026与六月独立账户及双倍费用见account_metrics.csv。各区间从1万元空仓开始，等各自下一计划成交日建仓；因此不同频率可能等待不同天数，这是规则的一部分，首笔成交日另列。买卖佣金各万五最低5元、ETF印花税0、100份取整与现金约束、核验分红折算、期末同价清仓。所有候选相同成本；未叠加E003过滤。',
        '年化与波动、夏普、alpha/beta、最大回撤/修复、换手和调仓日均保留。无风险利率用历史滞后中国1年国债，Alpha/Beta相对300ETF复权日超额收益。调仓日不含首建仓和末次清仓，频率增加不等于实际订单/资金周转按同倍数增加。','',
        '## 如何解释','',
        'weekly_vs_monthly_opportunities.csv记录每周信号相对当时月度目标新增/退出行业以及分支变化；它只表示更早看到的目标差异，不等于这些机会随后赚钱。只有扣除费用后的收益、错失反弹及错误退出共同比较，才能判断时机是否改善。月度错过一段上涨是事后事实，不能直接推出高频执行一定更优。',
        '本轮只回答原A20更频繁更新有没有价值。下一阶段才分别比较A定义更快响应、买入等待确认、退出条件；不能同时改三个模块后将收益都归给择时，也不能针对2026某个转折日回调阈值。所有研究历史都已被探索过，频率重算不是新的样本外。','',
        '![A的执行时间](A_timing.png)','',
        '[完整账户指标](account_metrics.csv) · [目标时间表](target_schedules.parquet) · [周月目标差异](weekly_vs_monthly_opportunities.csv) · [月频一致性](monthly_target_parity.csv) · [公司行动审计](unverified_actions.csv)']
    (OUT/'A信号买卖时机_频率口径复核.md').write_text('\n'.join(report),encoding='utf-8');print(full[['rule','net_return','volatility','sharpe','max_drawdown','fees','orders']].to_string(index=False));print(coverage)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
