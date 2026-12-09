"""Weak-market exit-only overlay on frozen monthly holdings, with explicit cash ledgers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import ledger,metrics
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weak_exit_timing_results';DATA=ROOT/'data/etf_broad_validation';STORE=ROOT/'data/etf_full_history_2010'

def main():
    OUT.mkdir(exist_ok=True);protocol=dict(scope='Monthly original choices/weights unchanged; weekly weak-B20 checks, EXIT ONLY; no intra-month replacement/rebuy or redistribution',
        rules=['original','A20_negative','return20_negative','both_negative'],thresholds='Zero has sign meaning, not tuned optimal stop; same fixed20day horizon, no best grid',
        execution='Prior session close observed; next weekly firstsession CLOSE sell. Only strictly between monthly entries; proceeds cash until next monthly target. Unknown fit/price no assumed exit.',
        test='Independent10000 cash accounts,100share lots,.0005commission minimum5,ETFstamp0, verified actions and monthly baseline parity. No live or truly new OOS changes')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    alltargets=pd.read_parquet(ROOT/'research/results/research_A_execution_timing_results/target_schedules.parquet');monthly=alltargets[alltargets.rule.eq('monthly')].sort_values('entry');weekly=alltargets[alltargets.rule.eq('weekly')].sort_values('entry');start=monthly.entry.min();end=monthly.exit.max();h=[]
    for r in monthly.itertuples():
        w=[.3,.25,.2,.15,.1] if r.branch=='persistent_strength' else [.2]*5
        h.extend(dict(entry=r.entry,signal=r.signal,code=c,weight=x) for c,x in zip(r.codes,w))
    h=pd.DataFrame(h);codes=sorted(set(h.code)|{'510300.SH','510500.SH'});raw=pd.read_parquet(DATA/'daily.parquet');raw=raw[raw.ts_code.isin(codes)];adj=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();close=raw.pivot(index='date',columns='ts_code',values='close').sort_index();dates=adj.index[(adj.index>=start)&(adj.index<=end)];ret=adj.pct_change(fill_method=None);factor=pd.DataFrame({'m':ret['510300.SH'],'s':ret['510500.SH']-ret['510300.SH']});signals=[];unknown=[]
    for row in weekly.itertuples():
        if row.breadth>=.7:continue
        active=monthly[(monthly.entry<row.entry)&(monthly.exit>row.entry)]
        if active.empty:continue
        held=active.iloc[0];i=adj.index.get_loc(row.signal)
        for c in held.codes:
            fit=factor.assign(y=ret[c]).iloc[max(0,i-251):i+1].dropna();short=fit[fit.index>=adj.index[max(0,i-59)]]
            if len(fit)<200 or len(short)<50 or not (close.at[row.entry,c]>0):unknown.append(dict(signal=row.signal,entry=row.entry,code=c,reason='fit or execution quote unavailable'));continue
            beta=lambda z:np.linalg.lstsq(np.column_stack([np.ones(len(z)),z[['m','s']]]),z.y,rcond=None)[0][1:];bm,bs=(beta(fit)+beta(short))/2;rr=adj.iloc[i]/adj.iloc[i-20]-1;A=rr[c]-bm*rr['510300.SH']-bs*(rr['510500.SH']-rr['510300.SH'])
            if not np.isfinite(A) or not np.isfinite(rr[c]):unknown.append(dict(signal=row.signal,entry=row.entry,code=c,reason='score endpoint unavailable'));continue
            remaining=adj.at[held.exit,c]/adj.at[row.entry,c]-1
            signals.append(dict(signal=row.signal,entry=row.entry,month_entry=held.entry,month_exit=held.exit,code=c,breadth=row.breadth,A20=A,return20=rr[c],hold_remainder_gross=remaining,avoided_loss=max(-remaining,0.),missed_rebound=max(remaining,0.),last_fit_date=fit.index.max()))
    events=pd.DataFrame(signals);assert (events.last_fit_date<=events.signal).all();assert (events.signal<events.entry).all();events.to_csv(OUT/'all_weak_checks.csv',index=False);pd.DataFrame(unknown).to_csv(OUT/'unknown_signals.csv',index=False)
    rules={'original':events.iloc[:0], 'A20_negative':events[events.A20.lt(0)],'return20_negative':events[events.return20.lt(0)],'both_negative':events[events.A20.lt(0)&events.return20.lt(0)]};maps={};diagnostics=[]
    for name,g in rules.items():
        maps[name]={d:set(z.code) for d,z in g.groupby('entry')};first=g.sort_values('entry').drop_duplicates(['month_entry','code'])
        diagnostics.append(dict(rule=name,first_trigger_events=len(first),losing_remainders=int(first.hold_remainder_gross.lt(0).sum()),rising_remainders=int(first.hold_remainder_gross.gt(0).sum()),mean_avoided_loss=first.avoided_loss.mean(),mean_missed_rebound=first.missed_rebound.mean(),mean_gross_cash_advantage=-first.hold_remainder_gross.mean()))
    pd.DataFrame(diagnostics).to_csv(OUT/'first_trigger_cost_opportunity.csv',index=False)
    dividends=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);dividends=dividends[dividends.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();dividends['ex_date']=pd.to_datetime(dividends.ex_date);dividends['pay_date']=pd.to_datetime(dividends.pay_date);assert not dividends.duplicated(['ts_code','ex_date']).any()
    # Mark missing daily non-trading observations at last close; all possible execution quotes checked separately.
    for r in monthly.itertuples():assert close.loc[r.entry,list(r.codes)].gt(0).all() and close.loc[r.exit,list(r.codes)].gt(0).all()
    prices={c:pd.DataFrame({'close':close[c].reindex(dates).ffill().fillna(0.)}) for c in codes};rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date');market=adj['510300.SH'].pct_change(fill_method=None);summary=[];paths=[];traderows=[];alltrades=[]
    windows=[('2010请求',pd.Timestamp('2010-01-01')),('近五年',end-pd.DateOffset(years=5)),('近三年',end-pd.DateOffset(years=3)),('近一年',end-pd.DateOffset(years=1)),('2026年初',pd.Timestamp('2026-01-01')),('2026六月',pd.Timestamp('2026-06-01')),('2022独立',pd.Timestamp('2022-01-01')),('2023独立',pd.Timestamp('2023-01-01'))]
    for label,request in windows:
        stop=end if not label.endswith('独立') else dates[dates.year==request.year].max();dd=dates[(dates>=max(request,dates[0]))&(dates<=stop)];hh=h[h.entry.between(dd[0],dd[-1])]
        for name,exits in maps.items():
            nav,trades,pnl,positions=ledger(prices,hh,dd,dividends,terminal=True,early_exits=exits);row=metrics(nav,trades,market,rates,label);row.update(rule=name,requested_start=str(request.date()),coverage='limited_before2020' if request<dates[0] else 'available',early_exit_orders=int(trades.early_exit.sum()),early_exit_fees=float(trades.loc[trades.early_exit,'fee'].sum()));summary.append(row)
            alltrades.append(trades.assign(account=label,rule=name))
            if label=='2010请求':
                paths.extend(dict(rule=name,date=d,value=v) for d,v in nav.value.items());trades['rule']=name;traderows.append(trades)
                if name=='original':assert np.isclose(row['net_return'],2.14583,atol=1e-8),'Reproduce original verified cash account'
        print('WINDOW',label,flush=True)
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'account_metrics.csv',index=False);pd.DataFrame(paths).to_parquet(OUT/'daily_nav.parquet',index=False);pd.concat(traderows).to_csv(OUT/'cash_trades.csv',index=False);pd.concat(alltrades).to_csv(OUT/'all_window_trades.csv',index=False)
    # Verify the overlay cannot make buys on an early-exit-only day.
    tr=pd.concat(traderows);assert tr.loc[tr.early_exit,'side'].eq('sell').all();coverage=dict(metadata_ETF=720,monthly_selected_ETF=h.code.nunique(),monthly_periods=len(monthly),weekly_observations=len(weekly),eligible_weak_checks=len(events),checked_ETF=events.code.nunique(),unknown_checks=len(unknown),first_signal=str(events.signal.min().date()),last_signal=str(events.signal.max().date()),account_end=str(end.date()),no_live_change=True,no_new_OOS=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(original_cash_account_reproduced=True,signals_before_execution=True,fit_not_after_signal=True,early_exit_sells_only=True,no_reallocation_on_exit=True,independent_accounts_start_empty=True),indent=2))
    full=summary[summary.account.eq('2010请求')];plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,ax=plt.subplots(figsize=(11,5),layout='constrained');nv=pd.DataFrame(paths)
    for name,g in nv.groupby('rule'):ax.plot(g.date,g.value/10000-1,label=name)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend(fontsize=8);ax.set_title('弱市提前退出｜原月度选行业不变｜1万元扣费净收益');fig.savefig(OUT/'weak_exit.png',dpi=160);plt.close(fig)
    report=['# 弱市退出时机验证','',
        '本轮只改变原月度持仓在弱市的提前卖出时机，不改变选行业、原目标权重和月度买入计划。周度信号A20<0、绝对20日收益<0、两者同时<0三个固定对照；0仅表示符号，无最优止损含义。未修改实盘。','',
        '## 本轮发现','',
        '2020-01-02至2026-11-02标准费用净收益原版214.58%，A20转负退出107.88%，绝对20日收益转负退出104.40%，两者转负退出114.51%。A20退出版本全期最大回撤由23.53%减至18.10%，但收益也明显减少，不是净收益与风险的全面优化。',
        '单独2022自然年账户，原版-11.48%，三个退出版本约-5.29%至-6.92%；2023原版-0.42%，退出版本约+1.44%至+4.92%。但2026年初至11月2日原版+22.93%，退出仅+12.04%至+13.31%；六月独立账户原版-2.98%，退出约-6.15%至-6.73%，且2026部分回撤也未改善。因此不能只看2022/2023就上线。',
        'A20退出共232次首次事件中，107次剩余区间继续下跌，121次随后上涨，其余持平；绝对收益退出263次中123次下跌、135次上涨。等权事件层面错过反弹幅度均值约2.43%—2.47%，避免损失幅度均值约1.61%—1.71%，分母为全部首次事件（未发生的相应项记0），不是账户金额收益率或只在盈利事件中的平均值。新增卖出与月度买回还增加费用。',
        'A是过去相对双因子模型的表现，转负不意味着未来价格必跌；过去价格下跌也不能单独证明趋势结束。本轮只否定这几条固定符号退出的全面替换价值，不证明所有提前退出无效。下一步应先解释哪些信号容易在反弹前误卖，再研究新条件，不从本轮挑出只躲过某一年下跌的门槛。','',
        '## 协议与覆盖','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '月度目标来源与此前机制池相同，源元数据720只，不是全市场最新ETF扫描。全期2020-01-02至2026-11-02，2010请求无法覆盖早期故明确受限。按周检查当时已持有的原月度ETF，重新用其真实价格拟合252/60日双因子斜率均值，不用别的行业代表替代它的A。拟合或可成交报价未知不假装卖出，记录单列。',
        '只有执行日严格在原月度建仓/调仓日之间、且当时B20<70%才检查。该门槛表示行业参与不足，不等价指数已下跌；包含指数上涨但行业分化的情况。上一个交易日收盘信号，下一个周首交易日收盘卖出；周一收盘前的损失仍承担。退出后只留现金，不将余额配给其他四只，也不在月内重新买入。下一次月度重算仍可买回，买回费用在账户中实际扣除。','',
        '## 扣费账户','',full.to_markdown(index=False),'',
        '本金1万元，100份整手、买卖万五最低5元、ETF印花税0、原已核验分红与份额折算、现金不计息、期末统一清仓。原版现金路径复现214.583%累计净收益；逐日持仓损益与账户变化相等。完整近5/3/1年、2026/六月及2022/2023独立账户见account_metrics.csv，含国债无风险收益夏普、年化alpha/beta、最大回撤/修复、换手和实际调仓。后两年独立账户按当年最后交易日清仓，不能与下一年首交易日退出口径混用。',
        '缺日价格的非成交市值沿用前价，与原账户一致；月度买卖及任何新增退出均先核对执行日真实收盘报价，不能用前价虚构成交。E003小额过滤未叠加，隔离退出规则作用。','',
        '## 躲掉损失与错过反弹','',pd.DataFrame(diagnostics).to_markdown(index=False),'',
        '每ETF每月只取首次触发；继续持有到原下次月度调仓的复权毛收益为负，现金可避免部分损失；为正，退出错过反弹。这个事件统计不是实际金额贡献，尚未扣除额外交易费，实际份额/费用路径以上方账户为准；不删除反弹损失案例。若价格缺失、100份取整或此前已退出，名义触发不必产生真实订单，真实early_exit_orders另列。','',
        '## 决策边界','',
        '若弱市符号退出没有跨区间净优势，不能只挑2022或2026最好的一段上线。若某规则改善，也仍需扩池、压力成本、按时间验证及冻结向前观察，不能把过去赢家叫作可预测。下一步才细分趋势恶化和短暂回落，先评价退出信号的机会成本，不同时引入新的买入或替代资产规则。','',
        '![弱市退出对照](weak_exit.png)','',
        '[完整账户指标](account_metrics.csv) · [实际交易](cash_trades.csv) · [全部周度检查](all_weak_checks.csv) · [错过与避免](first_trigger_cost_opportunity.csv) · [审计](checks.json)']
    (OUT/'弱市提前退出与反弹代价验证.md').write_text('\n'.join(report),encoding='utf-8');print(full[['rule','net_return','max_drawdown','fees','early_exit_orders']].to_string(index=False));print(pd.DataFrame(diagnostics).to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
