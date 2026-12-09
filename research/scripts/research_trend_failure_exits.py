"""Exit-only ablation on frozen monthly A/gold/cash allocation; no signal or threshold search."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010'
PREV=ROOT/'research/results/test_simplified_gold_cash_strategy_results'
HIST=ROOT/'research/results/research_historical_scope_audit_results'
EXT=ROOT/'research/results/research_extended_price_history_results'
OUT=ROOT/'research/results/research_trend_failure_exits_results'
BASE='黄金趋势20_60'
MODELS={'行业20日转负退出':(True,False),'黄金双窗转负退出':(False,True),'行业与黄金分别退出':(True,True)}
END=pd.Timestamp('2026-11-13')

def make_events(g,days,adj,by,goldcodes):
    weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last())
    nxt=dict(zip(days[:-1],days[1:]));months=list(g.groupby('entry'));events=[];blocked=[]
    for k,(entry,z) in enumerate(months):
        stop=months[k+1][0] if k+1<len(months) else END+pd.Timedelta(days=1)
        for row in z[z.weight.gt(0)].itertuples():
            for d in days[(days>=entry)&(days<stop)]:
                if d not in weekends or d not in nxt or nxt[d]>=stop:continue
                i=days.get_loc(d);v=adj.at[d,row.code];r20=v/adj.iloc[i-20][row.code]-1;r60=v/adj.iloc[i-60][row.code]-1
                isgold=row.code in goldcodes
                fail=bool(np.isfinite([r20,r60]).all() and r20<0 and r60<0) if isgold else bool(np.isfinite(r20) and r20<0)
                if not fail:continue
                trade=nxt[d];q=by[row.code].reindex([trade]).iloc[0]
                event=dict(monthly_entry=entry,signal=d,entry=trade,code=row.code,asset='黄金' if isgold else '行业ETF',return20=r20,return60=r60,next_month_entry=stop if stop<=END else pd.NaT)
                if not (pd.notna(q.close) and q.vol>0):blocked.append(event);continue
                events.append(event);break
    return pd.DataFrame(events),pd.DataFrame(blocked)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(date='2026-11-27',cutoff=str(END.date()),models=MODELS,signal='Weekly last available session close;industry R20<0, gold R20<0 AND R60<0;strictly intramonth;next trade session close sell only;no rebuy, replacement, rescale or new asset',economic_hypothesis='Exit loss of absolute momentum;gold exit requires both scales negative to avoid earlier OR-style weekly whipsaw',parameters='Inherited20/60, zero sign, weekly cadence are hypotheses not theoretically optimal;no tuning',sample='same historical full-catalog corrected industry representatives, fixed2020 cohort,16gold;frozen Nov13 comparison',cost='.0005min5;stress.001min10;10000CNY;100share;ETFstamp0;cash0interest',screen='4 old rolling pool x1/2yr median increments >=0 plus both pool2020..25 positive net increments;necessary not sufficient;2026 cannot rescue failure',no_new_OOS=True,no_live_change=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    t=pd.read_parquet(PREV/'verified_targets.parquet');t=t[t.rule.eq(BASE)].copy()
    cat=pd.read_parquet(STORE/'catalog.parquet');goldcodes=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code'])
    codes=sorted(set(t.code)|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END]
    adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.)
    events=[];blocks=[]
    for pool,g in t.groupby('pool'):
        e,b=make_events(g,days,adj,by,goldcodes);events.append(e.assign(pool=pool));blocks.append(b.assign(pool=pool))
    events=pd.concat(events,ignore_index=True);events.to_csv(OUT/'frozen_exit_events.csv',index=False)
    pd.concat(blocks,ignore_index=True).to_csv(OUT/'blocked_exit_quotes.csv',index=False)
    assert events.signal.lt(events.entry).all();assert events.monthly_entry.lt(events.entry).all()
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    src=(EXT/'account_engine.py').read_text(encoding='utf-8');assert src.count('max(5.,')==3 and src.count('*.0005')==3
    engines={}
    for fee,code in [('标准费用',src),('双倍费用',src.replace('max(5.,','max(10.,').replace('*.0005','*.001'))]:
        eng=types.ModuleType(fee);exec(compile(code,fee+'.py','exec'),eng.__dict__);engines[fee]=eng
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    archived=pd.read_csv(HIST/'account_metrics.csv');archive=archived[archived.rule.eq(BASE)].copy()
    old=pd.read_csv(PREV/'account_metrics.csv');old=old[old.rule.eq(BASE)&old.fee_case.isin(engines)].copy()
    # Extend old quarterly jobs with exact frozen recent/year jobs, not with new tuned endpoints.
    quarter=archive[archive.kind.fillna('').str.startswith('季度')].copy()
    quarter['kind']=quarter.kind.fillna('')
    copied=pd.concat([old,quarter],ignore_index=True);copied=copied.drop_duplicates(['pool','rule','account','fee_case'])
    results=copied.to_dict('records');curves=[];tapes=[];positions=[];pnl=[];gaps=[];count=0
    for (pool,rule),g in t.groupby(['pool','rule']):
        jobs=copied[copied.pool.eq(pool)].copy()
        for model,(stock,gold) in MODELS.items():
            ee=events[events.pool.eq(pool)&((events.asset.eq('行业ETF')&stock)|(events.asset.eq('黄金')&gold))]
            for job in jobs.itertuples():
                if job.coverage!='complete':
                    r=job._asdict();r.pop('Index',None);r['rule']=model;results.append(r);continue
                dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))]
                hh=g[g.entry.between(dd[0],dd[-1])];first=hh.entry.min()
                e=ee[ee.monthly_entry.ge(first)&ee.entry.between(dd[0],dd[-1])]
                early={d:set(z.code) for d,z in e.groupby('entry')};captured={};engine=engines[job.fee_case]
                def wrapped(prices,targets,cal,dividends):
                    v,tr,p,pos=engine.ledger(prices,targets,cal,dividends,early_exits=early)
                    captured.update(pnl=p,positions=pos);return v,tr,p,pos
                wrapper=types.SimpleNamespace(ledger=wrapped)
                r,nav,tr,missing=account(wrapper,close,rc,by,hh,dd,div,F.market,rates,job.account)
                assert missing.empty
                if len(tr):
                    minimum,rate=(5,.0005) if job.fee_case=='标准费用' else (10,.001)
                    assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
                    assert all(pd.notna(rc.at[d,c]) and by[c].at[d,'vol']>0 for d,c in zip(tr.date,tr.code))
                vv=np.r_[10000,nav.value];draw=vv/np.maximum.accumulate(vv)-1;bottom=int(draw.argmin());peak=int(np.flatnonzero(vv[:bottom+1]==vv[:bottom+1].max())[-1])
                r.update(pool=pool,rule=model,account=job.account,fee_case=job.fee_case,kind=job.kind if pd.notna(job.kind) else '独立区间',requested_start=job.requested_start,requested_end=job.requested_end,peak_to_trough_trading_days=bottom-peak,exit_orders=int(tr.early_exit.sum()) if len(tr) else 0)
                results.append(r);count+=1
                if not str(job.kind).startswith('季度'):
                    tags=dict(pool=pool,rule=model,account=job.account,fee_case=job.fee_case)
                    curves.append(nav.reset_index().assign(**tags));tapes.append(tr.assign(**tags));positions.append(captured['positions'].assign(**tags));pnl.append(captured['pnl'].assign(**tags))
            print('EXIT_TEST',pool,model,'new ledgers',count,flush=True)
    m=pd.DataFrame(results);m.to_csv(OUT/'account_metrics.csv',index=False)
    base_nav=pd.read_parquet(PREV/'nav.parquet');base_nav=base_nav[base_nav.rule.eq(BASE)&base_nav.fee_case.isin(engines)]
    n=pd.concat([base_nav,*curves],ignore_index=True);n.to_parquet(OUT/'nav.parquet',index=False)
    tr=pd.concat([x for x in tapes if len(x)],ignore_index=True);tr.to_parquet(OUT/'trades.parquet',index=False)
    pn=pd.concat(pnl,ignore_index=True);pn.to_parquet(OUT/'pnl.parquet',index=False)
    pos=pd.concat([x for x in positions if len(x)],ignore_index=True);pos.to_parquet(OUT/'positions.parquet',index=False)
    # Future price path is only an outcome diagnostic, never part of exit decisions.
    regret=[]
    for row in tr[tr.early_exit].itertuples():
        e=events[events.pool.eq(row.pool)&events.entry.eq(row.date)&events.code.eq(row.code)].iloc[0]
        stop=e.next_month_entry
        if pd.isna(stop):continue
        rr=adj.at[stop,row.code]/adj.at[row.date,row.code]-1
        regret.append(dict(pool=row.pool,rule=row.rule,account=row.account,fee_case=row.fee_case,date=row.date,code=row.code,asset=e.asset,next_month_entry=stop,post_exit_adjusted_return=rr,rebound=bool(rr>0)))
    pd.DataFrame(regret).to_csv(OUT/'post_exit_rebound_audit.csv',index=False)
    bridge=[];basepn=pd.read_parquet(PREV/'pnl.parquet');basetr=pd.read_parquet(PREV/'trades.parquet')
    for (pool,model,label,fee),z in pn.groupby(['pool','rule','account','fee_case']):
        if label not in ['2020至2025','2026年初起','2026六月起']:continue
        b=basepn[basepn.pool.eq(pool)&basepn.rule.eq(BASE)&basepn.account.eq(label)&basepn.fee_case.eq(fee)]
        ta=tr[tr.pool.eq(pool)&tr.rule.eq(model)&tr.account.eq(label)&tr.fee_case.eq(fee)]
        tb=basetr[basetr.pool.eq(pool)&basetr.rule.eq(BASE)&basetr.account.eq(label)&basetr.fee_case.eq(fee)]
        assets={}
        for asset,isgold in [('黄金',True),('行业ETF',False)]:
            a=z[z.code.isin(goldcodes).eq(isgold)];bb=b[b.code.isin(goldcodes).eq(isgold)]
            fa=ta.loc[ta.code.isin(goldcodes).eq(isgold),'fee'].sum();fb=tb.loc[tb.code.isin(goldcodes).eq(isgold),'fee'].sum()
            assets[asset+'_gross_delta']=a.pnl.sum()+fa-bb.pnl.sum()-fb
        net=z.pnl.sum()-b.pnl.sum();fees=ta.fee.sum()-tb.fee.sum()
        assert np.isclose(sum(assets.values())-fees,net,atol=1e-6)
        bridge.append(dict(pool=pool,rule=model,account=label,fee_case=fee,net_increment_CNY=net,additional_fee_CNY=fees,**assets))
    pd.DataFrame(bridge).to_csv(OUT/'profit_cost_bridge.csv',index=False)
    good=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];rolling=good[good.kind.fillna('').str.startswith('季度')]
    pivot=rolling.pivot(index=['pool','kind','requested_start','requested_end'],columns='rule',values='net_return');screen=[];rows=[]
    for model in MODELS:
        for (pool,kind),g in pivot.groupby(level=[0,1]):
            delta=g[model]-g[BASE];rows.append(dict(rule=model,pool=pool,horizon=kind,n=len(delta),wins=int(delta.gt(0).sum()),median_increment=delta.median(),q10=delta.quantile(.1),q90=delta.quantile(.9)))
        q=good[good.account.eq('2020至2025')].pivot(index='pool',columns='rule',values='net_return')
        cells=[x for x in rows if x['rule']==model];positive=int((q[model]>q[BASE]).sum());medians=sum(x['median_increment']>=0 for x in cells)
        screen.append(dict(rule=model,nonnegative_median_cells=medians,total_cells=len(cells),positive_old_total_pools=positive,passes_necessary_screen=bool(medians==4 and positive==2)))
    pd.DataFrame(rows).to_csv(OUT/'old_history_rolling.csv',index=False);pd.DataFrame(screen).to_csv(OUT/'necessary_screen.csv',index=False)
    assert not m.duplicated(['pool','rule','account','fee_case']).any()
    checks=dict(new_ledgers=count,events=len(events),signal_before_execution=True,strictly_between_monthly_entries=True,cold_start_filters_prior_month_memory=True,actual_order_quotes_and_fees_checked=True,net_profit_cost_bridge_reconciled=True,no_live_change=True,no_new_OOS=True)
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ['monthly_pool_coverage.csv','monthly_coverage.csv','monthly_exclusions.csv','catalog_audit.csv']:(OUT/name).write_bytes((PREV/name).read_bytes())
    build_report(m,n,pd.DataFrame(screen),pd.DataFrame(rows),pd.DataFrame(bridge),checks)

def build_report(m,n,screen,rolling,bridge,checks):
    std=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];order=[BASE,*MODELS]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for ax,(pool,label) in zip(axes.flat,[('动态全行业','2019起连续'),('2020初固定11类','2020至2025'),('动态全行业','2026年初起'),('动态全行业','2026六月起')]):
        for rule in order:
            g=n[n.pool.eq(pool)&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date')
            ax.plot(g.date,g.value/10000,label=rule)
        ax.set_title(pool+' '+label);ax.legend(fontsize=8);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('趋势失效退出：月度选行业不变，只卖出并留现金\n截至2026-11-13；重复历史研究，不是新增样本外');fig.tight_layout();fig.savefig(OUT/'exit_review.png',dpi=150);plt.close(fig)
    def table(d):
        x=d.copy()
        for c in ['net_return','cagr','volatility','alpha','max_drawdown','median_increment','q10','q90']:
            if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
        for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
        x=x.rename(columns={'pool':'样本池','rule':'规则','account':'独立账户','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日数','fees':'佣金元','exit_orders':'提前退出订单数','fee_case':'费用情景'})
        return x.to_markdown(index=False)
    summary=std[std.account.isin(['2020至2025','近5年','近3年','近1年','2026年初起','2026前五月','2026六月起'])]
    annual=std[std.account.str.contains('逐年独立')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=order)
    passed=screen.loc[screen.passes_necessary_screen,'rule'].tolist()
    text=f'''# 趋势失效退出：行业与黄金分开改良

研究日期2026-11-27。为可比性冻结行情至2026-11-13，不是截至今天。月度行业选择、A、B及黄金入场完全不变；每周末收盘观察，下一交易日收盘只退出，所得留现金，不重新分配给其余ETF，也不在月内买回。本轮新增{checks['new_ledgers']}个资金账本；全部复用旧历史，并非独立样本外。

## 事前固定的三种改动

令复权收盘价为P，\(R_{{i,L}}(t)=P_{{i,t}}/P_{{i,t-L}}-1\)。周末信号日t、下个交易日d，仅当d严格位于本次与下次月度调仓之间才执行：

- 行业退出：对实际持有的每个行业ETF，\(R_{{i,20}}(t)<0\)时全部卖出，其他持仓份额不动。
- 黄金退出：仅当\(R_{{g,20}}(t)<0\land R_{{g,60}}(t)<0\)才卖出。此前“任一窗口失效就退出”的版本曾失败，本轮用双负确认降低来回切换；这仍是探索假设，不是未触碰的验证集。
- 组合版：以上两种规则分别用于对应资产。

20/60沿用原窗口，零有方向含义，但不表示最佳阈值；周频是执行折中，并无最优理论证明。此轮不再搜索止损百分比。未知价格不生成退出，没有下一日真实报价/正成交量则不假装成交；新开账户不继承先前月份的退出记忆。未改变低广度入场，因此六月持续空仓不能凭退出规则创造收益。

## 必要筛选与结论

只用截至2025的旧历史作为筛选：动态/固定行业池×季度起点一/两年窗口，共四格的净收益增量中位数均不负，且2020—2025两池总收益均提高；这只是必要筛选，不是显著性证明，也未要求或保证所有风险指标改善。滚动窗口高度重叠，不能当独立观察。2026用于单列压力，不挽救旧历史失败。

{table(screen)}

通过必要筛选的候选：{'、'.join(passed) if passed else '无'}。未通过的改动不替换简化基线；通过者也仍需执行压力、独立后续时期及风险审核，不能自动实盘化。

## 资金账户结果

目录1870、1848有行情、673行业候选；动态实际71ETF/65指数键/28类/95个月2033观察，固定2020初11类另列。黄金16产品历史选代表。逐期规模与排除原因见附表，未因持仓只选五只而缩窄整个信号池。分类及部分指数身份为静态代理，退市/更名覆盖仍不完备；同指数产品不是独立样本。

2010真实同规则ETF历史不足保留。最早动态2019、固定2020；各区间及各自然年均独立1万元、100份、双边万五每笔最低5元、ETF印花税0、现金不计息、期末不强制清仓。双倍费用万十最低10另列。国债无风险利率按当时可见值，Alpha/Beta相对510300，不是因果Alpha。近五/三/一年按自然年回推。

{table(summary[['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees','exit_orders']])}

完整回撤峰/谷/修复日与时间、实际信号/成交日、全部费用情景见account_metrics.csv。无波动现金夏普不可计算。原基线直接复用上一轮已验证账本，候选重新运行相同账本；没有“新基准”偷换口径。

## 分年度独立本金

{table(annual.reset_index())}

## 旧历史滚动增量

{table(rolling)}

## 具体改善或损失来自哪里

下面按实际资金账本比较，先加回各资产实际佣金得到毛损益变化，再扣额外佣金，与净利润增量严格核对。退出释放资金改变之后整手与资金路径，因此行业和黄金毛变化是实现路径归因，不是互相独立的因果效应；不是纯粹“少付手续费”。

{table(bridge)}

提前卖出后的反弹见post_exit_rebound_audit.csv：只对已执行卖出计算到下个月度成交日的复权价格收益，不参与决策，不代表已约束本金的反事实策略收益。最后不完整月份没有未来标签，不能算无反弹。收益筛选通过也不等于降低所有回撤，须一起看风险指标。

![账户净值对照](exit_review.png)

研究结果不自动改变实盘或每日看板。
'''
    (OUT/'行业与黄金趋势失效退出检验.md').write_text(text,encoding='utf-8')
    print('TREND_FAILURE_EXITS_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
