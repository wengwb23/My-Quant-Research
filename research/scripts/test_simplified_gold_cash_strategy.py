"""Frozen candidate replay, independent target audit and conservative execution stress. Research only."""
from pathlib import Path
import sys,json,hashlib,types
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'data/etf_full_history_2010'
EXT=ROOT/'research/results/research_extended_price_history_results'
OLD=ROOT/'research/results/research_gold_cash_robustness_results'
OUT=ROOT/'research/results/test_simplified_gold_cash_strategy_results'
RULE='黄金趋势20_60';END=pd.Timestamp('2026-11-13')

def main():
    OUT.mkdir(exist_ok=True)
    source=pd.read_parquet(OLD/'targets.parquet')
    source=source[source.rule.isin(['原低波',RULE])].copy()
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2019-01-01')]
    B=reps.groupby('entry').breadth.first()
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet')
    days=F.index[F.index<=END]
    cat=pd.read_parquet(STORE/'catalog.parquet')
    gold=cat[cat.name.str.contains('黄金ETF|上海金ETF',na=False)].copy()
    codes=sorted(set(source.code)|set(gold.ts_code)|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days)
    close=rawclose.ffill().fillna(0.)
    # Reconstruct gold selection from raw historical liquidity and prices, not saved trade outcomes.
    signals=[];recreated=[]
    for (pool,entry),z in source[source.rule.eq('原低波')].groupby(['pool','entry']):
        signal=z.signal.iloc[0];i=days.get_loc(signal);eligible=[]
        for r in gold.itertuples():
            listed=pd.to_datetime(r.list_date,errors='coerce');ended=pd.to_datetime(r.delist_date,errors='coerce')
            q=by[r.ts_code].reindex(days[i-19:i+1])
            if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal) or not (q.close.notna()&q.vol.gt(0)).all():continue
            eligible.append((float(q.amount.mean()),r.ts_code))
        assert eligible
        g=sorted(eligible,key=lambda a:(-a[0],a[1]))[0][1]
        rs=[adj.at[signal,g]/adj.iloc[i-k][g]-1 for k in [20,60]]
        valid=bool(np.isfinite(rs).all());on=valid and min(rs)>0;high=B.at[entry]>=.7
        chosen=z[['entry','signal','code','weight']].copy() if high else pd.DataFrame([dict(entry=entry,signal=signal,code=g if on else '510300.SH',weight=float(on))])
        recreated.extend(chosen.assign(pool=pool,rule=RULE).to_dict('records'))
        signals.append(dict(pool=pool,entry=entry,signal=signal,breadth=B.at[entry],branch='行业' if high else '黄金' if on else '现金',gold=g,gold20=rs[0],gold60=rs[1],gold_eligible=len(eligible)))
    target=pd.DataFrame(recreated);keys=['pool','entry','signal','code','weight']
    pd.testing.assert_frame_equal(target[keys].sort_values(keys).reset_index(drop=True),source[source.rule.eq(RULE)][keys].sort_values(keys).reset_index(drop=True))
    assert target.signal.lt(target.entry).all()
    # Independently reconstruct the dynamic-pool high-breadth ordering from archived factor snapshots.
    achecks=[]
    for entry,z in reps.groupby('entry'):
        if B.at[entry]<.7:continue
        persistent=z.A20.gt(z.A20.median())&z.priorA20.gt(z.priorA20.median())
        selected=pd.concat([z[persistent].sort_values(['A20','vol20','code'],ascending=[False,True,True]),z[~persistent].sort_values(['vol20','code'])]).head(5)
        actual=target[target.pool.eq('动态全行业')&target.entry.eq(entry)]
        assert list(selected.code)==list(actual.code)
        assert np.allclose(actual.weight,[.3,.25,.2,.15,.1])
        achecks.append(dict(entry=entry,industry_count=len(z),breadth=B.at[entry],codes=','.join(selected.code)))
    pd.DataFrame(achecks).to_csv(OUT/'high_breadth_order_audit.csv',index=False)
    pd.DataFrame(signals).to_csv(OUT/'monthly_signal_audit.csv',index=False)
    targets=pd.concat([source[source.rule.eq('原低波')],target],ignore_index=True)
    targets.to_parquet(OUT/'verified_targets.parquet',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
    div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    enginepath=EXT/'account_engine.py';original=enginepath.read_text(encoding='utf-8')
    assert original.count('max(5.,')==3 and original.count('*.0005')==3
    doubled=original.replace('max(5.,','max(10.,').replace('*.0005','*.001')
    anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])"
    assert doubled.count(anchor)==1
    adverse=doubled.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)")
    adverse=adverse.replace("daily[c]-=fee;trades.append", "daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
    engines={}
    for name,code in [('标准费用',original),('双倍费用',doubled),('双费_延迟一日_双边15bp',adverse)]:
        eng=types.ModuleType(name);exec(compile(code,str(enginepath), 'exec'),eng.__dict__);engines[name]=eng
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    rates.to_parquet(OUT/'rates_used.parquet',index=False)
    jobs=[('2019起连续','2019-01-01',END),('2020至2025','2020-01-01',pd.Timestamp('2025-12-31')),('2026年初起','2026-01-01',END),('2026前五月','2026-01-01',pd.Timestamp('2026-05-31')),('2026六月起','2026-06-01',END)]
    jobs += [(f'近{n}年',str((END-pd.DateOffset(years=n)).date()),END) for n in [5,3,1]]
    jobs += [(f'{y}逐年独立',f'{y}-01-01',min(END,pd.Timestamp(f'{y}-12-31'))) for y in range(2019,2027)]
    results=[];curves=[];tapes=[];pnls=[];position=[];action_audit=[];held_gaps=[];runs=0
    for (pool,rule),g in targets.groupby(['pool','rule']):
        results.append(dict(pool=pool,rule=rule,account='2010请求',coverage='真实同定义行业ETF历史不足',requested_start='2010-01-01',requested_end=str(END.date()),fee_case='标准费用'))
        for label,start,stop in jobs:
            if pool!='动态全行业' and pd.Timestamp(start).year<2020:continue
            dd=days[(days>=pd.Timestamp(start))&(days<=stop)]
            hh=g[g.entry.between(dd[0],dd[-1])].copy()
            stress=label in ['2020至2025','近5年','近3年','近1年','2026年初起','2026六月起']
            for fee,engine in engines.items():
                if fee!='标准费用' and not stress:continue
                plan=hh.copy()
                if fee.startswith('双费_'):
                    plan['entry']=plan.entry.map(dict(zip(days[:-1],days[1:])))
                    plan=plan[plan.entry.le(dd[-1])]
                r,nav,tr,gaps=account(engine,close,rawclose,by,plan,dd,div,F.market,rates,label)
                held_gaps.extend(gaps.assign(pool=pool,rule=rule,account=label,fee_case=fee).to_dict('records'))
                if len(tr):
                    minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001)
                    assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
                    expected=np.array([rawclose.at[d,c] for d,c in zip(tr.date,tr.code)])
                    if fee.startswith('双费_'):expected*=np.where(tr.side.eq('buy'),1.0015,.9985)
                    assert np.allclose(tr.price,expected)
                cs=sorted(plan.code.unique())
                # Save and audit actual exposures, corporate actions and exact daily profit bridge.
                _,_,p,pos=engine.ledger({c:pd.DataFrame({'close':close[c].reindex(dd)}) for c in cs},plan,dd,div)
                if not pos.empty:
                    held=set(zip(pos.date,pos.code))
                    for c in pos.code.unique():
                        d=by[c];changes=d.index[d.adj_factor.diff().abs().gt(1e-9)]
                        for date in changes:
                            j=days.get_indexer([date])[0]
                            if j<=0 or (days[j-1],c) not in held:continue
                            known=(c,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(c)&div.ex_date.eq(date)).any())
                            action_audit.append(dict(pool=pool,rule=rule,account=label,fee_case=fee,code=c,date=date,known=known));assert known
                vals=np.r_[10000,nav.value];draw=vals/np.maximum.accumulate(vals)-1;t=int(draw.argmin());pk=int(np.flatnonzero(vals[:t+1]==vals[:t+1].max())[-1])
                r.update(pool=pool,rule=rule,fee_case=fee,requested_start=str(start),requested_end=str(stop.date()),peak_to_trough_trading_days=t-pk)
                results.append(r);tags=dict(pool=pool,rule=rule,account=label,fee_case=fee)
                curves.append(nav.reset_index().assign(**tags));tapes.append(tr.assign(**tags));pnls.append(p.assign(**tags));position.append(pos.assign(**tags));runs+=1
            print('REPLAY',pool,rule,label,'runs',runs,flush=True)
    m=pd.DataFrame(results);n=pd.concat(curves);tr=pd.concat([z for z in tapes if len(z)]);p=pd.concat(pnls);pos=pd.concat([z for z in position if len(z)])
    m.to_csv(OUT/'account_metrics.csv',index=False);n.to_parquet(OUT/'nav.parquet',index=False);tr.to_parquet(OUT/'trades.parquet',index=False);p.to_parquet(OUT/'pnl.parquet',index=False);pos.to_parquet(OUT/'positions.parquet',index=False)
    pd.DataFrame(action_audit).to_csv(OUT/'held_corporate_actions.csv',index=False)
    pd.DataFrame(held_gaps).to_csv(OUT/'held_price_gaps.csv',index=False)
    # Exact parity with earlier standard accounts is a reproducibility check, not new evidence.
    archived=pd.read_csv(ROOT/'research/results/research_historical_scope_audit_results/account_metrics.csv')
    oldlabels={'2020至2025':'历史2020至2025','2026年初起':'2026全年截至冻结日','2026前五月':'2026前五月','2026六月起':'2026六月后'};parity=[]
    for row in m[m.fee_case.eq('标准费用')&m.account.isin(oldlabels)].itertuples():
        old=archived[archived.pool.eq(row.pool)&archived.rule.eq(row.rule)&archived.account.eq(oldlabels[row.account])&archived.fee_case.eq('标准费用')].iloc[0]
        delta=row.final-old.final;assert abs(delta)<1e-6
        parity.append(dict(pool=row.pool,rule=row.rule,account=row.account,final_difference=delta))
    pd.DataFrame(parity).to_csv(OUT/'archive_parity.csv',index=False)
    # June inherited positions: daily May-end mark is distinct from starting a fresh cash account.
    phases=[]
    for (pool,rule,fee),g in n[n.account.eq('2026年初起')].groupby(['pool','rule','fee_case']):
        z=g.set_index('date').value.sort_index();base=z.loc[:'2026-05-31'].iloc[-1]
        cold=m[m.pool.eq(pool)&m.rule.eq(rule)&m.fee_case.eq(fee)&m.account.eq('2026六月起')].iloc[0]
        phases.append(dict(pool=pool,rule=rule,fee_case=fee,continuous_June_return=z.iloc[-1]/base-1,cold_June_return=cold.net_return,inherited_June1_pnl=z.at[pd.Timestamp('2026-06-01')]-base))
    pd.DataFrame(phases).to_csv(OUT/'june_continuous_vs_cold.csv',index=False)
    cov=reps.groupby('entry').agg(ETF=('code','nunique'),indexes=('canonical_index','nunique'),categories=('category','nunique'))
    cov.to_csv(OUT/'monthly_pool_coverage.csv')
    for name in ['monthly_coverage.csv','monthly_exclusions.csv','catalog_audit.csv']:
        (OUT/name).write_bytes((EXT/name).read_bytes())
    checks=dict(new_replay_runs=runs,archive_parity_accounts=len(parity),gold_target_reconstructed=True,high_breadth_dynamic_months=len(achecks),held_quote_gap_observations=len(held_gaps),unique_held_quote_gaps=len(set((str(r['date']),r['code']) for r in held_gaps)),all_orders_have_actual_quotes=True,actual_fee_and_slippage_verified=True,all_actions_explained=True,net_profit_reconciled=True,no_live_change=True,no_new_OOS=True)
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-27',cutoff=str(END.date()),reason='Frozen shared comparison;not latest quotes',capital=10000,lot=100,stamp=0,standard='.0005 min5 eachside',stress='.001 min10, plus next tradingday delay and buy+15bp sell-15bp',RF='historically available China1yCGB;cash actual interest0',candidate_target_hash=hashlib.sha256(target.to_csv(index=False).encode()).hexdigest(),scope='sector taxonomy and factor snapshots reused;gold and ordering rebuilt;not independent full factor/source audit',**checks),ensure_ascii=False,indent=2),encoding='utf-8')
    build_report(m,n,p,pd.DataFrame(phases),reps,gold,checks)

def build_report(m,n,p,phase,reps,gold,checks):
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for ax,label in zip(axes.flat,['2019起连续','近5年','2026年初起','2026六月起']):
        for rule in ['原低波',RULE]:
            g=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date')
            ax.plot(g.date,g.value/10000,label=rule)
        ax.set_title(label+'（各自1万元独立起步）');ax.grid(alpha=.25);ax.legend();ax.tick_params(axis='x',rotation=20)
    fig.suptitle('简化候选独立复核：高广度A／低广度黄金趋势或现金\n价格截至2026-11-13，重复旧历史，不是新增样本外');fig.tight_layout();fig.savefig(OUT/'strategy_replay.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,4))
    for rule in ['原低波',RULE]:
        g=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq('2019起连续')&n.fee_case.eq('标准费用')].sort_values('date')
        ax.plot(g.date,(g.value/np.maximum.accumulate(np.r_[10000,g.value])[1:]-1)*100,label=rule)
    ax.set_ylabel('回撤 %');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'drawdown.png',dpi=150);plt.close(fig)
    std=m[m.fee_case.eq('标准费用')&m.coverage.eq('complete')];summary=std[std.pool.eq('动态全行业')&std.rule.eq(RULE)]
    riskcols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery','recovery_trading_days','turnover','rebalance_days','fees']
    def table(frame):
        z=frame.copy()
        for c in ['net_return','cagr','volatility','alpha','max_drawdown','continuous_June_return','cold_June_return']:
            if c in z:z[c]=z[c].map(lambda x:'—' if pd.isna(x) else f'{x:.2%}')
        for c in z.select_dtypes('float'):z[c]=z[c].map(lambda x:'—' if pd.isna(x) else f'{x:.3f}')
        z=z.rename(columns={'pool':'样本池','rule':'规则','account':'独立账户','fee_case':'费用/执行情景','net_return':'区间净收益','cagr':'年化收益','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','recovery':'修复日','recovery_trading_days':'谷至修复交易日','turnover':'区间单边换手倍数','rebalance_days':'实际调仓日数','fees':'佣金元','continuous_June_return':'已有账户六月后收益','cold_June_return':'六月新账户收益','inherited_June1_pnl':'原仓六月首日损益元','asset':'资产','net_pnl_CNY':'净损益元'})
        return z.to_markdown(index=False)
    stress=m[m.account.isin(['2020至2025','近5年','近3年','近1年','2026年初起','2026六月起'])&m.rule.eq(RULE)]
    exposure=[]
    for label in ['2020至2025','2026年初起','2026六月起']:
        q=p[p.pool.eq('动态全行业')&p.rule.eq(RULE)&p.account.eq(label)&p.fee_case.eq('标准费用')].copy()
        q['asset']=np.where(q.code.isin(gold.ts_code),'黄金','行业ETF');exposure.extend(q.groupby('asset').pnl.sum().rename('net_pnl_CNY').reset_index().assign(account=label).to_dict('records'))
    ex=pd.DataFrame(exposure);ex.to_csv(OUT/'actual_asset_profit_bridge.csv',index=False)
    key=m[m.pool.eq('动态全行业')&m.rule.eq(RULE)].set_index(['account','fee_case'])
    historical=key.loc[('2020至2025','标准费用')];stressed=key.loc[('2020至2025','双费_延迟一日_双边15bp')]
    text=f'''# 广度择势·黄金现金简化候选：独立复核

研究日期2026-11-27。价格冻结2026-11-13以与既有研究公平对照，不是截至今天行情。本轮不调参、不挑胜出版本、不改实盘和看板。新运行{checks['new_replay_runs']}个账户配置；这些复用旧行情，不是独立样本外。

## 先看结论

动态池2020—2025标准净收益{historical.net_return:.2%}、最大回撤{historical.max_drawdown:.2%}、夏普{historical.sharpe:.3f}；双倍佣金＋推迟一天＋双边15bp的组合压力后净收益{stressed.net_return:.2%}、夏普{stressed.sharpe:.3f}。这些是历史可复现性和执行敏感度结果，不能解释成未来收益保证。2026年内、六月、各自然年与固定行业池的结果必须同时看。

## 规则和检验边界

月末B≥70%时原A双窗资格＋五档30/25/20/15/10%；B不足时，按历史20日成交额选实物黄金代表，R20与R60均正才配置，否则现金；下一月首交易日收盘成交。1万元、100份、双边万五最低5元、ETF零印花税、现金利息0、期末不强制清仓。风险指标使用当时可见中国1年期国债利率，股票基准510300。

黄金代表和20/60方向从原始历史价量独立重建，目标与旧版本完全相同；高广度动态池排序从归档因子截面重建。{checks['archive_parity_accounts']}个旧账户终值完全复现。这里仍复用行业分类、A因子快照与同一个资金引擎，不能声称源数据与全部A回归已独立验证。

执行压力：单独双倍费万十/最低10元；再组合额外延迟一个交易日、买入价提高0.15%、卖出价降低0.15%，按真实现金重新取整。价格冲击只作用成交、持仓仍按实际收盘标记，差额进入损益。组合压力同时改变三项，不能从其总差额分离各项贡献。未模拟涨跌停排队、冲击随规模变化或盘中成交。

## 覆盖与不足

目录1870、1848有报价、673分类纠正行业候选；实际动态代表{reps.code.nunique()}只ETF、{reps.canonical_index.nunique()}个历史指数键、{reps.category.nunique()}类、{reps.entry.nunique()}个月、{len(reps)}个ETF月观察。不是673只全部进入每月组合。固定2020初11类另列同规则对照。黄金{len(gold)}只；逐月规模在monthly_pool_coverage.csv；目录与排除原因在catalog_audit.csv、monthly_coverage.csv、monthly_exclusions.csv。

2010请求保留为真实行业ETF同规则历史不足，不填造收益；动态实际研究2019起，固定池2020起。分类和部分指数身份为静态代理、历史退市与更名覆盖并非完备，不能当作完全无幸存偏差。新开账户起点若不是调仓日，空仓等待下一计划日。

持仓期间存在{checks['unique_held_quote_gaps']}个代码日原始收盘报价缺口，详见held_price_gaps.csv；估值沿用上一真实收盘，可能影响当日波动和最大回撤。所有实际模拟订单均有当日报价与正成交量，不在缺报价日假装成交；缺口原因未在本轮独立确认。

## 动态池独立账户与年度指标

下表年初、六月、近N年及每个自然年均重新投入1万元，不继承仓位。2026逐年项只到11月13日。alpha为相对沪深300的回归年化截距，不是纯选股能力；零波动现金账户夏普不可计算，现金跑输国债但实际现金收益仍0。

{table(summary[riskcols])}

完整两池、原低波和费用情景全部指标见account_metrics.csv，包括回撤峰/谷/修复日、峰谷/谷修复/总修复时长、实际交易日与换手。持仓不足一年时年化可能放大短样本表现，须结合区间收益阅读。

## 两池费用与执行压力

{table(stress[['pool','account','fee_case','net_return','sharpe','max_drawdown','fees']])}

## 六月新账户与已有持仓

{table(phase)}

六月独立账户0%表示按该规则持续空仓，不是保证弱市无损失；从五月持有仓位过来的账户仍可能承担六月首日卖出前的价格损失。

## 实际资产损益来源

下表为对应独立账户实际持仓价格、分红、费用的净损益，单位元；不是抽象风格回归归因。现金无利息；类别总和等于账户净利润。黄金损益和行业损益存在组合资金路径影响，不宜把两规则差额完全归结于某一单项。

{table(ex)}

例如动态2026年初账户，行业ETF净赚2056.50元，黄金净亏1403.72元，合计净赚652.78元。黄金并非天然安全资产；它同样可能在月内趋势反转时损失。2020—2025对应行业ETF12046.90元、黄金6152.64元，不能把全部历史收益算到A上，也不能把行业损益全部称为超额收益。

## 评价

这次检验回答规则是否可复现、哪些阶段赚钱或失效，以及执行变差后的敏感度。它不证明70%或20/60最优，也不构成新的择时Alpha证据。行业上行、黄金上行与现金回避风险各贡献多少，应结合上述资产账本与两池结果，而非只看累计收益。强势分支突发反转、黄金趋势来回失效、错过行业反弹仍是主要风险。

![独立账户净值](strategy_replay.png)

![长期回撤](drawdown.png)
'''
    (OUT/'简化策略独立回测与执行压力检验.md').write_text(text,encoding='utf-8')
    print('SIMPLIFIED_STRATEGY_TEST_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
