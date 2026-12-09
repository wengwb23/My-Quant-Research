"""Explain frozen candidate PnL and selection risk; no new signal optimization."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import ledger
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'research/results'
SOURCE=BASE/'research_low_breadth_gold_reentry_results'
OUT=BASE/'audit_low_breadth_gold_sources_results'
STORE=ROOT/'data/etf_full_history_2010'
RULES=['原配置','月初趋势预算','月初趋势补黄金']


def trial_audit():
    records=[]
    for family in ['position_budget','defensive_budget','reentry_budget','gold_reentry']:
        r=BASE/f'research_low_breadth_{family}_results'
        t=pd.read_parquet(r/'targets.parquet')
        exfile=r/'planned_exposure.csv'
        ex=pd.read_csv(exfile if exfile.exists() else r/'monthly_exposure.csv',parse_dates=['entry'])
        if 'buy_only' not in ex:ex['buy_only']=False
        flags=ex.drop_duplicates(['pool','rule','entry']).set_index(['pool','rule','entry']).buy_only
        for (pool,rule),g in t.groupby(['pool','rule']):
            z=g[['entry','code','weight']].sort_values(['entry','code']).copy()
            z['entry']=z.entry.dt.strftime('%Y-%m-%d');z['weight']=z.weight.round(12)
            z['buy_only']=[bool(flags.get((pool,rule,pd.Timestamp(d)),False)) for d in z.entry]
            digest=hashlib.sha256(z.to_csv(index=False,float_format='%.12f').encode()).hexdigest()
            records.append(dict(family=family,pool=pool,rule=rule,target_plan_hash=digest))
    a=pd.DataFrame(records);a.to_csv(OUT/'trial_manifest.csv',index=False)
    return dict(named_family_pool_rules=len(a),unique_target_plans=a.target_plan_hash.nunique(),
                unique_plans_by_pool=a.groupby('pool').target_plan_hash.nunique().to_dict(),
                not_independent_trials=True,earlier_research_trials_not_counted=True)


def main():
    OUT.mkdir(exist_ok=True)
    trials=trial_audit()
    metrics=pd.read_csv(SOURCE/'metrics.csv')
    expected=pd.read_parquet(SOURCE/'daily_nav.parquet')
    targets=pd.read_parquet(SOURCE/'targets.parquet')
    targets=targets[targets.rule.isin(RULES)].copy()
    codes=sorted(set(targets.code)|{'510300.SH','510500.SH','518880.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{code}.parquet') for code in codes],ignore_index=True)
    raw=raw.drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet')
    all_days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values()
    marks=raw.pivot(index='date',columns='ts_code',values='close').reindex(all_days).ffill()
    adjusted=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(all_days)
    asset_returns=adjusted[['510300.SH','510500.SH','518880.SH']].pct_change(fill_method=None)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
    div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date)
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    assert not div.duplicated(['ts_code','ex_date']).any()
    SPLITS[('512040.SH','20231011')]=2.
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    known=pd.merge_asof(pd.DataFrame({'date':all_days}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf=(1+known.shift()/100)**(1/252)-1
    contributions=[];exposures=[];regressions=[];daily=[];checks=[];asset_year=[]
    jobs=metrics[metrics.cost.eq('standard')&metrics.rule.isin(RULES)&metrics.window.ne('2010请求')]
    for job in jobs.itertuples():
        days=all_days[(all_days>=pd.Timestamp(job.start))&(all_days<=pd.Timestamp(job.end))]
        t=targets[targets.pool.eq(job.pool)&targets.rule.eq(job.rule)&targets.entry.between(days[0],days[-1])]
        prices={c:pd.DataFrame({'close':marks[c].reindex(days).fillna(0.)}) for c in t.code.unique()}
        nav,trades,pnl,pos=ledger(prices,t,days,div)
        wanted=expected[expected.pool.eq(job.pool)&expected.rule.eq(job.rule)&expected.cost.eq('standard')&expected.window.eq(job.window)].set_index('date').value.reindex(days)
        assert np.allclose(nav.value,wanted,atol=1e-6),(job.pool,job.rule,job.window)
        assert np.isclose(trades.fee.sum(),job.fees)
        pnl['asset']=np.where(pnl.code.eq('518880.SH'),'gold','equity')
        trades['asset']=np.where(trades.code.eq('518880.SH'),'gold','equity')
        pos['asset']=np.where(pos.code.eq('518880.SH'),'gold','equity')
        quantity=pos.pivot(index='date',columns='code',values='shares').reindex(days).fillna(0.)
        entitlements={'gold':0.,'equity':0.}
        for event in div[div.ex_date.between(days[0],days[-1])&div.ts_code.isin(quantity.columns)].itertuples():
            i=days.get_loc(event.ex_date)
            if i>0:
                asset='gold' if event.ts_code=='518880.SH' else 'equity'
                entitlements[asset]+=float(quantity.at[days[i-1],event.ts_code]*event.div_cash)
        value_by_asset=pos.groupby(['date','asset']).value.sum().unstack().reindex(days).fillna(0.).reindex(columns=['equity','gold'],fill_value=0.)
        weights=value_by_asset.div(nav.value,axis=0)
        cash_weight=(nav.cash+nav.receivable)/nav.value
        assert np.allclose(weights.sum(axis=1)+cash_weight,1.,atol=1e-10)
        for asset in ['equity','gold']:
            net=float(pnl.loc[pnl.asset.eq(asset),'pnl'].sum())
            fees=float(trades.loc[trades.asset.eq(asset),'fee'].sum())
            dividends=entitlements[asset]
            contributions.append(dict(window=job.window,pool=job.pool,rule=job.rule,asset=asset,
                net_pnl=net,fees=fees,gross_pnl=net+fees,dividends=dividends,price_and_split_pnl=net+fees-dividends,
                average_endofday_weight=weights[asset].mean()))
        contributions_for_job=contributions[-2:]
        assert np.isclose(sum(z['net_pnl'] for z in contributions_for_job),nav.value.iloc[-1]-10000.,atol=1e-6)
        exposures.append(dict(window=job.window,pool=job.pool,rule=job.rule,stock_weight=weights.equity.mean(),gold_weight=weights.gold.mean(),cash_and_receivable_weight=cash_weight.mean()))
        byday=pnl.groupby(['date','asset']).pnl.sum().unstack().reindex(index=days,columns=['equity','gold'],fill_value=0.).fillna(0.)
        for asset in ['equity','gold']:
            for date,value in byday[asset].items():daily.append(dict(window=job.window,pool=job.pool,rule=job.rule,date=date,asset=asset,net_pnl=value))
        if job.window=='近五年':
            for (year,asset),g in pnl.groupby([pnl.date.dt.year,'asset']):
                fees=float(trades.loc[trades.date.dt.year.eq(year)&trades.asset.eq(asset),'fee'].sum())
                asset_year.append(dict(pool=job.pool,rule=job.rule,year=int(year),asset=asset,net_pnl=g.pnl.sum(),fees=fees,gross_pnl=g.pnl.sum()+fees))
        r=nav.value.pct_change(fill_method=None)
        data=pd.DataFrame({'y':r-rf.reindex(days),'market':asset_returns['510300.SH'].reindex(days)-rf.reindex(days),
                           'size_proxy':(asset_returns['510500.SH']-asset_returns['510300.SH']).reindex(days),
                           'gold':asset_returns['518880.SH'].reindex(days)-rf.reindex(days)}).iloc[1:].dropna()
        for name,cols in [('market',['market']),('market_size',['market','size_proxy']),('market_size_gold',['market','size_proxy','gold'])]:
            x=np.column_stack([np.ones(len(data)),data[cols]]);b=np.linalg.lstsq(x,data.y,rcond=None)[0]
            residual=data.y.to_numpy()-x@b
            row=dict(window=job.window,pool=job.pool,rule=job.rule,model=name,observations=len(data),alpha_ann=b[0]*252,
                     r_squared=1-np.sum(residual**2)/np.sum((data.y-data.y.mean())**2))
            row.update({c+'_beta':float(v) for c,v in zip(cols,b[1:])});regressions.append(row)
        checks.append(dict(window=job.window,pool=job.pool,rule=job.rule,full_daily_nav_match=True,pnl_reconciles=True))
        print('ATTRIBUTION',job.window,job.pool,job.rule,flush=True)
    c=pd.DataFrame(contributions);c.to_csv(OUT/'asset_contributions.csv',index=False)
    pd.DataFrame(exposures).to_csv(OUT/'actual_average_exposure.csv',index=False)
    pd.DataFrame(regressions).to_csv(OUT/'explanatory_regressions.csv',index=False)
    pd.DataFrame(daily).to_parquet(OUT/'daily_asset_pnl.parquet',index=False)
    pd.DataFrame(asset_year).to_csv(OUT/'continuous_fiveyear_calendar_pnl.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'ledger_checks.csv',index=False)
    bridges=[]
    for (window,pool),g in c.groupby(['window','pool']):
        for candidate,reference in [('月初趋势预算','原配置'),('月初趋势补黄金','原配置'),('月初趋势补黄金','月初趋势预算')]:
            new=g[g.rule.eq(candidate)].set_index('asset');old=g[g.rule.eq(reference)].set_index('asset')
            stock=float(new.at['equity','gross_pnl']-old.at['equity','gross_pnl'])
            gold=float(new.at['gold','gross_pnl']-old.at['gold','gross_pnl'])
            fee=float(old.fees.sum()-new.fees.sum());delta=float(new.net_pnl.sum()-old.net_pnl.sum())
            assert np.isclose(stock+gold+fee,delta,atol=1e-6)
            bridges.append(dict(window=window,pool=pool,candidate=candidate,reference=reference,
                stock_gross_change=stock,gold_gross_change=gold,fees_saved=fee,net_improvement=delta))
    b=pd.DataFrame(bridges);b.to_csv(OUT/'improvement_bridges.csv',index=False)
    boot=[]
    for pool in ['原行业池','广指数池']:
        paths=expected[expected.pool.eq(pool)&expected.window.eq('近五年')&expected.cost.eq('standard')&expected.rule.isin(['原配置','月初趋势补黄金'])].pivot(index='date',columns='rule',values='value')
        ends=paths.groupby(paths.index.to_period('M')).last()
        monthly=np.log(ends/ends.shift())
        # Dec2021-Oct2026 are full calendar months, final Nov2026 is partial and omitted.
        monthly=monthly.loc[(monthly.index>=pd.Period('2021-12'))&(monthly.index<=pd.Period('2026-10'))].dropna()
        diff=(monthly['月初趋势补黄金']-monthly['原配置']).to_numpy();n=len(diff)
        rng=np.random.default_rng(20261125)
        ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
        sample=diff[ix].mean(axis=1);lo,hi=np.quantile(sample,[.025,.975])
        boot.append(dict(pool=pool,months=n,mean_monthly_log_relative=diff.mean(),block_months=6,
                         bootstrap_low=lo,bootstrap_high=hi,not_selection_adjusted=True))
    pd.DataFrame(boot).to_csv(OUT/'monthly_relative_block_uncertainty.csv',index=False)
    coverage=json.loads((SOURCE/'coverage.json').read_text());coverage.update(attribution_ledgers=len(checks),trial_audit=trials,no_new_account_rule=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    write_report(c,b,pd.DataFrame(regressions),pd.DataFrame(exposures),pd.DataFrame(boot),coverage)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    z=b[b.pool.eq('原行业池')&b.window.isin(['近五年','2022独立','2024独立','2026六月'])&b.candidate.eq('月初趋势补黄金')&b.reference.eq('原配置')].set_index('window')
    z[['stock_gross_change','gold_gross_change','fees_saved']].rename(columns={'stock_gross_change':'股票毛贡献变化','gold_gross_change':'黄金毛贡献','fees_saved':'节省佣金'}).plot.bar(figsize=(11,5),title='改良来源：候选减原版｜实际账本金额（元）')
    plt.axhline(0,color='gray',lw=.8);plt.xticks(rotation=0);plt.tight_layout();plt.savefig(OUT/'improvement_sources.png',dpi=160);plt.close()
    print(b[b.pool.eq('原行业池')&b.window.eq('近五年')].to_string(index=False));print(json.dumps(trials,ensure_ascii=False));print(pd.DataFrame(boot).to_string(index=False))


def write_report(c,b,reg,exposure,boot,coverage):
    text=['# 黄金趋势候选：过拟合风险与收益来源审计','',
          '2026-11-25整理，沿用2026-11-13冻结数据，不产生新买卖规则、不改S001或看板。本轮做实际日账本归因与统计选择风险审查；年化/回撤等账户指标仍以原冻结完整回测为准，不借归因再挑参数。','',
          '## 核心判断','',
          '存在明显过拟合与选择偏差风险；尚无真正新增样本外证明。规则有经济含义、计算不使用未来报价、账本正确，均不排除反复探索后的选优偏差。本轮不编造一个“过拟合概率”，因为完整历史尝试数、相关性和选择过程无法可靠计量。','',
          '## 账本的精确分解','',
          '记G_S为股票ETF价格/份额折算损益加现金分红权益，G_G为黄金ETF对应毛损益，C为实际佣金。现金收益为0，故V_T−10000=G_S+G_G−C。原版没有黄金；候选减原版满足ΔV=(G_S新−G_S旧)+G_G新+(C旧−C新)。下表逐项能与期末金额勾稽。','',
          b[b.pool.eq('原行业池')&b.window.isin(['近五年','近三年','近一年','2022独立','2023独立','2024独立','2025独立','2026独立','2026六月'])].to_markdown(index=False,floatfmt='.2f'),'','单位元，所有区间各自一万元起始。股票毛损益变化不仅含股票投入时点和数量，也包括黄金获利/省费改变后续资金、整手和股票份额的路径，不能全部叫选股Alpha。归因顺序不唯一，表中是固定的实际资产类别加总桥接，不是唯一经济因果分解。','',
          '## 各类资产原始贡献','',c[c.pool.eq('原行业池')&c.window.isin(['近五年','2022独立','2024独立','2025独立','2026独立','2026六月'])].to_markdown(index=False,floatfmt='.4f'),'','dividends按除息日、除息前实际份额确认，分红到账不重复记收益；price_and_split_pnl为剔除分红后的价格及份额折算价值变化。平均持仓是各日收盘实际权重，不是目标权重。','',
          '## 实际风险暴露','',exposure[exposure.pool.eq('原行业池')&exposure.window.isin(['近五年','近三年','近一年','2022独立','2026六月'])].to_markdown(index=False,floatfmt='.5f'),'','低股票仓位会减少下跌损失，也减少反弹机会；黄金本身仍承担价格风险，现金不能凭空赚钱。夏普提升可能来自波动下降和组合效应，不能自动等同预测能力上升。','',
          '## 解释性回归','',reg[reg.pool.eq('原行业池')&reg.window.eq('近五年')].to_markdown(index=False,floatfmt='.5f'),'','market是510300复权收益减同日已知国债日收益，size_proxy是510500减510300，gold是518880复权收益减同一国债日收益。带截距OLS，alpha_ann为日截距乘252。此处是同日历史解释，未作预测；全期系数是平均线性暴露，不代替时变实际仓位。加入变量后R²自然可能提高，不能据此宣称新的预测优势；残差Alpha仍可能含行业、风格、非线性和估计误差。','',
          '## 规则选择本身也会拟合','', '```json',json.dumps(coverage['trial_audit'],ensure_ascii=False,indent=2),'```','',
          '按四阶段所有保存目标和回补标记去重得到不同目标计划数；它们高度相关，不是独立试验数，更没包含原策略和更早的研究。月份/成本/近五三一年报表也不能算成独立样本。20/60固定不代表完全未调参：选择趋势票数、黄金条件、是否回补、用日还是周、何种ETF池，都是模型选择自由度。',
          '黄金是看过弱市与现金预算失败后加入，回补是看过2024反弹代价后加入，最后按旧历史保留较好的候选。这一自适应研究路径会使被保留方案的回测表现偏乐观。对应方法论见[回测过拟合概率研究](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)与[Deflated Sharpe Ratio](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)。没有完整尝试档案，不用随意指定试验数算一个看似精确的DSR或PBO。','',
          '## 月度相对收益的不确定性','',boot.to_markdown(index=False,floatfmt='.6f'),'','仅取近五年账户的2021-12至2026-10完整自然月，d_m=log(1+r黄金候选,m)−log(1+r原,m)，6个月循环区块5000次。均值和区间为每月对数相对收益，不是年度策略收益；最后不完整11月不纳入。区间没有校正规则选优，仍属探索性，不能用它宣称正式显著。','',
          '## 已有反证','',
          '近五年原池候选107.59%对原95.61%，但近三年93.91%对107.43%、近一年18.90%对23.31%；广指数池近五年91.11%对98.92%。年度留一仅用2020—2025完整年：平均年度收益差约+2.44个百分点，去2025后只+0.38个百分点，去2024后+6.16个百分点。这不是删除一年重跑连续策略的收益。不同结论依赖阶段和池，无法据此确认跨市场形态的稳定优势。',
          '手续费加倍仍改善部分原池区间，只说明费用不是唯一解释；76组旧账本核对排除了一些实现错误，不解决统计选择、退市覆盖、市场状态漂移和未来成交问题。更多ETF没有增加同等数量的独立行情周期。','',
          '## 收紧后的研究判断','',
          '已经解释清楚一部分历史改善：股票暴露下降、替代资产价格收益、费用减少与复利/整手路径共同作用。尚未证明：20/60票数最优，黄金双正过滤优于其他持有方式，收益可跨池延续，以及未来仍能获得同样差额。不能将“机制说得通”当成“收益能持续”的证明。',
          '下一步应锁定候选和比较方法，只用此前未观察的后续数据检验；旧年份再切分仍是稳健性诊断。若继续做旧样本分析，优先拆黄金持有本身与黄金择时的贡献、同股票暴露对照和风险溢价，避免再挑一个旧样本最好阈值。无需因此重启或修改每日看板中的前向模块。','',
          '## 覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
          '来源与上轮一致：原元数据720、原目标61ETF；广池来源467ETF/358指数名称组，黄金目录8只、按历史流动性最终选518880。ETF品种数不等于独立周期。2010档88个月原目标缺失，不做归因或完整长期结论；本轮归因只复现已有可比区间，没有缩小信号池挑赢家。','',
          '![改善来源](improvement_sources.png)','',
          '[精确金额桥接](improvement_bridges.csv) · [股票黄金及分红贡献](asset_contributions.csv) · [五年连续账户按年贡献](continuous_fiveyear_calendar_pnl.csv) · [实际仓位](actual_average_exposure.csv) · [回归暴露](explanatory_regressions.csv) · [规则清单](trial_manifest.csv) · [账本核对](ledger_checks.csv) · [原账户完整指标](../research_low_breadth_gold_reentry_results/metrics.csv)']
    (OUT/'黄金候选的过拟合与收益来源审计.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
