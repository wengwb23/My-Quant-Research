"""Report complete extended cash accounts, temporal failures, attribution and uncertainty."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_extended_price_history_results'
FULL='全目录分类纠正版';OLD='原720价格需求版'

def table(df,percent=()):
    z=df.copy()
    for c in percent:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'account_nav.parquet');b=pd.read_csv(OUT/'account_asset_bridge.csv');t=pd.read_parquet(OUT/'account_trades.parquet');cv=pd.read_csv(OUT/'monthly_coverage.csv',parse_dates=['entry','signal']);rep=pd.read_parquet(OUT/'industry_representatives.parquet');protocol=json.loads((OUT/'coverage.json').read_text());good=m[m.coverage.eq('complete')].copy()
    execution_audit=[]
    for c,g in t.groupby('code'):
        raw=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{c}.parquet').set_index('date')
        for d in g.date.unique():
            z=g[g.date.eq(d)];valid=bool(raw.at[d,'vol']>0 and raw.at[d,'close']>0 and np.allclose(z.price,raw.at[d,'close']))
            execution_audit.append(dict(code=c,date=d,real_positive_volume_and_close=valid));assert valid,(c,d)
    pd.DataFrame(execution_audit).to_csv(OUT/'actual_execution_quote_audit.csv',index=False)
    proxies={c:pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{c}.parquet').set_index('date').adj_close.sort_index().pct_change(fill_method=None) for c in ['510300.SH','510500.SH','518880.SH']}
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');style=[]
    for (rule,account),g in n[n.scope.eq(FULL)&n.account.isin(['连续2019起','近五年'])].groupby(['rule','account']):
        g=g.sort_values('date').set_index('date');rf=pd.merge_asof(pd.DataFrame({'date':g.index}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct;rf=(1+rf.shift()/100)**(1/252)-1
        z=pd.DataFrame(dict(y=g.value.pct_change(fill_method=None)-rf,market=proxies['510300.SH'].reindex(g.index)-rf,size=proxies['510500.SH'].reindex(g.index)-proxies['510300.SH'].reindex(g.index),gold=proxies['518880.SH'].reindex(g.index)-rf)).iloc[1:];assert z.notna().all().all()
        for factors in [['market'],['market','size','gold']]:
            X=np.column_stack([np.ones(len(z)),z[factors].to_numpy()]);beta=np.linalg.lstsq(X,z.y,rcond=None)[0];res=z.y-X@beta
            row=dict(rule=rule,account=account,model='+'.join(factors),alpha=252*beta[0],R2=1-np.sum(res**2)/np.sum((z.y-z.y.mean())**2),observations=len(z));row.update({f'beta_{f}':beta[j+1] for j,f in enumerate(factors)});style.append(row)
    pd.DataFrame(style).to_csv(OUT/'realized_style_proxies.csv',index=False)
    # Attribution: pre-close holdings earn the day's market PnL; entry-day costs belong to the new rule state.
    attribution=[];uncertainty=[];regime_returns=[]
    for (scope,rule,account),g in n.groupby(['scope','rule','account']):
        if account not in ['连续2019起','近五年','六月起']:continue
        g=g.sort_values('date').copy();fees=t[t.scope.eq(scope)&t.rule.eq(rule)&t.account.eq(account)].groupby('date').fee.sum()
        states=cv[cv.scope.eq(scope)&cv.status.eq('ok')&cv.entry.ge(g.date.min())][['entry','breadth']].rename(columns={'entry':'date'});states['state']=np.where(states.breadth.ge(.7),'高广度','低广度')
        g=pd.merge_asof(g,states[['date','state']],on='date');g['state']=g.state.fillna('等待首建仓');g['price_state']=g.state.shift().fillna('等待首建仓');g['fee']=g.date.map(fees).fillna(0.);g['net']=g.value.diff().fillna(g.value.iloc[0]-10000);g['gross']=g.net+g.fee
        gross=g.groupby('price_state').gross.sum();cost=g.groupby('state').fee.sum()
        for state in sorted(set(gross.index)|set(cost.index)):attribution.append(dict(scope=scope,rule=rule,account=account,state=state,gross_pnl=gross.get(state,0.),fees=cost.get(state,0.),net_pnl=gross.get(state,0.)-cost.get(state,0.)))
    pd.DataFrame(attribution).to_csv(OUT/'regime_account_bridge.csv',index=False)
    rng=np.random.default_rng(20261125)
    for scope in [OLD,FULL]:
        for account in ['近五年','连续2019起']:
            z=n[n.scope.eq(scope)&n.account.eq(account)].pivot(index='date',columns='rule',values='value').sort_index()
            if z.empty:continue
            month=z.groupby(z.index.to_period('M')).last();counts=z.groupby(z.index.to_period('M')).size();month=month[month.index<pd.Period('2026-11')]
            rr=np.log(month/month.shift()).dropna()
            for other,base in [('趋势补黄金','原配置'),('趋势补黄金被动500','趋势补黄金')]:
                d=(rr[other]-rr[base]).to_numpy();N=len(d)
                starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));idx=(starts[:,:,None]+np.arange(6)[None,None,:])%N;boot=d[idx.reshape(5000,-1)[:,:N]].mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975]);uncertainty.append(dict(scope=scope,account=account,comparison=other+' minus '+base,full_months=N,mean_monthly_log_relative=d.mean(),block_months=6,bootstrap_draws=5000,ci025=lo,ci975=hi,selection_adjusted=False))
    pd.DataFrame(uncertainty).to_csv(OUT/'paired_month_uncertainty.csv',index=False)
    # Independent annual accounts, not slices of the long NAV.
    annual=good[good.scope.eq(FULL)&good.account.str.fullmatch(r'\d{4}')].pivot(index='account',columns='rule',values='net_return');annual.to_csv(OUT/'annual_return_comparison.csv')
    comparison=good[good.account.isin(['连续2019起','近五年','近三年','近一年','六月起'])][['scope','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','turnover','rebalance_days','recovery','recovery_trading_days','unrecovered_observation_days']]
    comparison.to_csv(OUT/'window_comparison.csv',index=False,encoding='utf-8-sig')
    coverage=[]
    for scope in [OLD,FULL]:
        c=cv[cv.scope.eq(scope)];r=rep[rep.scope.eq(scope)];tt=pd.read_parquet(OUT/'targets.parquet');tt=tt[tt.scope.eq(scope)]
        coverage.append(dict(scope=scope,valid_months=c.status.eq('ok').sum(),first_signal=str(c.loc[c.status.eq('ok'),'signal'].min().date()),first_entry=str(c.loc[c.status.eq('ok'),'entry'].min().date()),representative_ETFs=r.code.nunique(),selected_ETFs=tt.code.nunique(),min_industries=r.groupby('entry').code.nunique().min(),max_industries=r.groupby('entry').code.nunique().max()))
    pd.DataFrame(coverage).to_csv(OUT/'coverage_summary.csv',index=False)
    bridge5=b[b.scope.eq(FULL)&b.account.eq('近五年')].set_index(['rule','asset'])
    original_stock=bridge5.loc[('原配置','stock')];candidate_stock=bridge5.loc[('趋势补黄金','stock')];candidate_gold=bridge5.loc[('趋势补黄金','gold')]
    gross_stock_change=candidate_stock.gross_pnl-original_stock.gross_pnl;fee_saved=original_stock.fees-candidate_stock.fees-candidate_gold.fees;improvement=candidate_stock.net_pnl+candidate_gold.net_pnl-original_stock.net_pnl
    assert np.isclose(improvement,gross_stock_change+candidate_gold.gross_pnl+fee_saved)
    # Audit price-only removal separately from universe/category expansion.
    alltargets=pd.read_parquet(OUT/'targets.parquet');aa=alltargets[alltargets.scope.eq('原720重建遗留版')].drop(columns='scope').sort_values(['entry','code']).reset_index(drop=True);bb=alltargets[alltargets.scope.eq(OLD)].drop(columns='scope').sort_values(['entry','code']).reset_index(drop=True)
    parity=aa.equals(bb)
    recent_parity=aa[aa.entry.ge('2019-01-01')].reset_index(drop=True).equals(bb[bb.entry.ge('2019-01-01')].reset_index(drop=True))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    colors={'原配置':'#426a9b','趋势补黄金':'#c17b25','趋势补黄金被动500':'#51956c','沪深300半仓黄金半仓':'#8b8b8b'}
    for rule,color in colors.items():
        z=n[n.scope.eq(FULL)&n.account.eq('连续2019起')&n.rule.eq(rule)].sort_values('date');axes[0,0].plot(z.date,z.value/10000,label=rule,color=color,lw=1.4)
        v=np.r_[10000,z.value.to_numpy()];dd=v/np.maximum.accumulate(v)-1;axes[0,1].plot(z.date,dd[1:]*100,label=rule,color=color,lw=1)
    axes[0,0].set_title('扩池连续账户：2019起，每账户初始1万元');axes[0,0].set_ylabel('净值 / 初始本金');axes[0,0].legend(fontsize=8);axes[0,1].set_title('同账户回撤（%）')
    annual[['原配置','趋势补黄金','趋势补黄金被动500']].mul(100).plot.bar(ax=axes[1,0],color=[colors[x] for x in ['原配置','趋势补黄金','趋势补黄金被动500']]);axes[1,0].set_title('每年独立1万元，2026为截至11月13日');axes[1,0].set_ylabel('净收益（%）');axes[1,0].axhline(0,color='gray',lw=.7);axes[1,0].legend(fontsize=8)
    for scope,line_style in [(OLD,'-'),(FULL,'--')]:
        z=n[n.scope.eq(scope)&n.rule.eq('趋势补黄金')&n.account.eq('近五年')].sort_values('date');axes[1,1].plot(z.date,z.value/10000,ls=line_style,label=scope)
    axes[1,1].set_title('同一黄金候选，对ETF池的敏感性');axes[1,1].legend(fontsize=8)
    fig.suptitle('冻结规则的长历史压力检验｜佣金万五最低5元，ETF印花税0｜不是新增样本外');fig.savefig(OUT/'extended_history_review.png',dpi=150);plt.close(fig)
    report=['# 扩大行情后的收益来源与改良检验','',
    '## 本轮结论','',
    '候选并未变成“穿越行情的A”。扩池后，近五年仍受益于弱市减仓和黄金承接，但近三年及2019年以来的总收益未持续胜过原配置。被动小额调仓过滤提供小幅执行改善，不能解决选行业或反转判断本身的问题。实盘规则与每日看板均未改。','',
    '## 固定了什么，改变了什么','',
    'A的沪深300与“中证500减沪深300”双因子、252/60日平均斜率、两个20日持续窗口、广度70%、选五行业、强势30/25/20/15/10%、低波20%以及次月首交易日收盘执行均未重新寻优。黄金候选只在低广度分支将每只原ETF权重乘T=(1[R20>0]+1[R60>0])/2；余量在当期最活跃且合格的现货黄金ETF20日及60日收益都正时补黄金，否则留现金。代表先按此前20日成交额选，再检查收益。','',
    '两个有意区分的样本口径：原720元数据价格需求版；全1870目录中按既有行业关键词优先映射的境内股票ETF价格需求版。行业分类、指数名称仍用当前静态资料，未宣称恢复了真实历史分类。全目录版同时扩大产品、调整行业识别优先级并规范同指数别名，因此不是纯粹“增加产品数”的单变量试验。两版都保留同样历史价格、流动性和回归要求，不把海外、跨境混合指数当纯A股。','',
    f'另检查了旧程序中未实际参与排序的vov、turn20和异常换手齐全要求。移除后，原720版全部目标是否与遗留重建版完全相同：{parity}；2019年以后的目标是否相同：{recent_parity}。差异出现在2014—2015部分已可计算月份，没有补齐主要缺月。遗留版114个有效月份均复现归档目标。它不是本轮近期收益改善来源，也没有解决早期ETF稀缺问题。','',
    '全目录关键词映射审计发现“上海/深圳证券交易所”中的“证券”会误归证券行业，以及“非银行金融”会误归银行。保留全目录价格需求版作错误映射对照，另建全目录分类纠正版：先删交易所机构词，非银行金融先归金融类别；不按历史收益修改分类。正文图和逐年表使用纠正版，完整指标保留纠正前结果。原版策略和归档均未覆盖修改。','',
    '## 实际覆盖与早期限制','',
    f'目录{protocol["catalog"]}只，具行情文件{protocol["catalog_with_quote_files"]}只；初步境内股票价格候选{protocol["domestic_stock_price_candidates"]}只，纠正前按行业和跨境排除后可分类候选{protocol["industry_classifiable_full"]}只，分类纠正后{protocol.get("industry_classifiable_corrected","见目录审计")}只。目录含已退市产品，并按当时上市/退市日期筛选。日线冻结于2026-11-13，本次没有声称已更新至11月25日。','',table(pd.DataFrame(coverage)),'',
    '这28个组是沿用的行业/主题代理类别，不是严格互斥的官方一级行业。材料、新能源、金融地产等持仓仍可能共享成分股与经济风险；五只产品不等于五份独立风险。分类纠正消除了已发现的明显文字误判，但不能代替逐时点成分与行业归属审计。','',
    '早期只有5—11个合格行业，近年约27—28个。同样叫70%广度，5行业时最小步长20个百分点、28行业时约3.57个百分点；早期低波选五只甚至接近全池持有。跨时期不只是市场行情变化，可投资集合和广度测量也在变化，不能把它们当成完全相同实验条件。下一步比较收益机制时应增加共同历史行业集合对照，并接受更小覆盖的代价。','',
    '扩池后2019年起月度信号连续完整；2010—2013无法产生足够合格行业，2014—2018亦有缺月。第二基准ETF历史、252日预热、流动性以及可交易行业数量均限制早期覆盖。原720版2019年仍缺1个月，所以其连续2019账户明确列数据不足。**不能把缺信号视为主动空仓，也不靠放宽门槛、代理回填或补零制造十多年完整收益。**实际账户只运行信号完整的年度/窗口，早期不足结果在完整指标表保留。','',
    '逐月ETF/行业数量与排除状态见monthly_coverage.csv，逐年见annual_coverage.csv；catalog_audit.csv记录目录分类、是否缺行情及排除标记。行业代表按当时20日成交额选取并去重，今天多只同指数产品不算多个独立行业观察。更多产品、重复窗口和增加旧数据均不等于更多独立样本外。','',
    '## 逐年独立账户','',table(annual.reset_index(),annual.columns),'',
    '## 四档与补充窗口','',table(comparison[['scope','rule','account','net_return','sharpe','beta','max_drawdown','fees']],['net_return','max_drawdown']),'',
    '2010请求档保留为数据不足。连续2019账户仅作为明确命名的可执行补充，不能替代2010请求档。各窗口从零持仓等待区间内首次月度执行，不继承长账户；因此年度收益不能机械相乘复原连续账户。','',
    '## 赚钱来自哪里','',
    '第一层是实际账本：股票涨跌/份额折算与分红、黄金涨跌、佣金；account_asset_bridge.csv逐项相加精确等于净利润。第二层是风险暴露：趋势过滤显著降低股票平均投入，黄金补位增加黄金风险，剩余现金不赚行情收益。第三层才是信号信息：更少亏损可能来自少冒风险，不能自动解释为A预测能力增强。高广度时仍是原A/动量分支，本次没有单独证明双因子残差比普通动量更有信息。','',
    f'纠正版近五年候选比原配置多赚{improvement:.2f}元，精确拆成：股票毛利润变化{gross_stock_change:+.2f}元 + 黄金毛利润{candidate_gold.gross_pnl:+.2f}元 + 节约佣金{fee_saved:+.2f}元。候选平均股票投入约{candidate_stock.average_weight:.1%}，原配置约{original_stock.average_weight:.1%}；候选平均黄金约{candidate_gold.average_weight:.1%}。这首先是风险预算和资产配置的改变，不是A变成了更强的预测器。','',
    table(b[b.scope.eq(FULL)&b.account.isin(['连续2019起','近五年'])],['average_weight']),'',
    '### 实际风险风格代理','',table(pd.DataFrame(style),['alpha']),'',
    '单市场模型：r策略−rf=α+βm(r300−rf)+ε；三代理模型再加入(r500−r300)和(r黄金−rf)。按同日已实现收益解释风险暴露，α均年化，未用于选参数。这不是Barra官方模型，500减300不是纯Size，仍混合行业、估值、流动性等差异；黄金代理用518880复权收益。加入代理后Alpha降低，仅说明其中部分收益与这些风险共同变化，不能由一次线性回归断言因果或完全剥离风格。','',
    '与原配置相比，“股票毛收益之差 + 黄金毛收益之差 + 节约佣金”是精确的历史利润变化分解；但换了黄金或费用后，本金和整手数量会改变后续股票利润。不能把这部分资金路径变化当成额外选股能力。强弱状态贡献在regime_account_bridge.csv中另列：收盘切换当日的持有收益归旧状态，费用归新状态。高广度利润不是A的独立因果贡献，低广度利润也包含该阶段整个市场和资产价格变化。','',
    '简单对照不支持“随便配一半黄金即可”：同篮子股金各半、沪深300股金各半的近一年和2026年均可能明显亏损；而长期有时又很强。它们提供风险配置参照，没有与候选严格匹配动态股票/黄金暴露，也不能当作选股Alpha检验。此前去掉黄金趋势过滤后，五年更高但一年及2026显著恶化的失败结果继续有效，本轮没有据五年结果改成无条件黄金。','',
    '## 不确定性与过拟合','',table(pd.DataFrame(uncertainty),['mean_monthly_log_relative','ci025','ci975']),'',
    '对自然月对数相对收益做6个月循环分块、5000次重采样；统一排除窗口首月（完整与否均如此），并排除最后未完的2026年11月。表中区间为“平均月度对数相对收益”的描述性区间，不是总收益区间。它未校正此前大量研究、池子选择和规则筛选，不能当作正式显著性证明；配对时间仍高度相关。本轮有17个池×配置/执行组合（包括3个只改变执行的组合和纠正前分类对照），均留存结果，未只展示优胜组合。','',
    '## 本轮进一步改善的边界','',
    '继续保留已知的被动500元过滤作为执行候选：仅旧仓与新仓均为正、前后规定权重相同、所需调整额严格小于500元时跳过；新开仓、清仓、主动权重变化不跳过。这减少了最低5元佣金对小额再平衡的侵蚀。扩池前后和不同窗口检验见上表，但部分年份仍可能略差，不是理论最优阈值。它不会让弱市产生原本不存在的收益。','',
    '因此改良分成两层：可以继续固定“原选择不动、弱市减少绝对下跌仓位、谨慎黄金承接”的研究候选；执行层再叠加已冻结的小额被动过滤。暂不自动替换S001。要争取更高总收益，真正未解决的是：如何在2019/2020及2024那样的反弹里恢复股票参与，同时不退回2022及2026弱市损耗。下一轮应事先固定单一恢复规则和失败判据，而不是继续叠加可调阈值。','',
    '更有价值的验证顺序：先按相同股票/黄金投入比较行业选择，做同池随机行业排序或等风险对照；再研究弱市转强的恢复过程；最后只用规则冻结后的未来数据判断是否升级。扩大旧历史是压力检验，不能补办真正样本外。','',
    '## 账户口径与可复核资料','',
    f'共完成{len(good)}个独立现金账户。初始各1万元、100份整手、买卖万五佣金且每笔最低5元，ETF印花税0；现金不计息、不虚构期末清仓。现金非负、逐日盈亏与净资产变化一致，已持有期间复权跳变均与已核实分红/折算匹配。执行必须有当日原始收盘价；持有日价格缺口另表审计。两个纠正版扩池近一年主账户逐日与未改动参考账本完全一致。','',
    '所有正式指标保留在account_metrics.csv：收益=期末/10000−1；年化按365.25自然日；日收益标准差×√252为波动；夏普使用滞后已知的中国1年国债收益率换算日无风险收益；Alpha、Beta来自策略日超额收益对沪深300ETF日超额收益回归，Alpha日截距×252。该Alpha只控制单一市场，不是已排除规模、行业、动量和黄金风险的纯能力。未把国债收益率取零，也未把未修复回撤填成零天。换手=(累计买卖成交额)/(2×平均净资产)，调仓日排除首建仓，频率另按年列。收益包括首日佣金，跨日风险统计不把首日佣金误作前一日收益。','',
    '原始ETF行情/分红来自本地Tushare仓库data/etf_full_history_2010；国债数据来自历史中债1年曲线缓存data/china_cgb_1y.parquet和etf_dashboard_backtest_results/rates.parquet。股金各半等控制同样支付真实佣金和整手限制。原收盘成交假设仍可能低估真实滑点、溢价和执行障碍；本轮未声称消除这些问题。','',
    '![扩展历史与逐年结果](extended_history_review.png)','',
    '[完整账户指标](account_metrics.csv) · [逐年比较](annual_return_comparison.csv) · [股票黄金费用账本](account_asset_bridge.csv) · [市场状态贡献](regime_account_bridge.csv) · [逐月覆盖](monthly_coverage.csv) · [逐年覆盖](annual_coverage.csv) · [分类纠正明细](classification_corrections.csv) · [复权审计](held_action_audit.csv) · [账户核验](account_checks.json)']
    (OUT/'扩大行情检验与收益机制.md').write_text('\n'.join(report),encoding='utf-8')
    print('REPORT',OUT/'扩大行情检验与收益机制.md');print('complete_accounts',len(good),'same_legacy_price_targets',parity)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
