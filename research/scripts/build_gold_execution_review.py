"""Account-level cost bridge, allocation drift and independent-of-March execution checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_gold_execution_integration import ROOT,STORE,REF,OUT,BASE,CAP,MODELS
from research_etf_frozen_validation import SPLITS,ROUNDING

def table(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown','net_increment','median_increment','max_abs_target_weight_error']:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'样本池','rule':'规则','execution':'执行','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'佣金元','net_increment':'净收益增量','median_increment':'增量中位数','capital':'本金元'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet');pnl=pd.read_parquet(OUT/'pnl.parquet');drift=pd.read_csv(OUT/'allocation_drift.csv');skips=pd.read_csv(OUT/'skipped_requests.csv');quarter=pd.read_csv(OUT/'quarterly_old_start_accounts.csv');size=pd.read_csv(OUT/'capital_sensitivity_accounts.csv');check=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    keys=['pool','rule','account','fee_case','execution'];assert not m.duplicated(keys).any();last=n.sort_values('date').groupby(keys).tail(1).merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(last.value,last.final);profits=pnl.groupby(keys).pnl.sum().reset_index().merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(profits.pnl,profits.final-10000,atol=1e-6)
    # Compare actual fee changes with the remaining gross path contribution, not just return subtraction.
    k=['pool','rule','account','fee_case'];q=m[m.coverage.eq('complete')].pivot(index=k,columns='execution',values=['net_return','fees','orders','max_drawdown','sharpe'])
    bridge=pd.DataFrame(index=q.index);bridge['net_increment']=q.net_return['过滤被动500']-q.net_return['严格调仓'];bridge['net_increment_CNY']=bridge.net_increment*10000;bridge['fee_saving_CNY']=q.fees['严格调仓']-q.fees['过滤被动500'];bridge['other_gross_path_CNY']=bridge.net_increment_CNY-bridge.fee_saving_CNY;bridge['orders_saved']=q.orders['严格调仓']-q.orders['过滤被动500'];bridge['drawdown_change']=q.max_drawdown['过滤被动500']-q.max_drawdown['严格调仓'];bridge=bridge.reset_index();bridge.to_csv(OUT/'cost_vs_path_bridge.csv',index=False)
    x=quarter.pivot(index=['pool','rule','years','requested_start','requested_end'],columns='execution',values=['net_return','fees','max_drawdown','orders']);r=pd.DataFrame(index=x.index);r['net_increment']=x.net_return['过滤被动500']-x.net_return['严格调仓'];r['fee_saving']=x.fees['严格调仓']-x.fees['过滤被动500'];r['drawdown_change']=x.max_drawdown['过滤被动500']-x.max_drawdown['严格调仓'];r['orders_saved']=x.orders['严格调仓']-x.orders['过滤被动500'];r=r.reset_index();r.to_csv(OUT/'quarterly_start_pairs.csv',index=False)
    roll=r.groupby(['pool','rule','years']).agg(windows=('net_increment','size'),wins=('net_increment',lambda s:int(s.gt(1e-9).sum())),losses=('net_increment',lambda s:int(s.lt(-1e-9).sum())),ties=('net_increment',lambda s:int(s.abs().le(1e-9).sum())),median_increment=('net_increment','median'),worst_increment=('net_increment','min'),best_increment=('net_increment','max'),worse_drawdown=('drawdown_change',lambda s:int(s.lt(-1e-9).sum()))).reset_index();roll.to_csv(OUT/'quarterly_start_summary.csv',index=False)
    sz=size.pivot(index=['pool','rule','account','capital'],columns='execution',values=['net_return','fees','max_drawdown']);szpairs=pd.DataFrame(index=sz.index);szpairs['net_increment']=sz.net_return['过滤被动500']-sz.net_return['严格调仓'];szpairs['fee_saving_CNY']=sz.fees['严格调仓']-sz.fees['过滤被动500'];szpairs['drawdown_change']=sz.max_drawdown['过滤被动500']-sz.max_drawdown['严格调仓'];szpairs=szpairs.reset_index();szpairs.to_csv(OUT/'capital_sensitivity_pairs.csv',index=False)
    # Reconstruct strict monthly post-trade shares, with exactly the same known split rounding.
    targets=pd.read_parquet(REF/'targets.parquet');targets=targets[targets.rule.isin(MODELS)&targets.pool.isin(['实盘归档池','全目录动态池'])]
    cs=sorted(set(targets.code));raw={c:pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').close for c in cs};strict_drift=[]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    splitdates={}
    for (code,date),ratio in SPLITS.items():splitdates.setdefault(pd.Timestamp(date),[]).append((code,ratio,ROUNDING.get((code,date),0)))
    labels=['历史截至2025','近5年','近3年','近1年','2026年内']
    for (pool,rule,label),g in n[n.execution.eq('严格调仓')&n.fee_case.eq('标准费用')&n.pool.isin(['实盘归档池','全目录动态池'])&n.account.isin(labels)].groupby(['pool','rule','account']):
        g=g.sort_values('date');hh=targets[targets.pool.eq(pool)&targets.rule.eq(rule)&targets.entry.between(g.date.min(),g.date.max())];monthly={d:z for d,z in hh.groupby('entry')};tt=tr[tr.pool.eq(pool)&tr.rule.eq(rule)&tr.account.eq(label)&tr.execution.eq('严格调仓')&tr.fee_case.eq('标准费用')];tradeby={d:z for d,z in tt.groupby('date')};quant={c:0 for c in set(hh.code)}
        for row in g.itertuples():
            for code,ratio,mode in splitdates.get(row.date,[]):
                if quant.get(code,0):
                    value=quant[code]*ratio;quant[code]=int(np.floor(value) if mode==1 else np.ceil(value) if mode==2 else round(value))
            if row.date in tradeby:
                for trade in tradeby[row.date].itertuples():quant[trade.code]=quant.get(trade.code,0)+int(trade.shares)
            if row.date not in monthly:continue
            actual={c:q*float(raw[c].at[row.date]) for c,q in quant.items() if q};assert np.isclose(sum(actual.values())+row.cash+row.receivable,row.value,atol=1e-6)
            target=dict(zip(monthly[row.date].code,monthly[row.date].weight));errors={c:abs(actual.get(c,0.)/row.value-target.get(c,0.)) for c in set(actual)|set(target)};maxcode=max(errors,key=errors.get) if errors else None;err=errors.get(maxcode,0.)
            strict_drift.append(dict(pool=pool,rule=rule,account=label,fee_case='标准费用',entry=row.date,execution='严格调仓',max_abs_target_weight_error=err,cash_weight=row.cash/row.value,error_code=maxcode,error_target_weight=target.get(maxcode,0.),error_actual_weight=actual.get(maxcode,0.)/row.value,one_lot_value_CNY=float(raw[maxcode].at[row.date])*100 if maxcode else 0.,account_NAV_CNY=row.value,actual_ETF_count=sum(q>0 for q in quant.values()),target_ETF_count=sum(w>0 for w in target.values())))
    all_drift=pd.concat([drift,pd.DataFrame(strict_drift)],ignore_index=True);all_drift.to_csv(OUT/'allocation_drift_with_strict_reference.csv',index=False)
    dr=all_drift[all_drift.fee_case.eq('标准费用')&all_drift.account.isin(labels)].groupby(['pool','rule','account','execution']).max_abs_target_weight_error.max().reset_index();dr.to_csv(OUT/'allocation_drift_summary.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for ax,(pool,label) in zip(axes.flat,[('实盘归档池','历史截至2025'),('实盘归档池','2026年内'),('全目录动态池','历史截至2025'),('全目录动态池','2026年内')]):
        for rule in MODELS:
            for execution in ['严格调仓','过滤被动500']:
                v=n[n.pool.eq(pool)&n.rule.eq(rule)&n.account.eq(label)&n.execution.eq(execution)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(v.date),v.value/10000,label=rule+' '+execution,linestyle='-' if execution=='严格调仓' else '--')
        ax.set_title(pool+' '+label);ax.legend(fontsize=8);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('执行层合成：保持目标选择，只过滤小额被动再平衡\n价格冻结2026-11-13；旧历史验证，非新增样本外');fig.tight_layout();fig.savefig(OUT/'execution_integration.png',dpi=150);plt.close(fig)
    check.update(saved_curve_final_accounts_verified=len(last),profit_accounts_verified=len(profits),strict_share_reconstruction_matches_nav=True,quarter_start_accounts=len(quarter),capital_accounts=len(size),capital10000_matches_primary=True)
    (OUT/'checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    std=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];core=std[std.pool.eq('实盘归档池')&std.account.isin(['2020至2025','近5年','近3年','近1年','2026年内'])]
    detail=pd.DataFrame(strict_drift);detail.to_csv(OUT/'strict_allocation_granularity.csv',index=False)
    oldcommon=bridge[bridge.account.eq('共同2022至2025')&bridge.fee_case.eq('标准费用')];wins=int(oldcommon.net_increment.gt(0).sum())
    math=r'''设原目标份额为 \(N^*\)，现有份额为N，执行参考价P，本期和上期规定权重分别为 \(w^{new},w^{old}\)。只有

$$N>0,\quad N^*>0,\quad |w^{new}-w^{old}|<10^{-10},\quad 0<|N^*-N|P<500$$

时暂缓这一笔被动调整。500元整仍执行；首次建仓、完全退出和主动权重变化不拦截。上期权重指上期规定目标，不是事后实际持仓权重，不能把多月漂移误认为新的目标。初始持仓记忆为空，不能继承账户起点前的持仓。

500元来自此前固定的 \(5\text{元}/1\%\) 费用容忍度；1%是执行偏好，并非最优收益理论。费用翻倍时仍固定500元，未顺着测试调整到1000元。'''
    text=rf'''# 黄金现金策略执行层合成：少换手是否仍有增量

研究日期2026-11-27，行情继续冻结2026-11-13。先前黄金限仓改善集中于2026三月，本轮不再更换黄金公式，而验证此前E003执行候选能否与黄金现金模块合成。新增{check['new_unique_cash_ledgers']}个主账户、272个错开起点账户、72个规模账户；重复起止或市场阶段不能当独立样本外。实盘、S001和看板未改。

## 本轮判断

500元过滤可保留为小额执行候选，但目前是很小的成本改善，不是新的稳定收益因子。实盘池2020—2025黄金限仓版收益237.06%→237.32%，终值多25.90元，其中省费15元；2026收益17.37%→17.61%，多24.20元，省费5元。黄金现金基线的旧总收益只增加3元。夏普和回撤并非所有区间改善。

近三年黄金限仓版增加610.73元，其中省费只有14.53元，其他596.20元来自仓位、复利和整手路径；把本金改为3万、10万后，该区间增量分别约0.032、0.030个百分点，而1万元为6.107个百分点。这不能作为稳定超额收益宣传。旧季度起点多数窗口完全没有变化，少数窗口变差，条件胜率也含重复行情，不能把10/10共同池增量当10个独立证据。

## 1. 单独检验执行，不改选行业和黄金信号

2×2对照：黄金现金基线/仅黄金联合预算 × 严格调仓/过滤被动500。原A、广度70%、五档行业、黄金20/60双正、历史流动性代表及月度时间完全不变。不增加风险预测模型或择时门槛。

{math}

所有黄金风险规定权重改变仍按原策略执行；过滤不能阻止黄金风险减仓。减少订单不必然提高收益：原计划再平衡可能赚到钱，保留旧份额可能放大偏离或错过上涨；实际买卖还受现金和100份限制。

## 2. 实盘归档池的合成结果

{table(core[['rule','execution','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','orders','fees']])}

2020—2025截止早于2026三月，可用于检查执行增量是否独立于这次黄金事件。近三年/近五年仍包含同一黄金行情，不是另两次独立确认。黄金限仓本身的稀少事件限制继续保留。

## 3. 旧共同日期、收益来源与费用

共同2022—2025五池两规则中，过滤净收益提高{wins}/10个组合，池和规则高度重叠，不解释为十次独立检验：

{table(oldcommon)}

实盘归档池损益拆解：

{table(bridge[bridge.pool.eq('实盘归档池')&bridge.fee_case.eq('标准费用')&bridge.account.isin(['2020至2025','近3年','2026年内'])])}

净增量=真实省下佣金＋其他毛持仓路径差额。后者混合实际仓位漂移、后续本金、100份取整及现金，不是A信息增强或纯择时能力。尤其近三年若增量远大于省费，不能把全部收益宣传成降低无效换手。

## 4. 错开建仓日期，旧行情单独验证

两个主要池、两套规则，2020-01到2024-01共17个季度起点，各自1/2年，全部结束不晚于2025。每个账户独立1万元，首日若非月初则等下一计划日；严格与过滤同日期，272个实际配置。窗口重叠，不能当独立市场，零增量单列：

{table(roll)}

完整每个窗口收益、年化、波动、夏普、Alpha/Beta、回撤修复、换手和调仓在quarterly_old_start_accounts.csv；配对差额在quarterly_start_pairs.csv。该检查不是选择最好起点，更不删除失败窗口。

## 5. 本金与整手敏感度

基准仍1万元。3万、10万元仅做诊断，佣金和500元门槛不随本金放大；并不建议用户增加资金。均用真实整手和5元最低佣金执行，然后只为统计将净值和成交金额等比例归一化，实际终值、费用恢复原人民币数；1万元结果与主账户逐项核对：

{table(szpairs[szpairs.pool.eq('实盘归档池')])}

同一门槛对应不同相对仓位偏差，结果未必跨本金稳定。不能在看到结果后为每种本金另挑门槛。全量账户指标与原始人民币费用见capital_sensitivity_accounts.csv。

## 6. 目标偏离与执行代价

对严格账户由真实交易和拆分记录重建月后份额，持仓市值＋现金＋未到账红利与净值核对；过滤账户直接取实际账本持仓。偏差为调仓后单ETF实际净值占比与规定目标的最大绝对差，包含严格规则本来就存在的整手/费用偏离：

{table(dr[dr.pool.eq('实盘归档池')])}

省费可能伴随更大的目标偏离，不能以收益改善自动认定风险更低。skipped_requests.csv中的“请求次数”不等于订单减少数，因为省费及现金路径也会改变以后交易；真实订单数以主指标为准。额外保留全部skipped_requests.csv及allocation_drift_with_strict_reference.csv。

## 7. 覆盖、成本和限制

沿用源全目录1870、1848有行情、673行业候选；动态历史2018六月起73只行业代表/67指数键/28类/102个月，实盘归档池2020起68只信号ETF/62原标识/28类/83月。另有2020/2021/2022初11/14/19类固定池，向后测试、共享全动态广度；不新挑少数ETF。当前原始分类、指数身份和退市更名覆盖仍有限，池之间重叠，黄金也多为同一底层市场。

2010请求保留为策略数据不足，固定池尚未定义的近五年请求不倒填。全部主账户独立1万元、100份、双边万五/最低5元、ETF印花税0、现金实际利息0、期末不强制清仓。Sharpe及Alpha用当时可见1年期中国国债；基准510300，混合资产Alpha不是纯A。双倍费用万十/最低10元实际重算，门槛固定500，未重新寻优：

{table(m[m.coverage.eq('complete')&m.fee_case.eq('双倍费用')&m.account.eq('历史截至2025')][['pool','rule','execution','net_return','sharpe','max_drawdown','fees']])}

本轮未给新执行组合重跑延迟一天/15bp压力，旧严格策略压力结果不能套用。每笔实际成交都要求报价与正成交量，持仓报价缺口另列；原公司行动沿用已核对的参考账本。没有增加当前最新行情，因此不是新增样本外。

## 8. 更值得继续改良的执行问题

在实盘归档池2026年初独立1万元账户的2026-03-02，黄金目标57.66%，100份一手价值1141.70元，按原预算向下取整后实际黄金仅48.41%、现金51.59%，单项目标偏离9.25个百分点。该偏离在严格调仓时就存在，不能归因于500元过滤；过滤版本同期最大偏离约9.32个百分点。细节见strict_allocation_granularity.csv。此处是当时历史回放，不是当前买入建议。

资金变大后整手误差通常减小；本次3万和10万元账户的黄金限仓相对未限仓黄金基线，今年仍有约6.39、6.56个百分点收益改善。因此不能把黄金风控本身的全部效果归为取整；高度依赖1万元的，是某些窗口被动过滤带来的额外大收益。

下一步应研究整数手数与理论权重的差异，以及同标的执行产品的交易单位、流动性和成本约束，而不是先再加市场因子。若多买一手会突破既定风险预算，就不能仅为更接近权重而多买；也不能为了低价格未经检验地换成跟踪标的不同或流动性不足的ETF。这是后续研究方向，本轮没有生成新的整数配置策略或改变实盘份额。

![合成净值对照](execution_integration.png)
'''
    (OUT/'黄金现金执行层合成与起点敏感度检验.md').write_text(text,encoding='utf-8');print('GOLD_EXECUTION_REVIEW_READY',flush=True)

if __name__=='__main__':main()
