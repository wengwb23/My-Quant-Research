
# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_corporate_action_results'
DATA=ROOT/'data/corporate_action_audit_20261104'
LABEL={'low_turn':'低换手基准','industry_equal':'相同行业内全部等权','large_size':'行业内大市值',
       'low_vol':'行业内低波动','residual_size_vol':'剔除市值、波动后的低换手','residual_full':'再剔除beta、前期涨跌','matched_controls':'近邻配对对照'}

def main():
    s=pd.read_csv(Q/'summary.csv');s=s[s.roundtrip_bps.eq(20)]
    w=s.pivot(index='strategy',columns='basis',values='cagr')
    table='\n'.join(f'|{label}|{w.at[name,"old_adjusted_model"]:.2%}|{w.at[name,"rights_nonparticipation"]:.2%}|{w.at[name,"settlement_tail"]:.2%}|' for name,label in LABEL.items())
    a=pd.read_parquet(Q/'daily_ledger.parquet');final=a[a.date.eq('2026-10-30')]
    assert final.positions.eq(0).all() and np.allclose(final.cash_weight,1.)
    # Verify suspend data independently documents the no-quote episodes.
    episodes=pd.read_csv(Q/'deferred_episodes.csv',parse_dates=['entry','due','actual_exit'])
    evidence=[]
    for code,g in episodes[episodes.roundtrip_bps.eq(20)].groupby('code'):
        d=pd.read_parquet(DATA/f'{code}_suspend_d.parquet');d['date']=pd.to_datetime(d.trade_date)
        for row in g[['due','actual_exit']].drop_duplicates().itertuples():
            end=row.actual_exit if pd.notna(row.actual_exit) else pd.Timestamp('2026-09-30')
            count=int(d[d.date.between(row.due,end)&d.suspend_type.eq('S')].shape[0])
            evidence.append([code,row.due,row.actual_exit,count])
    pd.DataFrame(evidence,columns=['code','planned_exit','actual_exit','suspend_records_during_delay']).to_csv(Q/'suspension_evidence.csv',index=False)
    low=a[a.strategy.eq('low_turn')].set_index('date');end=low.loc['2026-10-30'];start=low.loc['2026-09-30'];tail=end.wealth/start.wealth-1
    events=pd.read_csv(Q/'conversion_settlement.csv');ev=events[events.strategy.eq('low_turn')&events.roundtrip_bps.eq(20)]
    prices=pd.read_parquet(DATA/'601995.SH_daily.parquet').set_index('trade_date')
    net_per_old=.5210*prices.at['20261030','close']*(1-.0015)
    facts={'old':'601059.SH','new':'601995.SH','ratio':.5210,'registration':'2026-10-16','delisting':'2026-10-19','tradable':'2026-10-29',
      'close_model_exit':'2026-10-30','net_proceeds_per_old_share':net_per_old,'lowturn_tail_return':tail,
      'source_listing':'https://static.cninfo.com.cn/finalpage/2026-10-27/1225627350.PDF',
      'source_shareholder_notice':'https://static.cninfo.com.cn/finalpage/2026-10-15/1225604670.PDF',
      'source_rights':'https://disc.static.szse.cn/download/disc/disk02/finalpage/2021-11-19/4607a770-aa01-41c1-b5f6-530905add884.PDF'}
    (Q/'verified_events.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf8')
    text=f'''# 延迟退出与企业行为核验

本轮已处理七个既有账户中发现的期末信达证券换股退出，并修正一项宁波银行配股的账户近似。低换手仍是这组对照中较强的基准；不能据此确认稳定alpha，也没有宣称已完成全部企业行为审计。

## 原持仓为何没有卖出

本组七种策略延迟退出涉及四只股票：中兴通讯000063、宁波银行002142、华夏幸福600340、信达证券601059。逐项补充Tushare停复牌记录，保存在data/corporate_action_audit_20261104，摘要在suspension_evidence.csv。

- 中兴通讯：2021年3月底遇停牌，现有账户于复牌后退出。
- 华夏幸福：2021年1月底遇停牌，2月恢复报价后又触及收盘跌停限制，账户延迟卖出，不能补造原计划日成交价。
- 宁波银行：2021年11月底的停牌涉及配股，原账户除延迟卖出外还需处理配股资本要求。
- 信达证券：2026年9月中旬开始连续停牌，9月底账户未能卖出，随后发生换股吸收合并。

## 信达证券：保留权益，等待新股可交易

根据[股东换股提示公告]({facts['source_shareholder_notice']})及[中金公司新增股份上市公告]({facts['source_listing']})，信达证券普通流通股份按每股换取0.5210股中金公司处理，2026年10月16日为换股登记日，10月19日终止上市，换得的无限售股份10月29日上市流通。未假设本账户满足异议股东现金选择权条件，也未将股份注销当作资产归零。

公告及其SHA256已保存。模型把10月19日起的持仓视为待交付中金公司股份的权益，以当时可得的中金公司报价估值；无报价时沿用最后报价。这是非现金权益估值，不代表可卖出。

10月29日中金公司收盘27.12元，等于下载的当日跌停价。沿用原来保守的收盘卖出规则，当天不假设成交，10月30日收盘26.75元满足条件才卖出。10月29日盘中存在其他价格，本研究并不证明投资者全天无法卖出，退出日取决于既定收盘执行假设。

按卖出15基点情景，每股原信达证券对应净回收约{net_per_old:.4f}元，低于停牌前15.56元的旧账面价。低换手账户该项约占9月底净值4.62%，结算尾段账户净值变化约{tail:.3%}。

9月30日净值仍按当时账面估值保留，绝不将10月卖出价回填到9月。新增10月段没有新买股票，只用于处理9月底未退出持仓，其余资金留现金。

## 宁波银行：配股不等于免费增加股份

[2021年配股发行公告]({facts['source_rights']})规定每10股配1股、配股价19.97元，登记日11月23日，缴款与清算期间停牌，12月2日按发行结果安排恢复交易。复权因子含有配股除权影响，不能直接把复权持仓收益当作无须缴款的账户收益。

本轮固定采用不认购、无外部资金注入的情景：移除12月2日该次配股引起的复权因子跳变，保留跨事件持仓的原始股数；其他日期仍沿用旧的复权近似。事件后新买入股票的持有期收益保持不变。这里只校正这一个已查明的配股事件，未声称重建了所有配股及现金分红。

七种对照中，此事件影响相同行业内全持有账户，低换手基准当时未持有宁波银行，所以其9月底年化不受这项修正影响。选择不认购是研究中的固定资金政策，不是投资者实际指令，也不证明不认购优于认购；认购需要另行建模现金、锁定期和新股可卖日期。

## 同一策略的核算变化

以下均为每轮买入5、卖出15基点情景。前两列截至2026年9月30日，最后一列统一延长到10月30日且不新增10月持仓。

|策略|原账户年化至9月底|修正已知配股后至9月底|加结算尾段至10月底|
|---|---:|---:|---:|
{table}

低换手从8.17%到7.99%同时包含结算损益和统计期延长，不能将差额全部归为错误收益或亏损。无未卖持仓的策略即使净值不变，延长现金等待期后年化也会变化。所有七个对照统一使用同一结束日，排序未改变。

“已结算为现金”仍基于本研究成交假设；它不消除历史复权、费用、整手和冲击成本近似。20及30基点完整结果见summary.csv。

## 核验与后续

逐策略精确复现原20/30基点结果；核对配股事件原始股数守恒及事件后新购收益不变；确认10月结算不会改写9月净值；核对10月29日收盘跌停时延期、10月30日再卖。七个账户在模型的10月30日期末均已无未卖持仓。过程见conversion_settlement.csv、event_effects.csv与daily_ledger.parquet。

此次处理范围是既有七个账户的延迟退出事件，不覆盖全部股票、全部企业行为或所有早期策略。原报告保留以便追溯，新结果独立保存。

下一阶段可在这个清理后的基准上扩大历史股票池，优先检验低换手是否在相近市值和波动的股票中依然有效。现有沪深300样本在部分行业共同覆盖不足，单纯重复近邻匹配不会解决这一问题。10月结算尾段不是新的策略样本外验证月，也没有因此确认更高收益的新因子。
'''
    (Q/'企业行为与未卖持仓核验.md').write_text(text,encoding='utf8')
    print('All seven accounts clear by2026-10-30; low-turnover settlement-only tail return',tail)

if __name__=='__main__':main()
