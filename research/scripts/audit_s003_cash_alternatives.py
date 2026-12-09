"""Replay common cash episodes with independent account budgets and adverse fills."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_research_execution import rebalance_with_slippage
from research_current_gold_defense import ROOT, plt
from research_s003_cash_bonds import CREDIT, OUT as BONDS, RATES, SHORT
from research_s003_cash_money_etf import CODE, OUT as MONEY
from research_s003_product_attribution import BASE, STORE


OUT=ROOT/'research/results/research_s003_cash_alternatives_results'
FUND='银华日利'
RULES=(FUND,RATES,SHORT,CREDIT)
SCENARIOS=(('基准',0,1),('每边5bp',5,1),('每边10bp',10,1),('每边15bp',15,1),('双倍佣金',0,2))


def episodes(months):
    periods=[]
    for row in months.itertuples():
        if not periods or periods[-1][-1].reset!=row.entry:
            periods.append([])
        periods[-1].append(row)
    return periods


def replay(period, cash_path, plan, closes, distributions, bps, multiplier):
    first,last=period[0].entry,period[-1].reset
    budget=cash_path.at[first]
    cash=budget
    positions={}
    pending=[]
    fills=[]
    nav=[]
    additions=0.
    dates=cash_path.loc[first:last].index
    changes=cash_path.loc[first:last].diff().fillna(0.)
    targets={row.entry:plan.get(row.entry) for row in period}
    targets[last]=None
    fees={'commission':.0005*multiplier,'minimum_commission':5.*multiplier}
    for date in dates:
        if date<last:
            cash+=changes.at[date]
            additions+=changes.at[date]
        for row in distributions.get(date, ()):
            income=positions.get(row.ts_code,0)*row.div_cash
            if income:
                pending.append((row.pay_date,income))
        cash+=sum(amount for day,amount in pending if day<=date)
        pending=[(day,amount) for day,amount in pending if day>date]
        if date in targets:
            target=targets[date]
            prices=closes.loc[date].to_dict()
            cash,positions,orders=rebalance_with_slippage(cash,positions,prices,
                                                       {target:1.} if target else {},fees,bps)
            fills.extend(orders)
        receivable=sum(amount for _,amount in pending)
        value=cash+receivable+sum(n*closes.at[date,code] for code,n in positions.items())
        nav.append(value-additions)
    assert not positions
    peak=np.maximum.accumulate([budget,*nav])
    return dict(start=first,end=last,capital_at_start=budget,orders=len(fills),
                fees=sum(x['commission'] for x in fills),
                turnover=sum(abs(x['shares'])*x['price'] for x in fills),
                net=nav[-1]-budget,net_return=nav[-1]/budget-1,
                drawdown=(np.r_[budget,nav]/peak-1).min())


def main():
    OUT.mkdir(exist_ok=True)
    money=pd.read_csv(MONEY/'现金月一手门槛与毛收益.csv',parse_dates=['entry','reset'])
    bonds=pd.read_csv(BONDS/'逐月标的与一手门槛.csv',parse_dates=['entry','reset'])
    plans={FUND:dict.fromkeys(money.entry,CODE)}
    plans.update({name:group.set_index('entry').code.to_dict() for name,group in bonds.groupby('group')})
    codes=set(bonds.code)|{CODE}
    raw=pd.concat([pd.read_parquet(STORE/'daily'/f'{code}.parquet',columns=['date','ts_code','close'])
                   for code in codes],ignore_index=True)
    closes=raw.pivot(index='date',columns='ts_code',values='close').sort_index()
    marks=closes.ffill()
    # For the only audited untraded interior mark, carry the last genuine close for valuation.
    gap=pd.Timestamp('2021-04-28')
    closes.at[gap,'159816.SZ']=marks.at[gap,'159816.SZ']
    fund_div=pd.read_parquet(STORE/'dividends.parquet')
    fund_div=fund_div.loc[fund_div.ts_code.isin(codes),['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for column in ('ex_date','pay_date'):
        fund_div[column]=pd.to_datetime(fund_div[column],format='%Y%m%d',errors='coerce')
    fund_div=fund_div.dropna()
    assert not fund_div.duplicated(['ts_code','ex_date']).any()
    distributions={day:list(group.itertuples(index=False)) for day,group in fund_div.groupby('ex_date')}
    archive=pd.read_csv(BONDS/'账户指标.csv')
    records=[]
    for account in archive.loc[archive.strategy.eq(BASE)].itertuples():
        base=pd.read_parquet(ROOT/account.source/'daily_nav.parquet').set_index('date')
        months=money[money.entry.ge(pd.Timestamp(account.start))]
        for period in episodes(months):
            segment=base.loc[period[0].entry:period[-1].reset].iloc[:-1]
            assert np.isclose(segment.value,segment.cash+segment.receivable).all()
            assert segment.cash.diff().dropna().ge(-1e-7).all()
            for rule in RULES:
                for scenario,bps,multiplier in SCENARIOS:
                    row=replay(period,base.cash,plans[rule],closes,distributions,bps,multiplier)
                    records.append(dict(window=account.window,capital=account.capital,rule=rule,
                                        scenario=scenario,**row))
    df=pd.DataFrame(records)
    df['profitable']=df.net>1e-7
    df['losing']=df.net<-1e-7
    df['executed']=df.orders>0
    summary=(df.groupby(['window','capital','rule','scenario'],sort=False)
             .agg(episodes=('start','size'),traded=('executed','sum'),wins=('profitable','sum'),
                  losses=('losing','sum'),net=('net','sum'),avg_return=('net_return','mean'),
                  worst_drawdown=('drawdown','min'),largest_win=('net','max')).reset_index())
    summary['net_omit_best']=summary.net-summary.largest_win.clip(lower=0)
    df.to_csv(OUT/'共同空仓段逐笔.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(OUT/'共同空仓段成本对照.csv',index=False,encoding='utf-8-sig')
    common=df[df.window.eq('2020起')&df.scenario.eq('基准')&df.rule.isin([RATES,FUND])].pivot(
        index=['capital','start','end'],columns='rule',values=['orders','net'])
    common=common[common['orders'].gt(0).all(axis=1)]
    difference=(common.net[RATES]-common.net[FUND]).rename('rates_minus_money').reset_index()
    difference.to_csv(OUT/'利率债与货币ETF共同成交段.csv',index=False,encoding='utf-8-sig')
    t=summary[summary.window.eq('2020起')]
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for ax,(cap,q) in zip(axes,t.groupby('capital'),strict=True):
        for rule,label in zip(RULES,['Money ETF','Short government','Short financing','Affordable credit'],strict=True):
            rows=q[q.rule.eq(rule)].set_index('scenario')
            labels=[s[0] for s in SCENARIOS]
            ax.plot(['Base','5 bp','10 bp','15 bp','2x fee'],rows.loc[labels,'net'],marker='o',label=label)
        ax.axhline(0,color='#555555',linewidth=.7)
        ax.set_title(f'CNY {cap:,}')
        ax.set_ylabel('Sum of net episode P&L (CNY)')
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'成本敏感性.png',dpi=140)
    plt.close(fig)
    print(t[['capital','rule','scenario','episodes','traded','wins','losses','net','net_omit_best']].round(2).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
