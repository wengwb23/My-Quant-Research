"""Compare shorter government bonds, short financing and low-price credit in cash months."""
import argparse
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_cash_money_etf import FIELDS
from research_s003_dividend_diversification import performance_files
from research_s003_product_attribution import BASE, OUT as PRIOR, STORE, market_inputs


OUT=ROOT/'research/results/research_s003_cash_bonds_results'
RATES,SHORT,CREDIT='短久期利率债','短融资券','万元可买信用债'


def bond_catalog():
    catalog=pd.read_parquet(STORE/'catalog.parquet')
    bonds=catalog[catalog.fund_type.eq('债券型')].copy().set_index('ts_code')
    tenor=bonds.benchmark.str.contains(r'(?:0-3|0-4|0-5|1-3|1-5)年',na=False)
    public=bonds.benchmark.str.contains('国债|国开|地方政府债',na=False)
    bonds['group']='其余债券ETF'
    bonds.loc[tenor&public,'group']=RATES
    bonds.loc['511360.SH','group']=SHORT
    bonds.loc[['511030.SH','511220.SH'],'group']=CREDIT
    return bonds


def make_schedule(catalog, quotes, calendar, latest, audit):
    index=pd.DatetimeIndex(calendar).sort_values()
    distributions=pd.read_parquet(STORE/'dividends.parquet')
    distributions['ex_date']=pd.to_datetime(distributions.ex_date,format='%Y%m%d',errors='coerce')
    distributions=distributions[['ts_code','ex_date','div_cash']].dropna().drop_duplicates()
    by_code={code: group.set_index('date').sort_index() for code,group in quotes.groupby('ts_code')}
    rows=[]
    for signal in audit.index[~audit.original]:
        n=index.get_loc(signal)
        entry=index[n+1]
        stop=next(d for d in index[index>entry] if d.to_period('M')!=entry.to_period('M'))
        for code,row in catalog[catalog.group.ne('其余债券ETF')].iterrows():
            listed=pd.to_datetime(row.list_date,errors='coerce')
            delisted=pd.to_datetime(row.delist_date,errors='coerce')
            alive=pd.notna(listed) and listed<=signal and (pd.isna(delisted) or delisted>signal)
            bars=by_code[code]
            history=bars.reindex(index[n-19:n+1])
            complete=(history.close.gt(0)&history.vol.gt(0)&history.amount.notna()).all()
            amount=history.amount.mean() if complete else float('nan')
            signal_close=history.close.iloc[-1]
            signal_lot=100*signal_close+max(5.,.05*signal_close)
            ready=alive and complete and amount>=5000 and (row.group!=CREDIT or signal_lot<=10000)
            fill=bars.close.get(entry,float('nan'))
            exit_price=bars.close.get(stop,float('nan'))
            ex=distributions.loc[distributions.ts_code.eq(code)&distributions.ex_date.gt(entry)&
                                 distributions.ex_date.le(stop),'div_cash'].sum()
            lot=100*fill+max(5.,.05*fill)
            net_one=(100*(exit_price-fill+ex)-max(5.,.05*fill)-max(5.,.05*exit_price))/(100*fill)
            rows.append(dict(signal=signal, entry=entry, reset=stop, code=code,group=row.group,alive=alive,
                             history_complete=complete, recent_amount=amount,eligible=ready,signal_lot=signal_lot,
                             one_lot=lot, affordable_10000=lot<=10000,
                             gross=(exit_price+ex)/fill-1, single_lot_net=net_one))
    table=pd.DataFrame(rows)
    winners=(table[table.eligible].sort_values(['recent_amount','code'],ascending=[False,True])
             .drop_duplicates(['signal','group']))
    gaps=[]
    for row in winners.itertuples():
        held=by_code[row.code].reindex(index[(index>=row.entry)&(index<=row.reset)])
        valid=held.close.gt(0)&held.adj_factor.gt(0)
        if row.reset>latest or not valid.iloc[[0,-1]].all():
            raise ValueError(f'Incomplete execution marks {row.code} {row.entry.date()}')
        gaps.extend(dict(code=row.code,entry=row.entry,date=day) for day in held.index[~valid])
    return table,winners,pd.DataFrame(gaps,columns=['code','entry','date'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    catalog=bond_catalog()
    catalog.to_csv(OUT/'债券ETF目录.csv',index_label='code',encoding='utf-8-sig')
    subset=catalog[catalog.group.ne('其余债券ETF')].index
    quotes=pd.concat([pd.read_parquet(STORE/'daily'/f'{code}.parquet',columns=FIELDS) for code in subset])
    panel,gold,calendar,latest,_,audit=market_inputs()
    table,winners,gaps=make_schedule(catalog,quotes,calendar,latest,audit)
    table.to_csv(OUT/'逐月历史覆盖.csv',index=False,encoding='utf-8-sig')
    winners.sort_values(['group','signal']).to_csv(OUT/'逐月标的与一手门槛.csv',index=False,encoding='utf-8-sig')
    print(winners[['entry','group','code','one_lot','gross','single_lot_net']].sort_values(
        ['group','entry']).round(5).to_string(index=False),flush=True)
    gaps.to_csv(OUT/'持有期缺少成交标记.csv',index=False,encoding='utf-8-sig')
    if args.audit_only:
        return
    # Tushare has no trade on this date. Adj factor stands at 1.0004 across adjacent closes.
    verified_missing={('159816.SZ',pd.Timestamp('2021-04-28'))}
    if set(zip(gaps.code,gaps.date,strict=True))-verified_missing:
        raise ValueError('New missing holding mark requires verification')
    panel=pd.concat([quotes[quotes.date.isin(panel.date)],panel],ignore_index=True).drop_duplicates(
        ['date','ts_code'],keep='last')
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    baseline=pd.read_csv(PRIOR/'账户指标.csv')
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    rows,curves,signals=[],{},{}
    for rule in (BASE,RATES,SHORT,CREDIT):
        mapped=winners[winners.group.eq(rule)].set_index('signal').code.to_dict()

        def model(target,p,g):
            ref=original(target,p,g)
            code=mapped.get(pd.Timestamp(ref['signal_date']))
            if ref['branch']=='cash' and code:
                return {**ref,'branch':'bond_research','targets':[{'code':code,'target_weight':1.}]}
            return ref

        for window,start in windows.items():
            for cap in (10000,100000):
                if rule==BASE:
                    prev=baseline[baseline.strategy.eq(BASE)&baseline.window.eq(window)&baseline.capital.eq(cap)&
                                  baseline.end.eq(str(latest.date()))&baseline.requested_start.eq(str(start.date()))]
                    if len(prev)!=1:
                        raise ValueError(f'Baseline mismatch in {window} {cap}')
                    path=ROOT/prev.iloc[0].source
                    stats=json.loads((path/'summary.json').read_text(encoding='utf8'))
                else:
                    path=OUT/f'{rule}_{window}_{cap}'
                    stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,signals=signals,
                                 research_output=path,target_transform=model)
                metrics,nav=performance_files(window,start,cap,rule,1,stats,path)
                rows.append(dict(metrics,source=str(path.relative_to(ROOT))))
                curves[rule,window,cap]=nav.value
                print(window,cap,rule,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    figure,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    annual,monthly=[],[]
    for i,cap in enumerate((10000,100000)):
        for rule,label in ((BASE,'Cash'),(RATES,'Short government bonds'),
                           (SHORT,'Short financing'),(CREDIT,'Lower-priced credit')):
            nav=curves[rule,'2020起',cap]
            june=curves[rule,'2026六月起',cap]
            for ax,data in zip(axes[:,i],[nav,100*(nav/nav.cummax().clip(lower=cap)-1),june],strict=True):
                ax.plot(data,label=label)
                ax.grid(alpha=.15)
            ends=nav.groupby(nav.index.year).last()
            annual.extend(dict(rule=rule,capital=cap,year=y,net_return=v)
                          for y,v in (ends/ends.shift(fill_value=cap)-1).items())
            monthly.extend(dict(rule=rule,capital=cap,month=str(m),balance=v)
                           for m,v in june.groupby(june.index.to_period('M')).last().items())
        axes[0,i].set_title(f'CNY {cap:,} | From 2020')
        axes[0,i].legend(frameon=False)
        axes[1,i].set_title('Drawdown (%)')
        axes[2,i].set_title('From June 2026')
    figure.savefig(OUT/'净值与回撤.png',dpi=135)
    plt.close(figure)
    pd.DataFrame(annual).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
