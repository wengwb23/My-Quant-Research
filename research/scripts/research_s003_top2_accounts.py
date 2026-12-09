"""Run the two-leader trigger through the complete S003 cash and position ledger."""
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure
from etf_review_candidate import candidate_target
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import performance_files
from research_s003_long_timer import ARCHIVE, OUT as LONG
from research_s003_product_attribution import BASE, market_inputs


OUT=ROOT/'research/results/research_s003_top2_accounts_results'
ALWAYS,TOP,RESTORE='每个现金月买龙头','仅成交额前两名触发','前两名触发但保留2026六月'
JUNE_SIGNAL=pd.Timestamp('2026-05-29')
ARM=(BASE,ALWAYS,TOP,RESTORE)


def build_signals(audit):
    pool=pd.read_csv(LONG/'逐月红利指数代表.csv',parse_dates=['signal']).query('scope==@ARCHIVE')
    top=pool.sort_values(['signal','amount20','code'],ascending=[True,False,True]).groupby('signal').head(2)
    rule=top.assign(in_band=top.vol_ratio.between(1.2,2.0)).groupby('signal').in_band.any()
    selected=audit.assign(top2=rule.reindex(audit.index))
    assert not selected.top2.isna().any() and not (selected.top2&~selected.original).any()
    leaders=top.drop_duplicates('signal').set_index('signal').code
    assert selected.leader.eq(leaders.reindex(selected.index)).all()
    assert selected.loc[JUNE_SIGNAL,'original'] and not selected.loc[JUNE_SIGNAL,'top2']
    return selected


def main():
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,_,audit=market_inputs()
    extra=pd.read_parquet(LONG/'20261202_ETF核验行情.parquet')
    if extra.date.max()!=latest:
        raise ValueError('ETF expanded panel is not aligned to current verified gold and red quotes')
    # Preserve core turnover columns and use the narrow official refresh only to supply absent products.
    panel=pd.concat([extra,panel],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    verified=build_signals(audit)
    verified.to_csv(OUT/'逐月信号核对.csv',encoding='utf-8-sig',index_label='signal')
    universe=set(verified.leader)|{'510300.SH','510500.SH'}
    adj=panel[panel.ts_code.isin(universe)].pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    memo={}

    def transform(rule):
        def decide(target,p,catalog):
            day=pd.Timestamp(target['signal_date'])
            if day not in memo:
                old=original(target,p,catalog)
                base=candidate_target(target,p,catalog) if old['branch']=='dividend_research' else old
                memo[day]=old,base
            old,base=memo[day]
            if rule==BASE or day not in verified.index:
                return old
            if base['branch']!='cash':
                raise ValueError(f'{day.date()} archive differs from S002 cash regime')
            rec=verified.loc[day]
            enter=rule==ALWAYS or rec.top2 or (rule==RESTORE and day==JUNE_SIGNAL)
            if not enter:
                return base
            if old['branch']=='dividend_research':
                assert old['targets'][0]['code']==rec.leader
                return old
            params=exposure(adj.loc[:day].tail(253),rec.leader)
            return {**base,'branch':'dividend_research',
                    'targets':[dict(code=rec.leader,target_weight=1.,**params)],
                    'research_weekly_exit':params['weekly_exit_ready']}
        return decide

    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    models={rule:transform(rule) for rule in ARM}
    signals={}
    rows,navs=[],{}
    for rule in ARM:
        for window,start in windows.items():
            bps_cases=(0,15) if rule!=RESTORE and window in ('2020起','2026六月起') else (0,)
            for bps in bps_cases:
                for cap in (10000,100000):
                    folder=OUT/f'{window}_{rule}_{cap}_{bps}bp'
                    stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,target_transform=models[rule],
                                 slippage_bps=bps)
                    record,nav=performance_files(window,start,cap,rule,1,stats,folder)
                    rows.append(dict(record,slippage_bps=bps,source=str(folder.relative_to(ROOT))))
                    navs[window,rule,cap,bps]=nav.value
                    print(window,cap,rule,bps,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')

    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    annual,monthly=[],[]
    for i,cap in enumerate((10000,100000)):
        for rule,label in zip(ARM,('Original','Always hold a leader','Liquidity top-two trigger',
                                  'Top two, keeping June 2026'),strict=True):
            long=navs['2020起',rule,cap,0]
            june=navs['2026六月起',rule,cap,0]
            examples=(long,100*(long/long.cummax().clip(lower=cap)-1),june)
            for ax,series in zip(axes[:,i],examples,strict=True):
                ax.plot(series,label=label)
                ax.grid(alpha=.15)
            values=long.groupby(long.index.year).last()
            annual.extend(dict(capital=cap,rule=rule,year=year,net=value)
                          for year,value in (values/values.shift(fill_value=cap)-1).items())
            monthly.extend(dict(capital=cap,rule=rule,month=str(period),balance=value)
                           for period,value in june.groupby(june.index.to_period('M')).last().items())
        axes[0,i].set_title(f'CNY {cap:,} | From 2020')
        axes[0,i].legend(frameon=False,fontsize=8)
        axes[1,i].set_title('Drawdown (%)')
        axes[2,i].set_title('From June 2026')
    fig.savefig(OUT/'净值与回撤.png',dpi=145)
    plt.close(fig)
    pd.DataFrame(annual).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
