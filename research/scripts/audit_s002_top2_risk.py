"""Audit the S002 top-two allocation with fixed signals and independent cash ledgers."""
from functools import partial
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_s002_four_improvements import (
    CAPITALS, ROOT, RESULTS, candidate_target, ensure, gold_exit, load_data, performance_files,
)
from etf_review_candidate import weekly_exits


OUT = RESULTS/'research_s002_top2_risk_audit_results'
PRIOR = RESULTS/'research_s002_four_improvements_results'
WEIGHTS = {'base':(.30,.25,.20,.15,.10), 'top2':(.60,.40), 'equal':(.50,.50),
           'reverse':(.40,.60), 'gold':(.30,.25,.20,.15,.10), 'combo':(.60,.40),
           'keep_first':(.60,.40), 'omit_sectors':(.60,.40)}


def save(data, name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def keep_first(model, exits):
    if model['branch'] != 'industry':
        return exits
    first = model['targets'][0]['code']
    return {date:[code for code in codes if code != first] for date,codes in exits.items()}


def seat_panel(panel, gold, calendar, latest, base_dir, signals):
    holdings = pd.read_parquet(base_dir/'holdings.parquet')
    high = holdings.groupby('entry').filter(lambda group:len(group)==5)
    codes = set(high.code)|{'510300.SH','510500.SH'}
    adj = panel[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='adj_close')
    cal = calendar.union(adj.index).sort_values()
    rows, coverage = [], []
    for entry, group in high.groupby('entry'):
        next_entries = cal[(cal>entry)&(cal.to_period('M')>entry.to_period('M'))]
        stop = next_entries[0] if len(next_entries) else pd.Timestamp.max
        signal = group.signal.iloc[0]
        original = signals[signal]
        model = candidate_target(original,panel,gold)
        by_code = {row['code']:row for row in model['targets']}
        codes = list(group.sort_values('weight',ascending=False).code)
        assert codes == list(by_code) and len(codes)==5
        exits = weekly_exits(model,adj,cal,entry,stop,latest)
        exit_dates = {code:day for day,codes in exits.items() for code in codes if day <= latest}
        info = original['research_representatives']
        coverage.append(dict(signal=signal,entry=entry,breadth=original['breadth'],representatives=len(info),
                             code_count=len({r['code'] for r in info}),
                             benchmarks=len({r['benchmark'] for r in info}),
                             categories=len({r['category'] for r in info}),
                             codes='|'.join(r['code'] for r in info),
                             indexes='|'.join(r['benchmark'] for r in info),
                             industries='|'.join(r['category'] for r in info)))
        for i,code in enumerate(codes):
            close = adj[code]
            exit_ = exit_dates.get(code,pd.NaT)
            closed = stop <= latest
            horizon = stop if closed else latest
            end = min(exit_,horizon) if pd.notna(exit_) else horizon
            if not close.reindex([entry,end,horizon]).gt(0).all():
                raise ValueError(f'Missing genuine adjusted mark for seat {code}: {entry}, {end}, {horizon}')
            sleeve_ret = close.at[end]/close.at[entry]-1
            remainder = close.at[horizon]/close.at[exit_]-1 if pd.notna(exit_) else np.nan
            gap = by_code[codes[0]]['adjusted20']-by_code[codes[1]]['adjusted20']
            rows.append(dict(signal=signal,entry=entry,rank=i+1,code=code,industry=by_code[code]['category'],
                             benchmark=by_code[code]['benchmark'],a=by_code[code]['adjusted20'],top2_gap=gap,
                             persisted=by_code[code]['persistent'],exit=exit_,closed=closed,horizon=horizon,
                             holding_return=sleeve_ret,post_exit_return=remainder,
                             gross_increment=(WEIGHTS['top2'][i] if i<2 else 0)*sleeve_ret
                             -WEIGHTS['base'][i]*sleeve_ret))
    return pd.DataFrame(rows),pd.DataFrame(coverage)


def risk_extremes(nav, rowscale, capital):
    """Within each calendar bin include previous close as the initial high."""
    base = nav.value.shift(fill_value=capital)
    result = {}
    for name,freq in [('week','W-FRI'),('month','M')]:
        bins = nav.groupby(nav.index.to_period(freq))
        cases = []
        for tag, g in bins:
            if g.index[-1] == nav.index[-1] and nav.index[-1].normalize() < tag.end_time.normalize():
                continue
            curve = np.r_[base.loc[g.index[0]],g.value.to_numpy()]
            dd = curve/np.maximum.accumulate(curve)-1
            cases.append((str(tag),curve[-1]/curve[0]-1,dd.min(),
                          str(g.index[max(0,int(dd.argmin())-1)].date())))
        tab = pd.DataFrame(cases,columns=['period','return','drawdown','trough'])
        negative = tab.loc[tab['return'].idxmin()] if not tab.empty else None
        collapse = tab.loc[tab.drawdown.idxmin()] if not tab.empty else None
        result.update({f'{name}_worst_return':None if negative is None else negative['return'],
                       f'{name}_worst_return_period':None if negative is None else negative.period,
                       f'{name}_within_period_drawdown':None if collapse is None else collapse.drawdown,
                       f'{name}_within_period_drawdown_period':None if collapse is None else collapse.period,
                       f'{name}_within_period_drawdown_day':None if collapse is None else collapse.trough})
        rowscale.extend(dict(period_type=name,**row) for row in tab.to_dict('records'))
    return result


def actual_exits(slots, runs):
    rows = []
    for (rule,cap),directory in runs.items():
        nav = pd.read_parquet(directory/'daily_nav.parquet').set_index('date')
        trades = pd.read_parquet(directory/'trades.parquet')
        fees = trades.groupby('date').fee.sum()
        for seat in slots[slots.closed & slots.exit.notna()].itertuples():
            match = trades[trades.date.eq(seat.exit)&trades.code.eq(seat.code)&trades.signed_shares.lt(0)]
            if match.empty:
                continue
            assert len(match)==1
            order = match.iloc[0]
            gross = -order.signed_shares * order.price_or_action_cash
            pre_nav = nav.at[seat.exit,'value']+fees.at[seat.exit]
            proceeds = gross-order.fee
            opportunity = gross*seat.post_exit_return
            rows.append(dict(strategy=rule,capital=cap,entry=seat.entry,rank=seat.rank,code=seat.code,
                             industry=seat.industry,exit=seat.exit,horizon=seat.horizon,gross_sale=gross,
                             pre_nav=pre_nav,net_cash_release=proceeds,actual_exposure_removed=gross/pre_nav,
                             cash_weight_after=nav.at[seat.exit,'cash']/nav.at[seat.exit,'value'],
                             post_exit_buy_hold_total_return=seat.post_exit_return,
                             gross_opportunity_yuan=opportunity,opportunity_pct_pre_nav=opportunity/pre_nav,
                             concurrent_exit_orders=int(trades.date.eq(seat.exit).sum())))
    return pd.DataFrame(rows)


def liquidity(panel, runs):
    rows = []
    for (rule,cap,bps), src in runs.items():
        trades = pd.read_parquet(src/'trades.parquet')
        holds = pd.read_parquet(src/'holdings.parquet')
        rank1 = holds.groupby('entry').filter(lambda x:len(x)==2)
        rank1 = rank1.loc[rank1.groupby('entry').weight.idxmax(),['entry','code']]
        purchases = trades.merge(rank1,left_on=['date','code'],right_on=['entry','code'])
        for ship in purchases[purchases.signed_shares.gt(0)].itertuples():
            quotes = panel[panel.ts_code.eq(ship.code)&panel.date.le(ship.date)].sort_values('date')
            amt = quotes.loc[quotes.date.lt(ship.date),'amount'].tail(20).mul(1000)
            at_date = quotes.loc[quotes.date.eq(ship.date),'amount'].mul(1000).item()
            if len(amt)!=20 or not amt.gt(0).all() or not at_date>0:
                raise ValueError(f'Missing trading value: {ship.code}, {ship.date}')
            reference_price = quotes.loc[quotes.date.eq(ship.date),'close'].item()
            value = ship.signed_shares*ship.price_or_action_cash
            rows.append(dict(strategy=rule,capital=cap,bps=bps,date=ship.date,code=ship.code,order_value=value,
                             turnover_today=at_date,turnover_prev20=amt.mean(),
                             participation_today=value/at_date,participation_prev20=value/amt.mean(),
                             fixed_60k_participation_prev20=60000/amt.mean(),
                             modeled_order_price_loss=ship.signed_shares*(ship.price_or_action_cash-reference_price)))
    return pd.DataFrame(rows)


def contribution(slots):
    closed = slots[slots.closed].copy()
    top = closed[closed['rank'].le(2)]
    counts = top.groupby('industry').agg(top2_months=('code','size'),products=('code','nunique'))
    first = top[top['rank'].eq(1)].groupby('industry').size().rename('rank1_months')
    gross = closed.groupby('industry').gross_increment.agg(['sum',lambda g:g.clip(lower=0).sum(),
                                                              lambda g:g.clip(upper=0).sum()])
    gross.columns = ['gross_increment','positive_increment','negative_increment']
    report = counts.join(first).join(gross,how='outer').fillna(0)
    report['rank1_share'] = report.rank1_months/first.sum()
    report['positive_increment_share'] = report.positive_increment/gross.positive_increment.sum()
    return report.reset_index().sort_values(['rank1_months','gross_increment'],ascending=False)


def rank_weight_attribution(slots):
    closed = slots[slots.closed].copy()
    first = closed[closed['rank'].eq(1)].set_index('entry')
    rank_returns = closed[closed['rank'].le(2)].pivot(index='entry',columns='rank',values='holding_return')
    rank_returns['weight_edge'] = .1*(rank_returns[1]-rank_returns[2])
    rank_returns['gap'] = first.top2_gap
    save(rank_returns.reset_index(),'相邻排名分差与加权收益.csv')
    industry = first.groupby('industry').holding_return.agg(
        net='sum',positive=lambda g:g.clip(lower=0).sum(),negative=lambda g:g.clip(upper=0).sum(),months='size')
    industry['positive_share'] = industry.positive/industry.positive.sum()
    save(industry.sort_values('positive',ascending=False).reset_index(),'第一席加权贡献.csv')


def run():
    OUT.mkdir(exist_ok=True)
    _,panel,gold,calendar,latest = load_data()
    live_days = pd.DatetimeIndex(panel.date.unique()).sort_values()
    series = {code:g.set_index('date').sort_index()
              for code,g in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    signals, cached_base, gold_events = {}, {}, set()
    pools = pd.read_csv(PRIOR/'双本金账户_汇总.csv')
    reused = {'base':'base','top2':'top2','gold':'gold_double'}
    starts = {'long':pd.Timestamp('2020-01-01'), **{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},
              'june':pd.Timestamp('2026-06-01')}
    rows, period_rows, balances, ledgers = [], [], [], {}
    first = ensure(panel,latest,gold=gold,calendar=calendar,start=starts['long'],signals=signals,
                   research_output=OUT/'ledgers'/'seed_base')
    seats,coverage = seat_panel(panel,gold,calendar,latest,OUT/'ledgers'/'seed_base',signals)
    sectors = contribution(seats)
    excluded = set(sectors.loc[sectors.rank1_months.gt(0),'industry'].head(2))
    save(seats,'高广度逐月逐席位.csv')
    save(coverage,'高广度样本覆盖.csv')
    save(sectors,'行业集中与毛贡献.csv')
    rank_weight_attribution(seats)
    print('Event and industry audit:',len(seats),sorted(excluded),flush=True)

    def allocate(target,p,g,*,rule):
        d = target['signal_date']
        if d not in cached_base:
            cached_base[d] = candidate_target(target,p,g)
        base = cached_base[d]
        if base['branch']!='industry':
            return base
        selected = base['targets']
        if rule=='omit_sectors':
            selected = [r for r in selected if r['category'] not in excluded]
            if len(selected) < 2:
                raise ValueError('Rest of original five seats cannot fill stress')
        return {**base,'targets':[dict(row,target_weight=w) for row,w in zip(selected,WEIGHTS[rule])]}

    gold_plan = partial(gold_exit,kind='gold_double',series=series,events=gold_events)
    for window,start in starts.items():
        for rule in WEIGHTS:
            costs = (0,15,30) if window in ('long','june') and rule in (
                'base','top2','equal','reverse','gold','combo') else (0,)
            for bps in costs:
                for cap in CAPITALS:
                    old = pools[(pools.window.eq(window)) & pools.strategy.eq(reused.get(rule,'')) &
                                pools.bps.eq(bps) & pools.capital.eq(cap) &
                                pools.end.eq(str(latest.date())) &
                                pools.requested_start.eq(str(start.date()))]
                    if len(old)==1 and bps==0:
                        path = ROOT/old.iloc[0].source
                        stats = json.loads((path/'summary.json').read_text(encoding='utf-8'))
                        if rule=='base' and window=='long' and cap==10000:
                            assert np.isclose(first['final'],stats['final']) and first['orders']==stats['orders']
                    else:
                        path = OUT/'ledgers'/f'{window}_{rule}_{cap}_{bps}'
                        stats = ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,signals=signals,
                            research_output=path,target_transform=partial(allocate,rule=rule),
                            additional_plans=gold_plan if rule in ('combo','gold') else None,slippage_bps=bps,
                            research_weekly_exit_filter=keep_first if rule=='keep_first' else None)
                    metrics,nav = performance_files(window,start,cap,rule,1,stats,path)
                    risk_rows = []
                    risk = risk_extremes(nav,risk_rows,cap)
                    period_rows.extend(dict(window=window,strategy=rule,capital=cap,bps=bps,**r) for r in risk_rows)
                    rows.append(dict(metrics,bps=bps,source=str(path.relative_to(ROOT)),**risk))
                    if window=='long':
                        ledgers[rule,cap,bps]=path
                    if window=='june' and bps==0:
                        balances.extend(dict(strategy=rule,capital=cap,month=str(month),nav=value)
                                        for month,value in nav.value.groupby(nav.index.to_period('M')).last().items())
            save(rows,'双本金压力回测.csv')
            print(window,rule,flush=True)
    save(period_rows,'周月风险路径.csv')
    save(balances,'六月起月末资金.csv')
    exits = actual_exits(seats,{(rule,c):ledgers[rule,c,0] for rule in ('base','top2') for c in CAPITALS})
    save(exits,'双弱退出真实成交与机会成本.csv')
    liq = liquidity(panel,{(a,c,b):v for (a,c,b),v in ledgers.items() if a=='top2'})
    save(liq,'前二第一席买入参与率.csv')
    summary = dict(latest=str(latest.date()),panel_etfs=int(panel.ts_code.nunique()),
                   panel_days=len(live_days),gold_catalog=len(gold),exclude_stress=sorted(excluded),
                   high_months=int(seats.loc[seats.closed,'entry'].nunique()),
                   high_pool_products=len(set('|'.join(coverage.codes).split('|'))),
                   high_pool_benchmarks=len(set('|'.join(coverage.indexes).split('|'))),
                   high_pool_industries=len(set('|'.join(coverage.industries).split('|'))),
                   high_pool_min=int(coverage.representatives.min()),high_pool_max=int(coverage.representatives.max()))
    (OUT/'覆盖.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    graph(ledgers)


def graph(ledgers):
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(2,2,figsize=(12,7.2),layout='constrained')
    names={'base':'原 S002','top2':'前二 60/40','equal':'前二 50/50','reverse':'前二 40/60','combo':'前二 60/40 + 黄金双弱'}
    for col,cap in enumerate(CAPITALS):
        for code,label in names.items():
            x=pd.read_parquet(ledgers[code,cap,0]/'daily_nav.parquet').set_index('date').value
            axes[0,col].plot(x.index,x/cap-1,label=label)
            axes[1,col].plot(x.index,x/x.cummax().clip(lower=cap)-1)
        axes[0,col].legend(fontsize=8)
        axes[0,col].set_title(f'{cap:,} 元 | 净收益')
        axes[1,col].set_title(f'{cap:,} 元 | 回撤')
        for ax in axes[:,col]:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis='y',alpha=.22)
    fig.savefig(OUT/'净值与回撤.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
