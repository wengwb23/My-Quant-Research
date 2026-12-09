"""2026 frozen S001 target replay with auditable cash/position/PnL ledger."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from etf_validation_engine import simulate
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/review_strategy_2026_results';CACHE=ROOT/'etf_dashboard_backtest_results';STORE=ROOT/'data/etf_full_history_2010'

def ledger(prices,targets,days,dividends,terminal=False,passive_band=0.,skips=None,early_exits=None):
    codes=list(prices);q={c:0 for c in codes};cash=10000.;pending={};receivable=0.;prev={c:None for c in codes};lastvalue=10000.;nav=[];pnl=[];trades=[];positions=[];previous_weights={}
    for date in days:
        daily={c:0. for c in codes}
        for c in codes:
            price=float(prices[c].at[date,'close']);old=q[c];ratio=SPLITS.get((c,date.strftime('%Y%m%d')),1.)
            if old:
                n=old*ratio;mode=ROUNDING.get((c,date.strftime('%Y%m%d')),0);q[c]=int(np.floor(n) if mode==1 else np.ceil(n) if mode==2 else round(n));assert price>0
                daily[c]+=q[c]*price-old*prev[c]
                action=dividends[(dividends.ts_code.eq(c))&dividends.ex_date.eq(date)]
                for a in action.itertuples():
                    amount=old*a.div_cash;receivable+=amount;pending[a.pay_date]=pending.get(a.pay_date,0)+amount;daily[c]+=amount
        cash+=pending.pop(date,0.)
        # Paid receivable is recovered from its due-date cumulative amount separately.
        paid=sum(v for k,v in list(pending.items()) if k<date)
        if paid:raise ValueError('Dividend payment date absent from calendar')
        # Recompute outstanding receivable directly from pending to avoid roundoff drift.
        receivable=sum(pending.values())
        selected=targets[targets.entry.eq(date)];entry=len(selected)>0;force=terminal and date==days[-1];early=early_exits is not None and date in early_exits
        if entry or force or early:
            equity=cash+sum(q[c]*float(prices[c].at[date,'close']) for c in codes);desired={c:0 for c in codes}
            if not force:
                if entry:
                    for row in selected.itertuples():desired[row.code]=int(equity*row.weight/float(prices[row.code].at[date,'close'])/100+1e-10)*100
                else:
                    desired=q.copy()
                    for c in early_exits[date]:
                        if c in desired:desired[c]=0
                current_weights=dict(zip(selected.code,selected.weight)) if entry else previous_weights
                for c in codes:
                    diff=desired[c]-q[c];amount=abs(diff)*float(prices[c].at[date,'close'])
                    same_weight=c in previous_weights and c in current_weights and abs(previous_weights[c]-current_weights[c])<1e-10
                    if q[c]>0 and desired[c]>0 and same_weight and 0<amount<passive_band:
                        if skips is not None:skips.append(dict(date=date,code=c,shares=diff,amount=amount,weight=current_weights[c]))
                        desired[c]=q[c]
                previous_weights=current_weights
            for side in ['sell','buy']:
                for c in sorted(codes):
                    diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])
                    if side=='sell' and diff<0:
                        amount=-diff*price;fee=max(5.,amount*.0005);cash+=amount-fee;q[c]+=diff
                    elif side=='buy' and diff>0:
                        diff=(diff//100)*100
                        while diff>0 and diff*price+max(5.,diff*price*.0005)>cash+1e-8:diff-=100
                        if diff<=0:continue
                        amount=diff*price;fee=max(5.,amount*.0005);cash-=amount+fee;q[c]+=diff
                    else:continue
                    daily[c]-=fee;trades.append(dict(date=date,code=c,shares=diff,price=price,amount=amount,fee=fee,side=side,terminal=force,early_exit=bool(early and not entry and not force)))
        value=cash+sum(q[c]*float(prices[c].at[date,'close']) for c in codes)+receivable
        assert cash>=-1e-7 and np.isclose(sum(daily.values()),value-lastvalue,atol=1e-6),(date,sum(daily.values()),value-lastvalue)
        nav.append(dict(date=date,value=value,cash=cash,receivable=receivable));lastvalue=value
        for c in codes:
            pnl.append(dict(date=date,code=c,pnl=daily[c]));prev[c]=float(prices[c].at[date,'close'])
            if q[c]:positions.append(dict(date=date,code=c,shares=q[c],value=q[c]*prev[c]))
    return pd.DataFrame(nav).set_index('date'),pd.DataFrame(trades),pd.DataFrame(pnl),pd.DataFrame(positions)

def metrics(nav,trades,market,rates,label):
    dates=nav.index;v=nav.value;r=v.pct_change(fill_method=None)
    known=pd.merge_asof(pd.DataFrame({'date':dates}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf=(1+known.shift()/100)**(1/252)-1;z=pd.DataFrame({'y':r-rf,'x':market.reindex(dates)-rf}).iloc[1:];assert z.notna().all().all()
    beta,alpha=np.polyfit(z.x,z.y,1);curve=np.r_[10000.,v.to_numpy()];dd=curve/np.maximum.accumulate(curve)-1;t=int(dd.argmin());p=int(np.flatnonzero(curve[:t+1]==curve[:t+1].max())[-1]);hits=np.flatnonzero(curve[t+1:]>=curve[p]);repair=int(hits[0]+1) if len(hits) else None
    return dict(account=label,start=str(dates[0].date()),end=str(dates[-1].date()),final=float(v.iloc[-1]),net_return=float(v.iloc[-1]/10000-1),cagr=float((v.iloc[-1]/10000)**(365.25/(dates[-1]-dates[0]).days)-1),volatility=float(r.std()*np.sqrt(252)),sharpe=float(z.y.mean()/z.y.std()*np.sqrt(252)),alpha=float(alpha*252),beta=float(beta),max_drawdown=float(dd[t]),peak=str(dates[max(0,p-1)].date()),trough=str(dates[max(0,t-1)].date()),recovery=str(dates[t+hits[0]].date()) if len(hits) else None,recovery_trading_days=repair,peak_to_recovery_trading_days=t-p+repair if repair is not None else None,unrecovered_observation_days=len(curve)-1-t if repair is None else None,turnover=float(trades.amount.sum()/(2*v.mean())),rebalance_days=int(trades.loc[trades.date.ne(trades.date.min())&~trades.terminal,'date'].nunique()),orders=len(trades),fees=float(trades.fee.sum()),rf_last_source_date=str(rates.date.max().date()),rf_first=float(known.iloc[0]),rf_last=float(known.iloc[-1]),metric_observations=len(z))

def main():
    OUT.mkdir(exist_ok=True);months=pd.read_parquet(CACHE/'months.parquet');months=months[months.entry.dt.year.eq(2026)].copy();h=pd.read_parquet(CACHE/'holdings.parquet');h=h[h.entry.dt.year.eq(2026)].copy();assert months.status.eq('ok').all()
    meta=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet').drop_duplicates('ts_code').set_index('ts_code');h['name']=h.code.map(meta.name);h['category']=h.code.map(meta.category_proxy)
    inputs=ROOT/'research/results/research_etf_short_shocks_results/inputs';extra=[]
    for path in inputs.glob('fund_daily_*.parquet'):
        af=inputs/('fund_adj_'+path.stem.split('_')[-1]+'.parquet')
        if not af.exists():continue
        d=pd.read_parquet(path).merge(pd.read_parquet(af)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;extra.append(d)
    extra=pd.concat(extra,ignore_index=True);cutoff=extra.date.max();market300=pd.read_parquet(inputs/'market300.parquet');market300['date']=pd.to_datetime(market300.trade_date);cutoff=min(cutoff,market300.date.max());days=pd.DatetimeIndex(sorted(market300.loc[market300.date.between('2026-01-01',cutoff),'date'].unique()))
    codes=sorted(set(h.code)|{'510300.SH'});prices={}
    for c in codes:
        a=pd.read_parquet(STORE/f'daily/{c}.parquet');b=extra[extra.ts_code.eq(c)];a=pd.concat([a,b],ignore_index=True).drop_duplicates('date',keep='last').set_index('date').sort_index();prices[c]=a
        assert a.reindex(days).close.gt(0).all(),c
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)].copy();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date);div=div[['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();assert not div.duplicated(['ts_code','ex_date']).any()
    # Independently verify every adjustment jump on a held interval against known actions.
    unresolved=[]
    for row in h.itertuples():
        future=months.entry[months.entry.gt(row.entry)];stop=future.min() if len(future) else cutoff;d=prices[row.code].loc[row.entry:stop];change=d.adj_factor.diff().abs().gt(1e-9)
        for date in d.index[change]:
            if (row.code,date.strftime('%Y%m%d')) not in SPLITS and not ((div.ts_code.eq(row.code))&div.ex_date.eq(date)).any():unresolved.append((row.code,str(date.date())))
    assert not unresolved,unresolved
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(CACHE/'rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');rates.to_parquet(OUT/'rates_used.parquet',index=False)
    market=prices['510300.SH'].adj_close.pct_change(fill_method=None);summaries=[];ledgers={}
    for label,start in [('年初独立账户','2026-01-01'),('六月独立账户','2026-06-01')]:
        dd=days[days>=pd.Timestamp(start)];hh=h[h.entry.ge(dd[0])];nav,trades,pnl,positions=ledger(prices,hh,dd,div);ledgers[label]=(nav,trades,pnl,positions);summaries.append(metrics(nav,trades,market,rates,label))
        prefix='ytd' if start.endswith('01-01') else 'june';nav.to_csv(OUT/f'{prefix}_nav.csv');trades.to_csv(OUT/f'{prefix}_trades.csv',index=False);pnl.to_csv(OUT/f'{prefix}_pnl.csv',index=False);positions.to_parquet(OUT/f'{prefix}_positions.parquet',index=False)
        benchh=pd.DataFrame([dict(entry=dd[0],code='510300.SH',weight=1.)]);bn,bt,_,_=ledger(prices,benchh,dd,div);bn.to_csv(OUT/f'{prefix}_benchmark.csv');bm=metrics(bn,bt,market,rates,label+'沪深300ETF');summaries.append(bm)
    nav,trades,pnl,pos=ledgers['年初独立账户'];closed,ct,_,_=ledger(prices,h,days,div,terminal=True)
    # Compare the terminal-liquidation ledger to the project's established engine.
    dd=days;cs=codes;cl=np.column_stack([prices[c].reindex(dd).close for c in cs]);op=np.column_stack([prices[c].reindex(dd).open for c in cs]);sp=np.ones_like(cl);rd=np.zeros_like(cl,dtype=np.int32);dv=np.zeros_like(cl);pay=np.full(cl.shape,-1,dtype=np.int32)
    for (c,stamp),ratio in SPLITS.items():
        date=pd.Timestamp(stamp)
        if c in cs and date in dd:sp[dd.get_loc(date),cs.index(c)]=ratio;rd[dd.get_loc(date),cs.index(c)]=ROUNDING.get((c,stamp),0)
    for a in div[div.ts_code.isin(cs)].itertuples():
        if a.ex_date in dd:dv[dd.get_loc(a.ex_date),cs.index(a.ts_code)]=a.div_cash;pay[dd.get_loc(a.ex_date),cs.index(a.ts_code)]=dd.searchsorted(a.pay_date)
    ids=np.full((1,len(months),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
    for j,row in enumerate(months.itertuples()):
        z=h[h.entry.eq(row.entry)];ids[0,j,:len(z)]=[cs.index(c) for c in z.code];weights[0,j,:len(z)]=z.weight
    result=simulate(ids,weights,np.array([[dd.get_loc(x) for x in months.entry]],dtype=np.int32),np.array([len(dd)-1],dtype=np.int32),np.array([0],dtype=np.int32),np.array([[.0005,0.]]),np.array([5.]),cl,op,cl,sp,rd,dv,pay)
    assert np.allclose(result[0][0],closed.value,atol=1e-6);assert np.isclose(result[1][0],ct.fee.sum())
    # Also reproduce archived dashboard endpoint without changing that dashboard cache.
    oldend=pd.Timestamp('2026-11-11');oldnav,_,_,_=ledger(prices,h[h.entry.le(oldend)],days[days<=oldend],div,terminal=True);arch=json.loads((CACHE/'year_to_date.json').read_text(encoding='utf-8'))[0];assert np.isclose(oldnav.value.iloc[-1],arch['final'],atol=.011),(oldnav.value.iloc[-1],arch['final'])
    stats=pd.DataFrame(summaries);stats.to_csv(OUT/'account_metrics.csv',index=False)
    monthly=[];previous=10000.;bm=pd.read_csv(OUT/'ytd_benchmark.csv',parse_dates=['date']).set_index('date');prevbm=10000.
    for period,g in nav.groupby(nav.index.to_period('M')):
        last=g.value.iloc[-1];end=g.index[-1];fees=trades.loc[trades.date.dt.to_period('M').eq(period),'fee'].sum();gain=pnl[pnl.date.dt.to_period('M').eq(period)].groupby('code').pnl.sum().sort_values();t=months[months.entry.dt.to_period('M').eq(period)].iloc[0];sel=h[h.entry.eq(t.entry)];benchvalue=bm.loc[end,'value'];top=gain.tail(2);bottom=gain.head(2)
        monthly.append(dict(month=str(period),breadth=t.breadth,branch='强势倾斜' if t.breadth>=.7 else '低波配置',net_return=last/previous-1,pnl=last-previous,benchmark_return=benchvalue/prevbm-1,fees=fees,end_value=last,target='；'.join(f'{r.code} {r["name"]} {r.weight:.0%}' for _,r in sel.iterrows()),top_contributors='；'.join(f'{c} {v:+.2f}元' for c,v in top.items()),bottom_contributors='；'.join(f'{c} {v:+.2f}元' for c,v in bottom.items())));previous=last;prevbm=benchvalue
    monthly=pd.DataFrame(monthly);monthly.to_csv(OUT/'monthly_review.csv',index=False,encoding='utf-8-sig');h.to_csv(OUT/'monthly_targets.csv',index=False,encoding='utf-8-sig');contrib=pnl.groupby('code').pnl.sum().sort_values().rename('net_pnl').reset_index();contrib['name']=contrib.code.map(meta.name);contrib['category']=contrib.code.map(meta.category_proxy);contrib.to_csv(OUT/'ETF_contribution.csv',index=False,encoding='utf-8-sig')
    # Mark regime at actual entry, so holiday carryover is credited to its actual held regime.
    regime=months[['entry','breadth']].rename(columns={'entry':'date'});regime['state']=np.where(regime.breadth.ge(.7),'强势倾斜','低波配置');byday=pd.merge_asof(nav.reset_index(),regime,on='date');byday['daily_pnl']=nav.value.diff().fillna(nav.value.iloc[0]-10000).to_numpy();byday['price_state']=byday.state.shift().fillna(byday.state);byday['fee']=byday.date.map(trades.groupby('date').fee.sum()).fillna(0);byday['gross_pnl']=byday.daily_pnl+byday.fee
    attribution=byday.groupby('price_state').agg(days=('date','size'),gross_pnl=('gross_pnl','sum'));attribution['fees']=byday.groupby('state').fee.sum();attribution['net_pnl']=attribution.gross_pnl-attribution.fees;assert np.isclose(attribution.net_pnl.sum(),nav.value.iloc[-1]-10000);attribution.to_csv(OUT/'regime_actual_pnl.csv')
    current=pos[pos.date.eq(days[-1])].copy();current['name']=current.code.map(meta.name);current['actual_weight']=current.value/nav.value.iloc[-1];current.to_csv(OUT/'current_actual_positions.csv',index=False,encoding='utf-8-sig')
    checks=dict(frozen_archived_monthly_targets=True,source_meta_ETF=len(meta),source_selected_ETF=h.code.nunique(),monthly_signal_count=len(months),data_end=str(cutoff.date()),no_missing_hold_close=True,corporate_actions_reconciled=True,daily_attribution_reconciles=True,terminal_ledger_matches_existing_engine=True,old_dashboard_20261111_final_reproduced=float(oldnav.value.iloc[-1]),no_forced_liquidation_main_account=True,no_live_dashboard_change=True,targets_sha256=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest());(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    axs[0,0].plot(nav.index,nav.value/10000-1,label='策略：年初1万元');axs[0,0].plot(bm.index,bm.value/10000-1,label='沪深300ETF：同日建仓');axs[0,0].axvline(pd.Timestamp('2026-06-01'),c='gray',ls=':');axs[0,0].legend(fontsize=8);axs[0,0].set_title('年初起累计净收益（未强制平仓）')
    full=np.r_[10000.,nav.value];draw=full/np.maximum.accumulate(full)-1;axs[0,1].fill_between(nav.index,draw[1:]*100,0,alpha=.5);axs[0,1].set_title('年内回撤（%）')
    axs[1,0].bar(monthly.month,monthly.net_return*100,color=np.where(monthly.net_return.ge(0),'#c76558','#4b987e'));axs[1,0].tick_params(axis='x',rotation=45);axs[1,0].set_title('逐自然月净收益（%，11月未完）')
    jn=ledgers['六月独立账户'][0];jb=pd.read_csv(OUT/'june_benchmark.csv',parse_dates=['date']).set_index('date');axs[1,1].plot(jn.index,jn.value/10000-1,label='策略：六月1万元');axs[1,1].plot(jb.index,jb.value/10000-1,label='沪深300ETF');axs[1,1].legend(fontsize=8);axs[1,1].set_title('6月起独立账户，非全年账户截取')
    for ax in [axs[0,0],axs[1,1]]:ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    import matplotlib.dates as mdates
    for ax in [axs[0,0],axs[0,1],axs[1,1]]:
        ax.xaxis.set_major_locator(mdates.MonthLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%m月'));ax.tick_params(axis='x',labelsize=9)
    fig.suptitle(f'广度择势·2026回顾｜至{cutoff:%Y-%m-%d}｜佣金万五最低5元，ETF印花税0');fig.savefig(OUT/'strategy_2026.png',dpi=150);plt.close(fig)
    summary=stats.to_markdown(index=False);mview=monthly[['month','breadth','branch','net_return','pnl','benchmark_return','fees']].copy()
    for c in ['breadth','net_return','benchmark_return']:mview[c]=mview[c].map(lambda x:f'{x:.2%}')
    report=['# 广度择势ETF策略：2026年以来表现回顾','',f'数据截止{cutoff:%Y-%m-%d}；11月19日独立日线尚未齐备，不混用分钟报价。11月是不完整月份。本文是固定规则的历史重放，不是实盘账户记录，也不是新增样本外。','',
        '## 重点结论','',
        '年初1万元独立账户期末12445.60元，净收益24.456%；同日收盘建仓的沪深300ETF现金账户为-13.31%，算术超额37.766个百分点。六月1日收盘才开始的独立账户为9823.90元，净收益-1.761%，同期基准-16.25%，超额14.489个百分点。全年盈利并不意味着六月以后也赚到了钱。',
        '全年利润集中在1、2、5月（自然月净收益6.39%、6.65%、11.09%）。三个强势月份之后，六月亏9.30%、七月涨8.84%，八至十月又连续小亏，十一月至截止日回升1.61%。上半年强势行业赚钱、后期配置防守却缺少持续正收益，是本年最明显的分段特征。','',
        '## 为什么6月以后的体验弱于全年','',
        '低波是相对过去20日波动低，不保证未来上涨，更不等于现金或负市场Beta。六月低波组合中的钢铁、建材、物流、银行都有损耗；八至十月防守持仓也持续缓慢磨损。七月低波阶段曾明显反弹，说明它不是永远无效，但不能把偶尔反弹当稳定保本。',
        '另一个重要问题是月频切换的时间差：5月25日资产13891.10元，5月29日13182.60元，6月1日12609.70元。6月1日收盘才卖出5月强势旧仓，当天账户损失572.90元，其中旧仓价格损失522.90元，全部买卖手续费50元。6月亏损不能全部算到新低波组合头上；但随后低波组合继续损耗，也不能全怪切换滞后。',
        '从5月末全年账户13182.60元继续持有到本轮截止12445.60元，约-5.59%；六月新开户从6月1日收盘买入，避开当天旧仓下跌，且整手配置不同，结果是-1.76%。两者均正确，回答不同问题。',
        '年内最高资产13891.10元（5月25日）至6月30日谷底的最大回撤13.93%，截至11月18日仍未修复，谷底后已观察95个交易日。追强阶段积累了利润，但月频规则未能及时避开上涨末段反转；低波阶段随后未能收复此前高点。','',
        '## 收益来源与成本','',
        '全年的净贡献较大者为油气ETF561360约812.80元、有色512400约543.40元、半导体材料设备159516约416.90元、银行512800约382.90元；较大负贡献包括钢铁515210约-299.00元、旅游159766约-237.40元、物流516910约-234.20元、建材159745约-214.00元。正贡献说明策略在某些时段持有这些行业有利，不代表这些行业现在值得追买。完整贡献包含所有持仓阶段与该产品费用。',
        '年初账户累计86笔成交、手续费430元，相当于初始本金4.30%。每笔均触及最低5元；这不是无费重跑与净收益的精确差额，因为免手续费也会改变整手数量和后续路径。区间换手7.06倍、首次建仓后实际调仓10日。小账户分五只时，成本与整手误差值得持续关注。',
        '按收盘切换前后的真实持仓归因，强势状态价格/分红毛贡献2629.30元、费用115元、净贡献2514.30元；低波状态毛贡献246.30元、费用315元、净贡献-68.70元。低波分支并非全年价格贡献大幅为负，而是较小毛收益被成本吞噬，且期间承受了明显回撤。六月独立账户的价格/分红贡献合计仅+3.90元，扣180元费用后净亏176.10元。这是现有持仓路径的账本分解，不是无费用反事实收益，也不证明任意减少调仓都会改善。',
        '年初账户Alpha年化约39.03%、Beta约0.628；六月账户Alpha年化约6.34%、Beta约0.250。六月Alpha仍为正但净收益负：相对一个下跌市场模型表现较好，不等于账户赚钱，更不是剥离所有行业、规模与动量暴露后的纯能力。只观察不足一年，年化Alpha很容易受少数行情影响。','',
        '## 按实际持有状态归因','',attribution.to_markdown(),' ',
        '收盘切换当天的价格/分红贡献归切换前持仓状态，交易手续费归当日生效目标状态，避免把旧强势仓的当天下跌误算给低波新仓。状态贡献是人民币账本分解，不是两个独立策略的收益对比。','',
        '## 执行版本与样本','',
        '本轮按现有S001及每日执行代码，保留归档月末信号和目标，不引入尾盘、黄金、A改型或试验性换手缓冲。行业上涨广度≥70%选持续强势行业，按30/25/20/15/10%配权；其余选五只低波行业ETF，每只20%。强势筛选使用市场/风格调整后的20日收益A及前一20日A均高于同期行业中位数；不足五只按原低波顺序补齐。次月首个交易日收盘按目标差额交易，假设该价可成交，不额外加滑点。',
        '原始执行元数据720只ETF，实际每月从合格境内行业代表中选5只，不是从1274只分钟研究池重新选股；广度在原有约27—28行业代表中计算，不是所有A股或ETF的广度。全年11次归档信号，实际入选代码数及记录哈希见审计。保持策略历史口径才能解释原策略；本轮不偷偷扩池改策略。历史代表具有252日历史与流动性要求，新增ETF不得倒灌到早期。当前元数据与历史归属仍存在静态快照限制，本轮不能消除原研究设计的全部选择偏差。','',
        '本金各1万元，100份取整、现金不足按代码顺序减量，买卖佣金各万五且每笔最低5元，ETF印花税0，闲置现金未计息；复权事件逐项核对，持仓现金分红在除息确认应收、到账转现金，份额折算调整数量。主要结果按截止日市值计价，不在非调仓日假装卖出。另用末日强制清仓口径与原引擎逐日核对，并复现旧看板11月11日12400.50元，解释新旧结果差异。','',
        '## 账户指标','',summary,'',
        '收益率=期末资产/10000−1；年化=(期末资产/10000)^(365.25/区间自然日数)−1，年内年化不代表全年预测。波动率=日简单收益样本标准差×√252；夏普=日超额收益均值/样本标准差×√252。Alpha/Beta按r策略−rf=alpha日+beta×(r沪深300ETF复权−rf)+误差估计，alpha年=252×alpha日；该Alpha仅相对单一市场模型，不能当作已排除行业、规模与动量后的纯选股能力。风险指标不把首日佣金当跨日收益；累计净收益计入首日佣金。',
        '无风险利率来自当年中债1年国债到期收益率，不取0；严格用此前已知日期、滞后换算rf=(1+y/100)^(1/252)−1，最大沿用14自然日。当前缓存至11月11日，随后短区间沿用此前已知报价，非11月18日新报价；首末使用利率见表。原始来源：[中债收益率历史查询](https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery)。',
        '区间换手率=累计买卖成交额/(2×平均净资产)，含首次建仓、不含虚构末日清仓；调仓日数排除首次建仓，实际调仓频率为每月一次，本年另有首建仓。最大回撤含初始10000元；未修复即截至观察日未重回此前峰值，不能填0修复期。','',
        '## 逐月表现','',mview.to_markdown(index=False),'',
        '自然月结果包含月初首次交易前继承的旧仓收益，不能机械等同新目标组合的持有期收益；尤其五一和国庆假期后的首交易日收盘才调仓。逐日持仓/交易账本可核查。','',
        '## 每月目标','',h.to_markdown(index=False),'',
        '## 全年ETF净贡献','',contrib.to_markdown(index=False),'',
        '贡献按实际份额×价格变动加分红、份额折算并扣该ETF交易费用计算，所有ETF贡献之和与账户盈亏逐日精确核对；不是将各ETF区间涨幅直接相加。','',
        '## 最新实际模拟仓位','',current.to_markdown(index=False),'',
        '目标权重与实际权重因100份取整、现金和持有期涨跌不同。六月账户也从零独立建仓，不以全年账户6月净值当本金。','',
        '## 接下来值得检验什么','',
        '第一优先是低波分支的交易必要性：在不改变行业选择的前提下，冻结已研究的保留旧仓/差额触发方案，与当前方案做同池、同日期、同成本对照，检验是否既省费用又保留了反弹机会。六月毛贡献近零不足以证明降低费用后可获得高收益。',
        '第二是月频强弱切换的滞后风险，特别是强势阶段末期。先区分月末前已发生的回撤、次月首日旧仓损失和新低波仓损失，再跨历史检验事先定义的风险复核，不能只为避开2026年6月拟合一个阈值。',
        '第三是弱市机会来源。6月以来六次目标都在低波分支，A未承担五只ETF的强弱排序作用；该阶段体验差不能直接归咎于A失效。应单独检验低广度环境中“低波”“持续逆势相对强”“现金”的固定规则，保留反弹错失与交易成本。以上均为研究候选，本轮没有替换原策略。','',
        '![2026策略表现](strategy_2026.png)','',
        '[月度表现与贡献](monthly_review.csv) · [完整账户指标](account_metrics.csv) · [年初账户交易](ytd_trades.csv) · [六月账户交易](june_trades.csv) · [逐ETF贡献](ETF_contribution.csv) · [审计](checks.json)']
    (OUT/'广度择势2026年表现回顾.md').write_text('\n'.join(report),encoding='utf-8');print(stats.to_string(index=False));print(mview.to_string(index=False));print(contrib.to_string(index=False));print('REGIMES',attribution.to_string());print('FORCED LIQUIDATION',closed.value.iloc[-1])

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
