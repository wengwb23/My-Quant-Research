"""Monthly low-breadth pool/selection controls, three real cash-account replays."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import ledger
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_low_breadth_resilience_accounts_results'
STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'etf_dashboard_backtest_results'
NAMES=['原策略','广池低波','广池抗跌','抗跌行业分散']


def main():
    OUT.mkdir(exist_ok=True)
    fees=json.loads((ROOT/'etf_fee_policy.json').read_text());assert fees['commission_rate_each_side']==.0005 and fees['minimum_commission_cny_per_order']==5 and fees['strategy_simulated_sell_stamp_duty_rate']==0
    protocol=dict(rules=NAMES,selection='Original high-B target unchanged; low-B uses latest completed weekly broad feature observation no later than monthly signal, within preceding14calendar days. Sort vol20 ascending or raw_down_mean descending, liquidity then code; five20percent. Unavailable observation falls back original target, logged.',
        note='14days is stale-data guard, not fitted trade parameter; factors last60daily, beta252/60; no threshold optimization.',
        execution='Original monthly next firstsession close,10000CNY,100shares,commission.0005 min5 ETFstamp0; cash budget and actual dividends/splits; no terminal sale, no passive500 filtering.',
        end='2026-11-13 frozen native broad-store common cutoff, not latest Nov25',no_new_OOS=True,no_live_change=True)
    protocol.update(second_stage_exploration='After2022same-sector concentration diagnosis, fourth variant deduplicates known industry proxy, unknown preserved perindex; no correlation threshold tuning.',original_amount_floor_reused=5000,canonical_index_identity_check=True,exploratory_revisions='Liquidity floor reused after no-quote audit; exact identity aliases merged after duplicate audit; no parameter search or live edits.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    months=pd.read_parquet(CACHE/'months.parquet');original=pd.read_parquet(CACHE/'holdings.parquet')
    end=pd.Timestamp('2026-11-13')
    q=pd.read_parquet(ROOT/'research/results/research_low_breadth_resilience_results/analysis_panel.parquet')
    q=q[~q.key.isin(['富时中国国企开放共赢指数','粤港澳大湾区创新100指数'])].copy()
    # Apply the already-frozen S001 liquidity floor before ranking, without future gaps as an eligibility input.
    amount_rows=[]
    trade_cal=pd.read_parquet(STORE/'trade_calendar.parquet');trade_days=pd.DatetimeIndex(pd.to_datetime(trade_cal.loc[trade_cal.is_open.astype(int).eq(1),'cal_date'])).sort_values()
    for code,g in q.groupby('code'):
        bars=pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').sort_index()
        amount20=bars.amount.reindex(trade_days).rolling(20).mean()
        amount_rows.extend(dict(signal=d,code=code,amount20=float(v)) for d,v in amount20.reindex(g.signal).items())
    q=q.merge(pd.DataFrame(amount_rows),on=['signal','code'],validate='one_to_one')
    pd.DataFrame([dict(rows_before=len(q),rows_below_or_missing_original_amount_floor=int((~q.amount20.ge(5000)).sum()),floor=5000,amount_unit='thousand CNY; same5000 asS001')]).to_csv(OUT/'liquidity_exclusions.csv',index=False)
    q=q[q.amount20.ge(5000)].copy()
    exact=pd.read_csv(ROOT/'data/etf_index_reference_20261120/ETF_index_exact_name_mapping.csv')
    exact=exact[exact.status.eq('unique_exact_match')].set_index('key').index_codes.to_dict()
    exact.update({'上海证券交易所50成份指数':'000016.SH','上海证券交易所180成份指数':'000010.SH'})
    q['index_identity']=q.key.map(exact).fillna('text:'+q.key)
    before=len(q)
    q=q.sort_values(['signal','index_identity','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','index_identity'])
    (OUT/'identity_audit.json').write_text(json.dumps(dict(name_alias_rows_merged=before-len(q),index_identity_groups=q.index_identity.nunique(),rule='unique local exact-index code plus explicit SSE50/180 fullname aliases; otherwise preserve text, no guessed merges',historical_identity_changes_not_fully_certified=True),indent=2))
    mapping=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv').set_index('key').industry
    q['risk_group']=q.key.map(mapping).fillna('unknown:'+q.index_identity)
    dates=pd.DatetimeIndex(sorted(q.signal.unique()));targets={name:[] for name in NAMES};pool=[]
    for r in months.itertuples():
        if r.entry>end:continue
        base=original[original.entry.eq(r.entry)]
        j=dates.searchsorted(r.signal,side='right')-1
        obs=dates[j] if j>=0 else pd.NaT
        g=q[q.signal.eq(obs)] if pd.notna(obs) else q.iloc[:0]
        age=(r.signal-obs).days if pd.notna(obs) else None
        usable=len(g)>=5 and age is not None and age<=14
        pool.append(dict(signal=r.signal,entry=r.entry,status=r.status,breadth=r.breadth,source_observation=obs,age_days=age,pool=len(g),usable=usable,low_branch=bool(r.breadth<.7),fallback=bool(r.status=='ok' and r.breadth<.7 and not usable)))
        for name in NAMES:
            chosen=base
            if name!='原策略' and r.status=='ok' and r.breadth<.7 and usable:
                feature='vol20' if name=='广池低波' else 'raw_down_mean'
                selected=g.sort_values([feature,'liquidity','code'],ascending=[name=='广池低波',False,True])
                if name=='抗跌行业分散':selected=selected.drop_duplicates('risk_group')
                selected=selected.head(5)
                chosen=pd.DataFrame(dict(entry=r.entry,signal=r.signal,code=selected.code,weight=.2))
            targets[name].extend(chosen[['entry','signal','code','weight']].to_dict('records'))
    targets={name:pd.DataFrame(rows) for name,rows in targets.items()}
    audit=pd.DataFrame(pool);audit.to_csv(OUT/'monthly_pool.csv',index=False)
    for name,t in targets.items():t.to_parquet(OUT/f'targets_{name}.parquet',index=False)
    codes=sorted(set().union(*[set(t.code) for t in targets.values()])|{'510300.SH'})
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>=pd.Timestamp('2010-01-01'))&(days<=end)];assert days[-1]==end
    parts=[pd.read_parquet(STORE/f'daily/{code}.parquet') for code in codes]
    p=pd.concat(parts,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    close=p.pivot(index='date',columns='ts_code',values='close').reindex(index=days,columns=codes)
    opening=p.pivot(index='date',columns='ts_code',values='open').reindex_like(close)
    af=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(close)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
    div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date)
    # Research-only reconciliation against the fund's contemporaneous official announcement.
    conflict=div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))
    if conflict.any():
        assert np.isclose(div.loc[conflict,'div_cash'],.1818).any()
        assert div.loc[conflict,'div_cash'].isin([.1,.1818]).all()
        div=div[~(conflict&np.isclose(div.div_cash,.1))]
    (OUT/'dividend_corrections.json').write_text(json.dumps(dict(code='512390.SH',ex_date='2024-06-24',pay_date='2024-06-27',div_cash=.1818,discarded_duplicate=.1,announcement='2024-06-19',source='https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-06-19/512390_20240619_1FIK.pdf',raw_store_unchanged=True),indent=2))
    assert not div.duplicated(['ts_code','ex_date']).any()
    # Verified 1:2 split; research-process registry only, no live source mutation.
    SPLITS[('512040.SH','20231011')]=2.
    (OUT/'split_corrections.json').write_text(json.dumps(dict(code='512040.SH',effective_date='2023-10-11',ratio=2.,announcement_date='2023-09-27',source='https://www.sse.com.cn/disclosure/fund/announcement/c/new/2023-09-27/512040_20230927_B1UN.pdf',live_files_unchanged=True),indent=2))
    action_errors=[];quote_errors=[]
    for name,t in targets.items():
        for row in t.itertuples():
            following=months.entry[months.entry.gt(row.entry)];stop=min(end,following.min()) if len(following) else end
            sl=af[row.code].loc[row.entry:stop]
            for d in sl.index[sl.diff().abs().gt(1e-9)]:
                if (row.code,d.strftime('%Y%m%d')) not in SPLITS and not (div.ts_code.eq(row.code)&div.ex_date.eq(d)).any():action_errors.append(dict(rule=name,code=row.code,date=d))
            bad=close[row.code].loc[row.entry:stop].isna()
            quote_errors.extend(dict(rule=name,code=row.code,date=d) for d in bad.index[bad])
    pd.DataFrame(action_errors,columns=['rule','code','date']).drop_duplicates().to_csv(OUT/'unresolved_actions.csv',index=False)
    pd.DataFrame(quote_errors,columns=['rule','code','date']).drop_duplicates().to_csv(OUT/'held_missing_quotes.csv',index=False)
    assert not action_errors,('Unresolved actions: no unverified cash results',action_errors[:10])
    # Missing quotes only on non-rebalance dates: explicitly mark at last known close; never synthesize execution prices.
    for row in quote_errors:
        assert row['date'] not in set(months.entry), ('Missing quote on planned execution',row)
        assert not (div.ts_code.eq(row['code'])&div.ex_date.eq(row['date'])).any(), ('Action on missing mark',row)
        assert (row['code'],row['date'].strftime('%Y%m%d')) not in SPLITS
    marks=close.ffill()

    sp=np.ones(close.shape);rd=np.zeros(close.shape,dtype=np.int32);dv=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
    for (code,stamp),ratio in SPLITS.items():
        d=pd.Timestamp(stamp)
        if code in codes and d in days:sp[days.get_loc(d),codes.index(code)]=ratio;rd[days.get_loc(d),codes.index(code)]=ROUNDING.get((code,stamp),0)
    for row in div.itertuples():
        if row.ex_date in days:dv[days.get_loc(row.ex_date),codes.index(row.ts_code)]=row.div_cash;pay[days.get_loc(row.ex_date),codes.index(row.ts_code)]=days.searchsorted(row.pay_date)
    sys.path.insert(0,str(ROOT/'research/results/research_stage_execution_review_results'))
    from passive_engine import simulate_passive
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(CACHE/'rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    known=pd.merge_asof(pd.DataFrame({'date':days}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf=(1+known.shift()/100)**(1/252)-1
    market=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    windows=[('2010以来',pd.Timestamp('2010-01-01'),end),('近五年',end-pd.DateOffset(years=5),end),('近三年',end-pd.DateOffset(years=3),end),('近一年',end-pd.DateOffset(years=1),end),('2026六月',pd.Timestamp('2026-06-01'),end)]
    windows += [(f'{year}独立',pd.Timestamp(year,1,1),min(end,pd.Timestamp(year,12,31))) for year in range(2020,2027)]
    rows=[];curves=[];outputs={}
    for label,start,stop in windows:
        dd=days[(days>=start)&(days<=stop)];offset=days.get_loc(dd[0]);finish=offset+len(dd)
        mm=months[months.entry.ge(dd[0])&months.entry.le(dd[-1])]
        ids=np.full((len(NAMES),len(mm),5),-1,dtype=np.int32);w=np.zeros(ids.shape)
        for k,name in enumerate(NAMES):
            for j,date in enumerate(mm.entry):
                z=targets[name][targets[name].entry.eq(date)];ids[k,j,:len(z)]=[codes.index(c) for c in z.code];w[k,j,:len(z)]=z.weight
        entries=np.tile(np.array([dd.get_loc(d) for d in mm.entry],dtype=np.int32),(len(NAMES),1));pi=pay[offset:finish].copy();pi[pi>=0]-=offset
        for cost,rate,minimum in [('standard',.0005,5.),('double',.001,10.)]:
            output=simulate_passive(ids,w,entries,np.full(len(NAMES),len(dd)-1,dtype=np.int32),np.zeros(len(NAMES),dtype=np.int32),np.tile([rate,0.],(len(NAMES),1)),np.full(len(NAMES),minimum),marks.fillna(0).to_numpy()[offset:finish],opening.fillna(0).to_numpy()[offset:finish],close.fillna(0).to_numpy()[offset:finish],sp[offset:finish],rd[offset:finish],dv[offset:finish],pi,np.zeros((len(NAMES),len(mm))),np.ones(len(NAMES),dtype=np.int32),np.ones((len(NAMES),len(mm),len(codes))),np.zeros(len(NAMES)))
            outputs[label,cost]=output
            for k,name in enumerate(NAMES):
                v=output[0][k];assert np.isfinite(v).all()
                ret=pd.Series(v,index=dd).pct_change(fill_method=None);z=pd.concat([(ret-rf.reindex(dd)).rename('y'),(market.reindex(dd)-rf.reindex(dd)).rename('x')],axis=1).iloc[1:].dropna()
                beta,alpha=np.polyfit(z.x,z.y,1);ex=ret-rf.reindex(dd)
                path=np.r_[10000.,v];draw=path/np.maximum.accumulate(path)-1;trough=int(draw.argmin());peak=int(np.flatnonzero(path[:trough+1]==path[:trough+1].max())[-1]);hits=np.flatnonzero(path[trough+1:]>=path[peak]);repair=int(hits[0]+1) if len(hits) else None
                elapsed=(dd[-1]-dd[0]).days;t=targets[name];first=t.loc[t.entry.between(dd[0],dd[-1]),'entry'].min()
                rows.append(dict(window=label,rule=name,cost=cost,requested_start=str(start.date()),start=str(dd[0].date()),end=str(dd[-1].date()),first_trade=str(first.date()) if pd.notna(first) else None,first_signal=str(mm.loc[mm.status.eq('ok'),'signal'].min().date()),unavailable_months=int(mm.status.ne('ok').sum()),final=v[-1],net_return=v[-1]/10000-1,cagr=(v[-1]/10000)**(365.25/elapsed)-1,volatility=ret.std()*np.sqrt(252),sharpe=ex.mean()/ex.std()*np.sqrt(252) if ex.notna().sum()==len(dd)-1 else np.nan,alpha=alpha*252,beta=beta,regression_observations=len(z),regression_first=str(z.index.min().date()),max_drawdown=draw[trough],peak=str(dd[max(0,peak-1)].date()),trough=str(dd[max(0,trough-1)].date()),peak_to_trough_trading_days=trough-peak,recovery=str(dd[trough+repair-1].date()) if repair else None,recovery_trading_days=repair,peak_to_recovery_trading_days=trough-peak+repair if repair else None,unrecovered_observation_days=len(dd)-trough if repair is None else None,turnover=output[2][k]/(2*np.mean(v)),rebalance_days=int(output[4][k]),rebalance_per_year=output[4][k]*365.25/elapsed,orders=int(output[3][k]),fees=output[1][k]))
                curves.extend(dict(window=label,rule=name,cost=cost,date=d,value=value) for d,value in zip(dd,v))
        print('ACCOUNT',label,flush=True)
    stats=pd.DataFrame(rows);stats.to_csv(OUT/'metrics.csv',index=False);curves=pd.DataFrame(curves);curves.to_parquet(OUT/'daily_nav.parquet',index=False)
    checks=[];monthlyrows=[];contributionrows=[]
    metadata=pd.read_parquet(STORE/'catalog.parquet').drop_duplicates('ts_code').set_index('ts_code')
    # Independent ledger verifies every day, not merely the final value.
    for label,start,stop in [z for z in windows if z[0] in ['2021独立','2022独立','2023独立','2026六月']]:
        dd=days[(days>=start)&(days<=stop)]
        for k,name in enumerate(NAMES):
            t=targets[name];t=t[t.entry.between(dd[0],dd[-1])];prices={code:pd.DataFrame({'close':marks[code].reindex(dd).fillna(0.)}) for code in t.code.unique()}
            assert all(z.close.ge(0).all() for z in prices.values())
            nav,trades,pnl,positions=ledger(prices,t,dd,div);fast=outputs[label,'standard'];assert np.allclose(nav.value,fast[0][k],atol=1e-6);assert np.isclose(trades.fee.sum(),fast[1][k])
            prev=10000.
            for period,g in nav.groupby(nav.index.to_period('M')):
                last=g.value.iloc[-1]
                monthlyrows.append(dict(window=label,rule=name,month=str(period),net_return=last/prev-1,pnl=last-prev,fees=trades.loc[trades.date.dt.to_period('M').eq(period),'fee'].sum()))
                prev=last
            for code,gain in pnl.groupby('code').pnl.sum().items():
                contributionrows.append(dict(window=label,rule=name,code=code,name=metadata.at[code,'name'],net_pnl=gain))
            assert np.isclose(pnl.pnl.sum(),nav.value.iloc[-1]-10000.,atol=1e-6)
            checks.append(dict(window=label,rule=name,daily_ledger_match=True))
            if label=='2026六月':trades.to_csv(OUT/f'june_trades_{name}.csv',index=False)
    pd.DataFrame(monthlyrows).to_csv(OUT/'monthly_actual_pnl.csv',index=False)
    pd.DataFrame(contributionrows).to_csv(OUT/'ETF_actual_contribution.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'ledger_checks.csv',index=False)
    coverage=dict(metadata_source_products=1283,local_catalog_products=len(pd.read_parquet(STORE/'catalog.parquet')),selected_target_ETF_union=len(codes)-1,source_feature_ETF=q.code.nunique(),source_liquidity_floor=5000,source_index_groups=q.key.nunique(),canonical_identity_groups=q.index_identity.nunique(),valid_months=int(audit.status.eq('ok').sum()),missing_target_months=int(audit.status.ne('ok').sum()),low_B_months=int((audit.status.eq('ok')&audit.low_branch).sum()),fallback_months=int(audit.fallback.sum()),end=str(end.date()),rates_last=str(rates.date.max().date()),held_quote_gaps=len(pd.DataFrame(quote_errors).drop_duplicates()) if quote_errors else 0,missing_execution_quotes=0,marking_policy='last observed close for intramonth quote gaps; raw execution quotes never filled',unresolved_held_actions=0,target_hash=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest(),no_new_OOS=True,no_live_change=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,label in zip(axs.flat,['近五年','近三年','近一年','2026六月']):
        for name in NAMES:
            z=curves[curves.window.eq(label)&curves.cost.eq('standard')&curves.rule.eq(name)];ax.plot(z.date,z.value/10000-1,label=name)
        ax.set_title(label+'独立1万元');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend();ax.tick_params(axis='x',rotation=25)
    fig.suptitle('只改变低广度选择｜强势分支不变｜万五最低5元、ETF印花税0');fig.savefig(OUT/'account_results.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,label in zip(axs,['近五年','2026六月']):
        for name in NAMES:
            z=curves[curves.window.eq(label)&curves.cost.eq('standard')&curves.rule.eq(name)];v=np.r_[10000.,z.value];draw=(v/np.maximum.accumulate(v)-1)[1:];assert (draw<=1e-12).all();ax.plot(z.date,draw,label=name)
        ax.set_title(label+'回撤');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend();ax.tick_params(axis='x',rotation=25)
    fig.savefig(OUT/'drawdown_results.png',dpi=160);plt.close(fig)
    # Independent same-start benchmark accounts; unavailable prelisting history stays unavailable.
    benchmark=[]
    for label,start,stop in windows:
        dd=days[(days>=start)&(days<=stop)];bp=p[p.ts_code.eq('510300.SH')].set_index('date').sort_index().reindex(dd)
        if not bp.close.gt(0).all():benchmark.append(dict(account=label,status='unavailable_before_listing'));continue
        from review_strategy_2026 import metrics as reference_metrics
        btg=pd.DataFrame([dict(entry=dd[0],code='510300.SH',weight=1.)]);bn,bt,_,_=ledger({'510300.SH':bp},btg,dd,div)
        benchmark.append(reference_metrics(bn,bt,market,rates,label))
    pd.DataFrame(benchmark).to_csv(OUT/'benchmark_metrics.csv',index=False)
    write_report(stats,coverage,audit)
    from build_low_breadth_review import main as build_review
    build_review()
    print(stats[stats.cost.eq('standard')].pivot(index='window',columns='rule',values='net_return').to_string())


def write_report(stats,coverage,audit):
    standard=stats[stats.cost.eq('standard')];ret=standard.pivot(index='window',columns='rule',values='net_return');text=['# 低广度抗跌选择：广池月频现金账户验证','',
        '从原低广度规则出发，把选法与扩池分开。三组强势分支完全相同；原版用冻结行业低波目标，广池低波选五只最低20日波动，广池抗跌选五只过去60日大盘下跌日实际平均收益最高的ETF。均为月频、五只各20%，不加入本轮已失败的残差韧性C门槛。','',
        '## 独立账户净收益','',ret.to_markdown(floatfmt='.5f'),'','表中0.01表示1%。2026独立/六月和近一年等均使用新的一万元现金，不截取旧账户仓位。','',
        '抗跌行业分散为看到2022年同持三只军工ETF后追加的探索性对照：按同样抗跌排序，能映射到同一行业者最多一只；未映射指数各自保留，不猜测成分归属。映射是静态主题行业代理，混合风格指数仍可能重复暴露，历史标签不完全可还原；不能将该追加候选当独立验证。', '', '本轮执行审计先发现宽泛坐标池含极低成交产品、部分持有日无成交报价。随后复用S001已固定的过去20交易日平均成交额至少5000千元门槛，作为账户可交易池的事前过滤；没有按未来缺报价名单排除产品，也未搜索流动性阈值。这是执行诊断后的研究修订，不冒称完全事前冻结。四周机制实验仍保留原宽泛观测池，两个实验的样本不同。','', '## 时点与样本','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '统一冻结2026-11-13以保证广池原生存储完整，不声称截至11月25日。最新完整周信号在月末之前可见；沿用该周事前流动性代表与因子，到次月首交易日收盘才成交。因子观察比月末早几日，月度B仍用原归档，不把周因子伪装为月末即时重算。14自然日最大陈旧度仅作数据保护，不做收益寻优；缺少至少五个有效代表就回退原目标，逐月记录。',
        '主样本明确剔除名称未含AH但实际包括港股的富时中国国企开放共赢、粤港澳大湾区创新100两类指数；此前混合口径保留在mixed_scope_sensitivity作外部资产范围敏感性，不能当纯A股表现。主样本来自相关境内股票ETF源1283产品的历史代表全集，不混入债券/海外品种；使用全部可计算的历史候选，含上市预热与原源池限制。主账户再用本地精确指数代码映射及上证50/180全称别名合并同一指数，按过去流动性选代表，防止上证50不同写法重复买入；其余未知不猜测合并。名称与改指数历史仍不全、退市覆盖不全限制；不同指数可重复暴露，广池五只未按大行业去重，可能集中相近银行/能源指数，这是扩池的真实风险，不是五个独立行业。',
        '2010档有缺目标月份，2014年才首次可执行；归档信号无效时三组按原引擎清出/现金，故该档只是受限回放，不是完整长期业绩。近五/三/一年及2020—2026月度目标完整性见指标。无新样本外，没有修改S001/看板。','',
        '## 完整账户指标','',stats.to_markdown(index=False,floatfmt='.6f'),'','双侧佣金万五最低5元、100份整手、ETF印花税零，现金不计息，股息应收/到账与已知份额折算入账，期末不强制卖出；压力情景佣金及最低费同时加倍。不含额外滑点与盘口成交约束。',
        '中国1年国债按历史滞后已知利率，14日容忍；夏普/波动按252日，年化按自然日，Alpha/Beta对510300复权超额收益带截距回归，Alpha日截距×252。早期基准未上市的回归样本起点与数量另列。回撤纳入初始本金，未修复以谷底后观察天数表示；换手为买卖额/(2×平均净值)，rebalance_days不含首次建仓，计划月度。首日成本入净收益、相邻日收益统计不含首日前现金回报。',
        '逐个审计选中持有区间调整因子变化，均有现金分红或已知折算解释；已解释原档中分红冲突与补充折算，研究副本不修改原数据。持有期少数缺报价仅在非调仓日按上一已知收盘估值，并记录在held_missing_quotes.csv；没有伪造开收盘成交价，若调仓日缺原始报价则直接停止回测。2021、2022、2023、2026六月四个区间四组共十六个独立日账本逐日核对快速引擎。','',
        '![现金账户](account_results.png)','',
        '[完整指标](metrics.csv) · [逐月候选池与陈旧度](monthly_pool.csv) · [独立账本核对](ledger_checks.csv) · [未解释行动](unresolved_actions.csv)']
    (OUT/'低广度广池抗跌与低波现金回测.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
