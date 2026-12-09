"""Company guidance revisions, distinct from analyst surprises and live allocation."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context
from research_etf_three_drivers import INDEX

OUT=ROOT/'research/results/research_etf_guidance_revision_results'
SOURCE=ROOT/'research/results/research_etf_three_drivers_v2_results'

def revision_pairs(frame):
    """Only adjacent, distinct announcement dates for the same fiscal period."""
    z=frame.copy()
    for c in ['ann_date','end_date','first_ann_date']:z[c]=pd.to_datetime(z[c],errors='coerce')
    for c in ['net_profit_min','net_profit_max']:z[c]=pd.to_numeric(z[c],errors='coerce')
    z=z.dropna(subset=['ann_date','end_date'])
    rows=[];rejected=[]
    for (code,period),g in z.groupby(['ts_code','end_date']):
        keys=['ann_date','net_profit_min','net_profit_max','first_ann_date']
        g=g.drop_duplicates(keys).sort_values('ann_date')
        if g.ann_date.duplicated().any():
            rejected.append(dict(code=code,period=str(period),reason='conflicting same-date rows'));continue
        if len(g)<2:continue
        first=g.iloc[0]
        if first.first_ann_date!=first.ann_date:
            rejected.append(dict(code=code,period=str(period),reason='first version not observed'));continue
        prior=first
        for current in g.iloc[1:].itertuples():
            vals=np.array([prior.net_profit_min,prior.net_profit_max,current.net_profit_min,current.net_profit_max],dtype=float)
            valid=np.isfinite(vals).all() and vals[0]<=vals[1] and vals[2]<=vals[3]
            if current.first_ann_date!=first.ann_date or prior.first_ann_date!=first.ann_date or not valid:
                rejected.append(dict(code=code,period=str(period),reason='inconsistent lineage or bounds'))
                prior=g[g.ann_date.eq(current.ann_date)].iloc[0];continue
            oldmid=(vals[0]+vals[1])/2;newmid=(vals[2]+vals[3])/2;den=abs(oldmid)+abs(newmid)
            change=2*(newmid-oldmid)/den if den else 0.
            state='up' if newmid>oldmid else 'down' if newmid<oldmid else 'same'
            # Entire interval moves beyond the previous interval: stricter sensitivity.
            clear='up' if vals[2]>vals[1] else 'down' if vals[3]<vals[0] else 'overlap'
            rows.append(dict(code=code,period=period,announcement=current.ann_date,previous_announcement=prior.ann_date,first_announcement=first.ann_date,
                old_low=vals[0],old_high=vals[1],new_low=vals[2],new_high=vals[3],revision=change,state=state,clear=clear,
                annual=period.month==12,notice_gap=(current.ann_date-prior.ann_date).days))
            prior=g[g.ann_date.eq(current.ann_date)].iloc[0]
    return pd.DataFrame(rows),pd.DataFrame(rejected)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(created=datetime.now().astimezone().isoformat(),primary='Same stock/fiscal period, adjacent guidance versions. First announcement must be present, same-date conflicts excluded, first_ann_date lineage consistent. Up/down defined by midpoint movement; non-overlapping intervals sensitivity.',
        publication='Exclude revisions on or after earliest observed same-period financial indicator announcement; same-day timing unresolved -> conservative exclusion. Historical first versions may still be backfilled: structural checks do not certify archival vintages.',
        membership='At announcement only stocks in latest snapshot of one of fixed6 benchmarks, snapshot at least31days old and at most180days old. If multiple indices, choose largest normalized benchmark constituent weight, code tie-break.',
        breadth='Last strictly preceding market session,20day advance fraction of latest monthly original industry representatives known before event, age<=45days. Proxy daily breadth, low<.7.',
        returns='First market session strictly after announcement close as entry; next20 and60 sessions exit. Prior20 ends strictly before announcement. Raw price returns minus CSI300ETF and assigned sectorETF if available; no forward-filled missing stock quotes. No transaction feasibility or net account claim.',
        inference='Primary full and annual events, low and all. Monthly-cluster event means and same-announcement-month up-minus-down. 5000 circular6calendar-month bootstrap including empty months; stock-cluster bootstrap sensitivity. Paired sample counts, yearly, leave-one-sector and leave-one-year. Multiple exploration unadjusted.',
        limitation='2019-2026 six-sector historical constituent coverage; no market-wide or causal inference; guidance revision is NOT analyst consensus surprise. Live strategy/dashboard untouched.')
    p=OUT/'protocol.json'
    if not p.exists():p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    protected={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/etf_daily_review.py',ROOT/'src/etf_review_dashboard.py',ROOT/'etf_strategy_weights.py',ROOT/'etf_frozen_tracking.py']}
    frames=[pd.read_parquet(p) for p in (ROOT/'data/earnings_guidance').glob('*.parquet')]
    z=pd.concat([f.dropna(axis=1,how='all') for f in frames if not f.empty],ignore_index=True)
    pairs,rejected=revision_pairs(z);pairs.to_parquet(OUT/'candidate_pairs.parquet',index=False);rejected.to_json(OUT/'rejected_lineage.json',orient='records',force_ascii=False,indent=2)
    base,groups,px,_=context();dates=px.index
    prices=pd.read_parquet(SOURCE/'stock_prices.parquet').pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    w=pd.read_parquet(SOURCE/'index_weights.parquet');w['date']=pd.to_datetime(w.trade_date)
    snapshots={index:{d:g.assign(normalized_weight=g.weight/g.weight.sum()).set_index('con_code') for d,g in f.groupby('date')} for index,f in w.groupby('index_code')}
    financial={}
    for code in pairs.code.unique():
        p=SOURCE/'raw'/f'{code}_financial.parquet'
        if p.exists():
            f=pd.read_parquet(p);f['ann']=pd.to_datetime(f.ann_date,errors='coerce');f['period']=pd.to_datetime(f.end_date,errors='coerce');financial[code]=f
    etf_for={index:etf for etf,index in INDEX.items()};kept=[];exclusions=[]
    for r in pairs.itertuples():
        reason=None;f=financial.get(r.code)
        if f is None:reason='financial publication data unavailable'
        elif ((f.period.eq(r.period))&(f.ann.le(r.announcement))).any():reason='same-period financial report already observed'
        membership=[]
        for index,snaps in snapshots.items():
            available=[d for d in snaps if d<=r.announcement-pd.Timedelta(days=31)]
            if available:
                d=max(available);g=snaps[d]
                if (r.announcement-d).days<=180 and r.code in g.index:membership.append((float(g.at[r.code,'normalized_weight']),index,d))
        if not membership:reason=reason or 'not historical member'
        before=int(dates.searchsorted(r.announcement,side='left'))-1;entry=int(dates.searchsorted(r.announcement,side='right'))
        previous=base[base.signal.lt(r.announcement)]
        if previous.empty or before<20 or entry+20>=len(dates):reason=reason or 'market history or future label unavailable'
        elif (r.announcement-previous.iloc[-1].signal).days>45:reason=reason or 'stale breadth basket'
        if r.code not in prices:reason=reason or 'stock price missing'
        if reason:
            exclusions.append(dict(code=r.code,announcement=str(r.announcement),reason=reason));continue
        _,index,snapshot=sorted(membership,key=lambda x:(-x[0],x[1]))[0]
        j=base.index.get_loc(previous.index[-1]);basket=groups[j].index
        breadth=float((px.iloc[before][basket]/px.iloc[before-20][basket]-1).gt(0).mean())
        levels=prices[r.code].iloc[[before-20,before,entry,entry+20]]
        if levels.isna().any() or levels.le(0).any():
            exclusions.append(dict(code=r.code,announcement=str(r.announcement),reason='missing genuine price at required date'));continue
        row=r._asdict();row.pop('Index');row.update(sector=index,sector_etf=etf_for[index],snapshot=snapshot,breadth=breadth,low=breadth<.7,entry=dates[entry],year=r.announcement.year)
        stock_pre=levels.iloc[1]/levels.iloc[0]-1
        row['pre20']=stock_pre-(px.iloc[before]['510300.SH']/px.iloc[before-20]['510300.SH']-1)
        row['raw_pre20']=stock_pre
        for horizon in [20,60]:
            end=entry+horizon
            row[f'raw{horizon}']=np.nan;row[f'post{horizon}']=np.nan;row[f'sector{horizon}']=np.nan
            if end>=len(dates):continue
            a=prices.iloc[entry][r.code];b=prices.iloc[end][r.code]
            if not np.isfinite([a,b]).all() or min(a,b)<=0:continue
            raw=b/a-1;row[f'raw{horizon}']=raw;row[f'post{horizon}']=raw-(px.iloc[end]['510300.SH']/px.iloc[entry]['510300.SH']-1)
            etf=etf_for[index];sa=px.iloc[entry][etf];sb=px.iloc[end][etf]
            if np.isfinite([sa,sb]).all() and min(sa,sb)>0:row[f'sector{horizon}']=raw-(sb/sa-1)
        kept.append(row)
    events=pd.DataFrame(kept);assert len(events)>0
    assert (events.previous_announcement<events.announcement).all() and (events.entry>events.announcement).all()
    assert (events.announcement-events.snapshot).dt.days.ge(31).all()
    assert not events.duplicated(['code','period','announcement']).any()
    events.to_parquet(OUT/'events.parquet',index=False);pd.DataFrame(exclusions).to_json(OUT/'excluded_events.json',orient='records',force_ascii=False,indent=2)
    summary,paired,leave=analyze(events)
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in protected.items())
    checks=dict(candidate_pairs=len(pairs),eligible_events=len(events),stocks=int(events.code.nunique()),low_events=int(events.low.sum()),annual_events=int(events.annual.sum()),lineage_rejections=len(rejected),date_checks=True,live_hashes_unchanged=True,exclusions=pd.DataFrame(exclusions).reason.value_counts().to_dict())
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    report(events,summary,paired,leave,checks)
    print(json.dumps(checks,ensure_ascii=False,indent=2));print(summary.query("sample=='all_periods' and outcome=='post20' and definition=='midpoint'").round(5).to_string(index=False));print(paired.query("sample=='all_periods' and outcome=='post20'").round(5).to_string(index=False))

def analyze(events):
    e=events.copy();e['month']=e.announcement.dt.to_period('M');calendar=pd.period_range(e.month.min(),e.month.max(),freq='M');n=len(calendar)
    rng=np.random.default_rng(2026111377);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def interval(g,outcome):
        if len(g)<2 or g.month.nunique()<2:return [np.nan,np.nan]
        sums=g.groupby('month')[outcome].sum().reindex(calendar,fill_value=0).to_numpy();cnt=g.groupby('month')[outcome].count().reindex(calendar,fill_value=0).to_numpy()
        den=cnt[ix].sum(1);boot=sums[ix].sum(1)/np.maximum(den,1)
        return np.quantile(boot[den>0],[.025,.975])
    summaries=[];paired=[];leave=[]
    for sample,z in [('all_periods',e),('annual',e[e.annual])]:
      for scope,s in [('all',z),('low',z[z.low])]:
       for definition,col in [('midpoint','state'),('nonoverlap','clear')]:
        for state in ['up','down']:
         for outcome in ['pre20','post20','post60','sector20']:
          g=s[s[col].eq(state)].dropna(subset=[outcome]);lo,hi=interval(g,outcome)
          # Stock-cluster bootstrap: a sensitivity to repeat-company dependence.
          bystock=g.groupby('code')[outcome].agg(['sum','count']);k=len(bystock)
          if k>=2:
           si=rng.integers(0,k,(5000,k));boot=bystock['sum'].to_numpy()[si].sum(1)/bystock['count'].to_numpy()[si].sum(1);slo,shi=np.quantile(boot,[.025,.975])
          else:slo=shi=np.nan
          summaries.append(dict(sample=sample,scope=scope,definition=definition,state=state,outcome=outcome,events=len(g),stocks=k,months=g.month.nunique(),mean=g[outcome].mean(),ci_low=lo,ci_high=hi,stock_ci_low=slo,stock_ci_high=shi))
       for outcome in ['post20','sector20']:
        v=pd.Series({m:g[g.state.eq('up')][outcome].mean()-g[g.state.eq('down')][outcome].mean() for m,g in s.groupby('month') if g.state.eq('up').any() and g.state.eq('down').any()},dtype=float).dropna()
        tmp=pd.DataFrame({'month':v.index,'value':v.to_numpy()});lo,hi=interval(tmp,'value')
        paired.append(dict(sample=sample,scope=scope,outcome=outcome,months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
    low=e[e.low]
    for label,s in [(f'year_{y}',g) for y,g in low.groupby('year')]+[(f'omit_sector_{sector}',low[low.sector.ne(sector)]) for sector in sorted(low.sector.unique())]+[(f'omit_year_{y}',low[low.year.ne(y)]) for y in sorted(low.year.unique())]:
        for state in ['up','down']:
            g=s[s.state.eq(state)];lo,hi=interval(g,'post20');leave.append(dict(group=label,state=state,events=len(g),mean=g.post20.mean(),ci_low=lo,ci_high=hi))
    for name,rows in [('summary',summaries),('same_month_spreads',paired),('leave_one',leave)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    return pd.DataFrame(summaries),pd.DataFrame(paired),pd.DataFrame(leave)

def report(events,summary,paired,leave,checks):
    lines=['# 公司业绩预告修订：低广度事件检验','','公司上调预告不等于超过市场预期。本研究不依赖券商预测，检验同一公司同一报告期的公开预告区间变化。它是个股事件诊断，不是ETF交易策略回测。','','## 数据与时序','',f'结构可比的修订对{checks["candidate_pairs"]}组；过滤历史成员、公告前是否已公布正式财务指标、价格和广度可用性后，保留{checks["eligible_events"]}次，覆盖{checks["stocks"]}只股票，其中低广度{checks["low_events"]}次、年度报告期{checks["annual_events"]}次。',
    '同报告期相邻公告的净利润区间中点提高为上调、下降为下调。更严格口径要求整个新区间高于或低于旧区间。必须能观察到首次公告，且各次first_ann_date一致；冲突的同日记录被排除。字段一致不代表已核对不可修改的原始公告，历史回填风险仍在。',
    '同一报告期财务指标已经公告的修订不纳入主要样本，避免把已经公开的业绩当新消息；这个检查仍依赖历史数据库保留的公告日期。',
    '仅限六类指数的历史成分股，季度权重滞后31天、最旧180天。公告前最近月度原行业代表作为事件广度代理，按公告前最后一个交易日计算20日广度，低广度为B<0.7。并非逐日重建完整市场池。',
    '公告后第一个市场交易日收盘为起点，20日为主、60日为敏感性，公告前20日严格在公告日前结束。个股缺失报价不向前填充。收益减沪深300ETF或所属行业ETF价格收益；未核查停牌、涨跌停、ST或实际成交，不是回归Alpha，也不是可实现净收益。','','## 主要结果','','| 报告期 | 市场 | 修订 | 事件数 | 股票数 | 公告月份 | 后20日相对300均值 | 95%区间 |','|---|---|---|---:|---:|---:|---:|---|']
    for r in summary[(summary.definition.eq('midpoint'))&summary.outcome.eq('post20')].itertuples():lines.append(f'| {r.sample} | {r.scope} | {r.state} | {r.events} | {r.stocks} | {r.months} | {r.mean:.2%} | [{r.ci_low:.2%}, {r.ci_high:.2%}] |')
    lines+=['','## 同一公告月份的上调减下调','','| 报告期 | 市场 | 对照 | 配对月份 | 差值 | 95%区间 |','|---|---|---|---:|---:|---|']
    for r in paired.itertuples():lines.append(f'| {r.sample} | {r.scope} | {r.outcome} | {r.months} | {r.spread:.2%} | [{r.ci_low:.2%}, {r.ci_high:.2%}] |')
    lines+=['','全部公告前、20/60日、行业对照、区间不重叠定义及股票聚类区间见summary.csv；逐年及逐行业剔除见leave_one.csv。主要区间使用5000次6个日历月分块重采样，保留没有公告的月份；股票聚类只作为另一依赖结构敏感性检查，不等于双向聚类。多次探索未校正。',
    '上调与下调可能出现在不同市场时期、行业和不同经营状况的公司；各组自身有收益不能直接证明两组有差异。缺少充分同月配对或置信区间跨零时，不以组均值宣称因果或可交易收益。',
    '即使个股公告信号成立，也需要进一步计算行业权重覆盖与当月聚合信号，再进入ETF含费用回测；本轮不跳过这些步骤。缺少账户和可执行规则，不编造夏普、回撤或换手率。当前策略与每日看板保持原样。']
    lines+=['','## 公告前与公告后的区别','','| 低广度修订 | 事件 | 公告前20日相对300 | 公告后20日相对300 |','|---|---:|---:|---:|']
    for state in ['up','down']:
        g=events[events.low&events.state.eq(state)]
        lines.append(f'| {state} | {len(g)} | {g.pre20.mean():.2%} | {g.post20.mean():.2%} |')
    lines+=['','上调组在公告前已有较强相对涨幅，下调组在公告前已明显落后。这是价格先行或信息重叠的线索，不能据此证明信息泄漏，也不能确定谁导致谁。公告前后两个窗口入场边界不同，期间有公告日至次日收盘的空档，不能把这张表当作一条连续可交易收益曲线。',
        '低广度上调组只有6次，下一20日均值+3.68个百分点的月分块95%区间跨零；下调组8次，−5.84个百分点的月分块区间也跨零。股票聚类下部分下调结果更明确，但不能只选更显著的误差结构作结论。低广度同月上调与下调只有1个配对月份，无法确认两类事件的差异。']
    matched=events[events.low&events.post20.notna()&events.sector20.notna()]
    lines+=['','## 同一样本的行业对照','','| 修订 | 同时具有行业ETF与300收益的事件 | 相对300 | 相对行业ETF |','|---|---:|---:|---:|']
    for state in ['up','down']:
        g=matched[matched.state.eq(state)]
        lines.append(f'| {state} | {len(g)} | {g.post20.mean():.2%} | {g.sector20.mean():.2%} |')
    matched.to_parquet(OUT/'matched_sector_events.parquet',index=False)
    lines+=['','早期ETF没有完整价格，行业对照样本会缩小。不得把6次上调的相对300结果与4次上调的相对行业结果直接相减，宣称某部分收益被行业解释。',
        '当前可保留的研究假设：原A可能与公告前已经发生的预期定价重叠；本轮没有对A做直接增量归因，尚不能说A的收益机制已经被解释。需要在同月同池控制先前价格、行业和风险暴露后验证，不能直接把上调预告加进实盘规则。']
    (OUT/'公司预告修订与低广度.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
