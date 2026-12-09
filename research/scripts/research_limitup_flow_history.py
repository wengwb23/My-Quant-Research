"""Streaming matched-stock study: pre-limit order-flow proxies versus price effects."""
from pathlib import Path
import sys,json,argparse,hashlib
from collections import deque
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from research_limitup_flow import classify,a_share,canonical_lhb
STORE=ROOT/'data/limitup_flow'
OUT=ROOT/'research/results/research_limitup_flow_history_results'

def nearest(controls,values,scale,columns,tree):
    k=min(6,len(controls));dist,indices=tree.query(values/scale.to_numpy(),k=k)
    dist=np.atleast_1d(dist);indices=np.atleast_1d(indices)
    if k>5 and np.isclose(dist[4],dist[5],rtol=1e-12,atol=1e-12):
        exact=np.square((controls[columns].to_numpy()-values)/scale.to_numpy()).sum(axis=1)
        order=np.argsort(exact,kind='stable')[:5];return controls.index[order].tolist(),float(exact[order].mean())
    return controls.index[indices[:5]].tolist(),float(np.square(dist[:5]).mean())

def prior_features(history):
    if len(history)<20:return pd.DataFrame()
    full=pd.concat(list(history));group=full.groupby(level=0)
    result=pd.DataFrame(index=group.size().index)
    result['return20']=np.expm1(group.log_return.sum(min_count=20))
    result['vol20']=group.daily_return.std().where(group.daily_return.count().ge(15))
    result['turn20']=group.turnover_rate.mean().where(group.turnover_rate.count().ge(15))
    result['log_turn20']=np.log(result.turn20.where(result.turn20.gt(0)))
    result['log_cap']=np.log(history[-1].circ_mv.where(history[-1].circ_mv.gt(0)))
    short=pd.concat(list(history)[-5:]).groupby(level=0)
    for col in ['large_ratio','active_ratio']:
        result['pre5_'+col]=short[col].mean().where(short[col].count().ge(4))
    return result.replace([np.inf,-np.inf],np.nan)

def update_pending(pending,returns):
    """Append future diagnostics; missing quotes propagate, no future control replacement."""
    keep=[]
    for item in pending:
        item['age']+=1;item['growth']*=1+returns.reindex(item['codes']).to_numpy(dtype=float)
        age=item['age'];record=item['record']
        if age in [1,5]:
            record[f'next{age}']=item['growth'][0]-1
            control=item['growth'][1:]
            record[f'control_next{age}']=float(control.mean()-1) if np.isfinite(control).all() else np.nan
            record[f'excess_next{age}']=record[f'next{age}']-record[f'control_next{age}']
        if age<5:keep.append(item)
    return keep

def read_members():
    f=pd.read_parquet(ROOT/'data/industry/membership_history.parquet').copy()
    f['start']=pd.to_datetime(f.in_date,errors='coerce');f['end']=pd.to_datetime(f.out_date,errors='coerce')
    return f

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.smoke:OUT=OUT/'smoke'
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))
    if args.smoke:
        manifest=json.loads((STORE/'manifest.json').read_text(encoding='utf-8'))
        assert all((STORE/api/f'{day}.parquet').exists() for day in manifest['dates'] for api in ['daily','stk_limit','daily_basic','moneyflow','top_list','top_inst'])
    elif not manifest['finished'] or manifest['complete']!=manifest['requested']:raise ValueError('Historical database not complete')
    dates=pd.DatetimeIndex(pd.to_datetime(manifest['dates']));history=deque(maxlen=20);pending=[];events=[];market=[];sectors=[];members=read_members()
    protected={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['src/etf_daily_review.py','src/etf_review_dashboard.py','etf_strategy_weights.py','etf_frozen_tracking.py','data/limitup_flow/manifest.json']}
    protocol=dict(created=datetime.now().astimezone().isoformat(),sample=f'{dates[0].date()} to{dates[-1].date()}',primary='First observed closing-at-limit after previous MARKET-session quote not at limit; actual10/20pct bands. Same-day same-band five nearest non-limit controls matched on strictly prior20 return,volatility,mean turnover and prior-session circulation cap (log). All pool IQR standardization; no matching on flow itself.',
      sensitivity='Same-day same-band same-industry matching only from2022; industry interval feed is archival proxy, not immutable PIT vintage. Unknown or overlapping industry labels excluded from sector-specific matching.',
      flow='large_ratio=(buy_lg+buy_elg-sell_lg-sell_elg)/(daily_amount/10); moneyflow amounts10000CNY and daily_amount1000CNY. active_ratio=vendor net_mf_amount/same denominator. Different algorithms, neither identifies investor nor total market net cash flow.',
      timing='Pre5 strictly preceding5 MARKET sessions,>=4 valid. Current day0 and subsequent1/5 days descriptive. History20 price return requires20 valid quotes; missing prices/flow not filled. No future quote selects candidate or control; reuse controls allowed.',
      outcomes='Next1/5 daily statutory percentage chains, compared to original5 controls, all controls must have complete horizon. Diagnostics not executable returns, no brokerage fees/Alpha claims. LHB matching only known-after-close disclosure, no same-close trade assumption.',
      inference='5000 circular6calendar-month bootstrap, event-weighted mean via monthly sums/counts, years reported; observational residual confounding, multiple exploration unadjusted. Expanded history is not new OOS.',
      no_changes='Daily ETF strategy/dashboard untouched; old45-session report remains separate.')
    path=OUT/'protocol.json'
    if not path.exists():path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    fcols=['return20','vol20','log_turn20','log_cap']
    for t,day in enumerate(dates):
        key=day.strftime('%Y%m%d')
        def read(api):return pd.read_parquet(STORE/api/f'{key}.parquet')
        d=read('daily');d=d[a_share(d.ts_code)]
        g=d.merge(read('stk_limit'),on=['trade_date','ts_code'],how='left',validate='one_to_one')
        g=g.merge(read('daily_basic')[['ts_code','trade_date','turnover_rate','circ_mv']],on=['trade_date','ts_code'],how='left',validate='one_to_one')
        flow=read('moneyflow');g=g.merge(flow[['ts_code','trade_date','buy_lg_amount','buy_elg_amount','sell_lg_amount','sell_elg_amount','net_mf_amount']],on=['trade_date','ts_code'],how='left',validate='one_to_one')
        g=classify(g).set_index('ts_code');amount=g.amount.where(g.amount.gt(0))/10
        g['large_ratio']=(g.buy_lg_amount+g.buy_elg_amount-g.sell_lg_amount-g.sell_elg_amount)/amount
        g['active_ratio']=g.net_mf_amount/amount
        g['daily_return']=g.close/g.pre_close-1;g['log_return']=np.log1p(g.daily_return.where(g.daily_return.gt(-1)))
        pending=update_pending(pending,g.daily_return)
        m=members[members.start.lt(day)&(members.end.isna()|members.end.gt(day))].copy()
        ambiguous=m.groupby('ts_code').l1_code.nunique();bad=ambiguous[ambiguous.gt(1)].index
        m=m[~m.ts_code.isin(bad)].sort_values('start').drop_duplicates('ts_code',keep='last').set_index('ts_code')
        g['sector']=g.index.map(m.l1_code).fillna('UNKNOWN');g['sector_name']=g.index.map(m.l1_name).fillna('未分类')
        lhb=canonical_lhb(read('top_list'),read('top_inst')).set_index('ts_code')
        g['lhb_net']=g.index.map(lhb.net_amount);g['inst_top5_difference']=g.index.map(lhb.inst_top5_difference)
        market.append(dict(date=day,quoted=len(g),eligible=int(g.limit_eligible.sum()),close_up=int(g.close_up.sum()),touch_unclosed=int(g.touch_unclosed.sum()),flow_covered=int(g.large_ratio.notna().sum()),sector_known=int(g.sector.ne('UNKNOWN').sum())))
        for (sector,name),s in g.groupby(['sector','sector_name']):
            covered=s[s.active_ratio.notna()];den=(covered.amount/10).sum()
            b10=s[s.limit_eligible&s.limit_band.eq('10%')];b20=s[s.limit_eligible&s.limit_band.eq('20%')]
            sectors.append(dict(date=day,sector=sector,name=name,stocks=len(s),close_up=int(s.close_up.sum()),touch_unclosed=int(s.touch_unclosed.sum()),amount=s.amount.sum(),active_order_proxy=covered.net_mf_amount.sum()/den if den else np.nan,flow_covered=len(covered),eligible10=len(b10),up10=int(b10.close_up.sum()),eligible20=len(b20),up20=int(b20.close_up.sum())))
        feature=prior_features(history)
        if len(feature):
            g=g.join(feature)
            previous=history[-1]
            old_up=pd.Series(g.index,index=g.index).map(previous.close_up).eq(True)
            first=g.close_up&g.index.isin(previous.index)&~old_up
            for band,s in g[g.limit_eligible&g.limit_band.isin(['10%','20%'])].groupby('limit_band'):
                pool=s[~s.close_up].dropna(subset=fcols).sort_index()
                if len(pool)<5:continue
                scale=(pool[fcols].quantile(.75)-pool[fcols].quantile(.25)).replace(0,1)
                matchers={'market':(pool,cKDTree(pool[fcols].to_numpy()/scale.to_numpy()))}
                for code,row in s.loc[first.reindex(s.index)].dropna(subset=fcols).iterrows():
                    for mode in ['market','industry']:
                        controls=pool;cachekey='market'
                        if mode=='industry':
                            if day.year<2022 or row.sector=='UNKNOWN':continue
                            controls=pool[pool.sector.eq(row.sector)]
                            cachekey='industry:'+row.sector
                        if len(controls)<5:continue
                        if cachekey not in matchers:matchers[cachekey]=(controls,cKDTree(controls[fcols].to_numpy()/scale.to_numpy()))
                        controls,tree=matchers[cachekey]
                        chosen,distance=nearest(controls,row[fcols].to_numpy(dtype=float),scale,fcols,tree)
                        record=dict(date=day,code=code,band=band,mode=mode,sector=row.sector,sector_name=row.sector_name,controls=','.join(chosen),distance=distance,prior_return20=float(row.return20),lhb_net=row.lhb_net,inst_top5_difference=row.inst_top5_difference)
                        for col in fcols:record['balance_'+col]=row[col]-controls.loc[chosen,col].mean()
                        for col in ['large_ratio','active_ratio']:
                            record['pre5_'+col]=row['pre5_'+col]
                            record['day0_'+col]=row[col]
                            record['pre5_delta_'+col]=row['pre5_'+col]-controls.loc[chosen,'pre5_'+col].mean(skipna=False)
                            record['day0_delta_'+col]=row[col]-controls.loc[chosen,col].mean(skipna=False)
                        for horizon in [1,5]:
                            for prefix in ['', 'control_', 'excess_']:record[f'{prefix}next{horizon}']=np.nan
                        events.append(record);pending.append(dict(record=record,codes=[code]+chosen,growth=np.ones(6),age=0))
        history.append(g[['daily_return','log_return','turnover_rate','circ_mv','large_ratio','active_ratio','close_up']].copy())
        if t%100==0:print('SCAN',t+1,len(dates),'matched_records',len(events),flush=True)
    e=pd.DataFrame(events);e.to_parquet(OUT/'matched_events.parquet',index=False)
    pd.DataFrame(market).to_parquet(OUT/'market_daily.parquet',index=False);pd.DataFrame(sectors).to_parquet(OUT/'industry_daily.parquet',index=False)
    summarize(e,dates)
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in protected.items())
    (OUT/'checks.json').write_text(json.dumps(dict(sessions=len(dates),matched_records=len(e),market_records=int(e['mode'].eq('market').sum()),unique_first_limit_events=int(e[['date','code']].drop_duplicates().shape[0]),all_controls_fixed_before_future=True,flow_is_proxy_not_identity=True,live_hashes_unchanged=True,pilot_manifest_unchanged=True,live_changed=False),indent=2),encoding='utf-8')

def summarize(e,dates):
    calendar=pd.period_range(dates[0],dates[-1],freq='M');n=len(calendar);rng=np.random.default_rng(2026111391)
    block=min(6,max(1,n//3))
    ix=((rng.integers(0,n,(5000,int(np.ceil(n/block))))[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
    e=e.copy();e['month']=e.date.dt.to_period('M');e['year']=e.date.dt.year
    outcomes=['pre5_delta_large_ratio','day0_delta_large_ratio','pre5_delta_active_ratio','day0_delta_active_ratio','excess_next1','excess_next5']
    def interval(g,col):
        if g.month.nunique()<2:return [np.nan,np.nan]
        a=g.groupby('month')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=a['count'].to_numpy()[ix].sum(1);boot=a['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
        return np.quantile(boot[den>0],[.025,.975])
    rows=[]
    for mode,s in e.groupby('mode'):
        for band,g in s.groupby('band'):
            for scope,z in [('all',g)]+[(str(year),v) for year,v in g.groupby('year')]:
                for col in outcomes:
                    valid=z.dropna(subset=[col]);lo,hi=interval(valid,col)
                    rows.append(dict(mode=mode,band=band,scope=scope,outcome=col,candidates=len(z),valid=len(valid),missing=len(z)-len(valid),mean=valid[col].mean(),ci_low=lo,ci_high=hi))
    result=pd.DataFrame(rows);result.to_csv(OUT/'summary.csv',index=False)
    lines=['# 涨停前资金结构是否已变化：扩大历史后的匹配检验','','大小单与主动成交数据是算法分类，不是机构、游资或主力身份。不能直接推断吸筹、洗盘或出货。这里只检验涨停前后的可观测成交结构与同日可比股票是否不同。',f'样本区间{dates[0].date()}至{dates[-1].date()}。每个涨停事件按当天实际限价识别；只比较10%和20%限幅，前一市场交易日有报价且未涨停，避免将观察窗开始和停牌后首次报价强行叫首板。',
        '匹配以同日同限幅的非收盘涨停股票为对照，按严格过去20日收益、波动、换手及上一日流通市值选5个距离最近的股票，不使用资金流指标或未来收益选择对照。行业内匹配只从2022年起作为敏感性；行业存续日期来自可修订历史档案，并非不可修改的时点数据库。',
        '大/特大单成交差代理=(大单买+特大单买−大单卖−特大单卖)/成交额；主动成交代理=供应商net_mf_amount/成交额。先统一万元与千元的单位。两者算法不同，不能混为同一种净流入。前5日值不含涨停当日，至少4个有效历史观察；缺失不填零。',
        '后1/5日为官方昨收口径价格变化连乘，相对原5个对照；任何一个对照缺少后续报价则对照组合结果缺失，不替换成事后有行情的股票。非可成交组合，涨停可能买不到，也没有扣费用，不报告伪造夏普/Alpha/回撤。',
        '## 全区间结果','','下表资金结构为相对匹配对照的比例差，乘100为百分点；未来价格也是百分点。5000次6个月分块区间保留月份内相关性，不能完全修复匹配误差、行业冲击或历史多重探索。','','| 匹配 | 限幅 | 指标 | 有效事件 | 均值 | 95%区间 |','|---|---|---|---:|---:|---|']
    for r in result[result.scope.eq('all')].itertuples():lines.append(f'| {r.mode} | {r.band} | {r.outcome} | {r.valid} | {r.mean*100:+.3f}个百分点 | [{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}] |')
    lines+=['','逐年明细、缺失数量见summary.csv；控制名单与匹配距离完整保留在matched_events.parquet。对照允许被多个事件重复使用，事件数不等于独立样本数。',
        '解释次序：先看前5日差异，再看涨停当天差异。如果主要差异出现在当天，不能将当天的放量与主动买入解释为早已布局的证据。即使前5日有差异，也只是条件关联，需要进一步验证是否能在事件发生前识别未来热点。',
        '涨停事件是已发生后才定义，不能用事件研究的条件均值直接宣称能够提前选中涨停。龙虎榜多为盘后披露，只作为当天参与者结构的部分观察，不用于同日收盘成交。当前ETF策略与看板不变。']
    (OUT/'涨停前后资金结构_扩大历史匹配检验.md').write_text('\n'.join(lines),encoding='utf-8')
    print(result[result.scope.eq('all')].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
