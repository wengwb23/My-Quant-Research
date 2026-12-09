"""Limit-up attention, disclosed seats and continuation. No intent or strategy claims."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
OUT=ROOT/'research/results/research_limitup_flow_results'
STORE=ROOT/'data/limitup_flow'

def a_share(codes):
    return codes.str.match(r'^(?:00|30)\d{4}\.SZ$|^6\d{5}\.SH$|^\d{6}\.BJ$')

def classify(frame):
    z=frame.copy()
    def cents(s):return (pd.to_numeric(s,errors='coerce')*100).round()
    up=cents(z.up_limit);down=cents(z.down_limit)
    valid=up.gt(0)&down.gt(0)&up.gt(down)&z.pre_close.gt(0)
    z['limit_eligible']=valid
    z['close_up']=valid&cents(z.close).eq(up)
    z['touch_unclosed']=valid&cents(z.high).eq(up)&cents(z.close).lt(up)
    z['close_down']=valid&cents(z.close).eq(down)
    ratios=z.up_limit/z.pre_close-1
    bands=np.array([.05,.1,.2,.3]);distance=np.abs(ratios.to_numpy()[:,None]-bands)
    nearest=np.nan_to_num(distance,nan=np.inf).argmin(axis=1)
    tolerance=.005/z.pre_close+.0001
    z['limit_band']=np.where(valid&(distance[np.arange(len(z)),nearest]<=tolerance),np.array(['5%','10%','20%','30%'])[nearest],'other_or_unknown')
    return z

def canonical_lhb(lists,seats):
    # Multi-session lists and convertible-bond data are not same-day equity flow.
    z=lists[a_share(lists.ts_code)&~lists.reason.fillna('').str.contains('连续|交易日内|区间|累计|退市整理期')].copy()
    z=z[z.reason.fillna('').str.contains('日')]
    reason=z.reason.fillna('')
    z['priority']=np.select([reason.str.contains('涨幅偏离|涨幅达到'),reason.str.contains('换手'),reason.str.contains('振幅'),reason.str.contains('跌幅')],[0,1,2,3],default=4)
    z=z.sort_values(['trade_date','ts_code','priority','reason']).drop_duplicates(['trade_date','ts_code'])
    if z.empty:return z
    chosen=seats.merge(z[['trade_date','ts_code','reason']],on=['trade_date','ts_code','reason'],validate='many_to_one')
    chosen['side']=pd.to_numeric(chosen.side,errors='coerce')
    inst=chosen.exalter.fillna('').str.contains('机构专用')
    chosen['inst_buy_top5']=np.where(inst&chosen.side.eq(0),pd.to_numeric(chosen.buy,errors='coerce'),0.)
    chosen['inst_sell_top5']=np.where(inst&chosen.side.eq(1),pd.to_numeric(chosen.sell,errors='coerce'),0.)
    sums=chosen.groupby(['trade_date','ts_code'])[['inst_buy_top5','inst_sell_top5']].sum()
    z=z.merge(sums,on=['trade_date','ts_code'],how='left',validate='one_to_one')
    z['inst_top5_difference']=z.inst_buy_top5-z.inst_sell_top5
    return z

def bh(p):
    values=np.asarray(p,dtype=float);n=len(values)
    if not n:return values
    order=np.argsort(values);q=np.minimum.accumulate((values[order]*n/np.arange(1,n+1))[::-1])[::-1]
    result=np.empty(n);result[order]=np.minimum(q,1);return result

def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((STORE/'manifest.json').read_text(encoding='utf-8'))
    if manifest['complete']!=manifest['requests']:raise ValueError('Download incomplete: do not analyze partial days')
    dates=pd.DatetimeIndex(pd.to_datetime(manifest['dates']));end=dates[-1]
    protocol=dict(created=datetime.now().astimezone().isoformat(),sample=f'{dates[0].date()} to{end.date()},{len(dates)}-session pilot, no universal or unseen OOS claim',
        classifications='Actual exchange limit prices matched to raw daily quotes in cents; no fixed10% assumption. High equals limit/close below ->daily touch-unclosed, not intraday open-count. Consecutive MARKET-session closing-at-limit lower bound inside sample, missing quote resets.',
        baseline='A share code filter; valid limit prices only for limit-event denominator; industry=stock_basic current snapshot, descriptive approximation not historical point-in-time classification. Listed/delisted/paused metadata retained.',
        lhb='Single-day only, exclude multi-day/interval/bond; choose one reason per stock/day by up-deviation, turnover, amplitude, decline, other; no summing reasons. Buy-top5 and sell-top5 separately, institution marker not investor identity.',
        attention='Industry count density normalized by active eligible stocks.10% band industry hypergeometric upper tail conditional on daily market limit count; daily BH. This random allocation reference is not a causal or tradability test; industry correlation violates independent-trial interpretation.',
        volume='Amount in daily1000CNY, multiply1000 for comparison with disclosed Yuan. Abnormal turnover=current/past20 MARKET-session mean,15 valid past observations required. No future fill.',
        targets='Next-session daily percentage and next5 percentage chain; gap/open vs adjusted pre_close, intraday close/open. Diagnostic price changes, no executable entry, no fees, dividends/ex-rights broker convention not portfolio total return. Missing future quotes retained and labelled missing.',
        limitations='No seal time/queue/open-count/theme/cancellation data from restricted endpoints. LHB is selection-biased top5 disclosure and may update after close, not full market net capital flow. No claims of intent, manipulation, accumulation or distribution. Live ETF strategy unchanged.')
    p=OUT/'protocol.json'
    if not p.exists():p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    def read(api):return pd.concat([pd.read_parquet(STORE/api/f'{day}.parquet') for day in manifest['dates']],ignore_index=True)
    daily=read('daily');limits=read('stk_limit');basic=read('daily_basic');lists=read('top_list');seats=read('top_inst')
    meta=pd.read_parquet(STORE/'stock_metadata.parquet').set_index('ts_code')
    daily=daily[a_share(daily.ts_code)].copy()
    z=daily.merge(limits,on=['trade_date','ts_code'],how='left',validate='one_to_one')
    z=z.merge(basic[['trade_date','ts_code','turnover_rate','circ_mv']],on=['trade_date','ts_code'],how='left',validate='one_to_one')
    z['date']=pd.to_datetime(z.trade_date);z['industry']=z.ts_code.map(meta.industry).fillna('未分类');z['name']=z.ts_code.map(meta.name).fillna(z.ts_code)
    z=classify(z);z=z.sort_values(['ts_code','date'])
    rank_within_band=z.groupby(['date','limit_band']).pct_chg.rank(pct=True,method='average')
    z['big_move_nonlimit']=z.limit_eligible&~z.close_up&z.pct_chg.gt(0)&rank_within_band.ge(.95)&z.limit_band.ne('other_or_unknown')
    def matrix(col):return z.pivot(index='date',columns='ts_code',values=col).reindex(dates)
    ups=matrix('close_up').eq(True);observed=matrix('close').notna()
    streak=np.zeros(ups.shape,dtype=int)
    for t in range(len(dates)):streak[t]=np.where(ups.iloc[t],(streak[t-1]+1 if t else 1),0)
    streak=pd.DataFrame(streak,index=dates,columns=ups.columns)
    first=ups&~ups.shift(1,fill_value=False)&observed.shift(1,fill_value=False)
    turn=matrix('turnover_rate');turnratio=turn/turn.shift(1).rolling(20,min_periods=15).mean()
    returns=matrix('close')/matrix('pre_close')-1
    next1=returns.shift(-1);next5=(1+returns.shift(-1))
    for lag in range(2,6):next5=next5*(1+returns.shift(-lag))
    next5-=1
    gap=(matrix('open')/matrix('pre_close')-1).shift(-1);intraday=(matrix('close')/matrix('open')-1).shift(-1)
    signals={'closing_streak':streak,'first_closing_up':first,'abnormal_turnover20':turnratio,'next1':next1,'next5':next5,'next_gap':gap,'next_intraday':intraday}
    for col,frame in signals.items():
        series=frame.stack(future_stack=True).rename(col);series.index.names=['date','ts_code']
        z=z.merge(series.reset_index(),on=['date','ts_code'],how='left',validate='one_to_one')
    lhb=canonical_lhb(lists,seats)
    lhb.to_parquet(OUT/'canonical_lhb.parquet',index=False)
    disclose=['trade_date','ts_code','net_amount','l_buy','l_sell','reason','inst_buy_top5','inst_sell_top5','inst_top5_difference']
    z=z.merge(lhb[disclose].rename(columns={'reason':'lhb_reason'}),on=['trade_date','ts_code'],how='left',validate='one_to_one')
    z['lhb_available']=z.lhb_reason.notna();z['lhb_net_to_daily_amount']=z.net_amount/(z.amount*1000)
    z['amount_yuan']=z.amount*1000
    z.to_parquet(OUT/'stock_panel.parquet',index=False)
    # Denominators include non-limit stocks, and conditions are not based on future availability.
    market=z.groupby('date').agg(quoted=('ts_code','size'),eligible=('limit_eligible','sum'),close_up=('close_up','sum'),touch_unclosed=('touch_unclosed','sum'),close_down=('close_down','sum'),amount_yuan=('amount_yuan','sum'))
    sector=z.groupby(['date','industry']).agg(stocks=('ts_code','size'),eligible=('limit_eligible','sum'),close_up=('close_up','sum'),touch_unclosed=('touch_unclosed','sum'),big_move_nonlimit=('big_move_nonlimit','sum'),amount_yuan=('amount_yuan','sum'),peer_up_fraction=('pct_chg',lambda s:float(s.gt(0).mean()))).reset_index()
    sector['up_density']=sector.close_up/sector.eligible.replace(0,np.nan)
    sector['amount_share']=sector.amount_yuan/sector.date.map(market.amount_yuan)
    sector=sector.sort_values(['industry','date']);sector['amount_share_prior20']=sector.groupby('industry').amount_share.transform(lambda s:s.shift(1).rolling(20,min_periods=15).mean())
    sector['amount_share_change']=sector.amount_share-sector.amount_share_prior20
    band=z[z.limit_eligible&z.limit_band.eq('10%')]
    band_market=band.groupby('date').agg(N=('ts_code','size'),K=('close_up','sum'))
    tests=[]
    for (day,industry),g in band.groupby(['date','industry']):
        N=int(band_market.at[day,'N']);K=int(band_market.at[day,'K']);n=len(g);k=int(g.close_up.sum())
        tests.append(dict(date=day,industry=industry,band10_stocks=n,band10_up=k,expected_up=n*K/N if N else np.nan,p_random=float(hypergeom.sf(k-1,N,K,n))))
    test=pd.DataFrame(tests);test['q_daily']=test.groupby('date').p_random.transform(bh)
    sector=sector.merge(test,on=['date','industry'],how='left',validate='one_to_one')
    sector.to_parquet(OUT/'industry_panel.parquet',index=False);market.to_csv(OUT/'market_daily.csv')
    concentrations=[]
    up_events=z[z.close_up]
    universe=z.groupby('industry').ts_code.nunique()
    for industry,g in up_events.groupby('industry'):
        counts=g.groupby('ts_code').size().sort_values(ascending=False);shares=counts/counts.sum()
        concentrations.append(dict(industry=industry,limit_events=len(g),unique_limit_stocks=len(counts),quoted_stock_union=int(universe[industry]),window_participation=len(counts)/universe[industry],top1_event_share=float(shares.iloc[0]),top3_event_share=float(shares.head(3).sum()),event_hhi=float(np.square(shares).sum())))
    pd.DataFrame(concentrations).sort_values('limit_events',ascending=False).to_csv(OUT/'industry_attention_concentration.csv',index=False)
    latest=z[z.date.eq(end)];rank=sector[sector.date.eq(end)].sort_values(['close_up','amount_share_change'],ascending=False)
    rank.to_csv(OUT/'latest_industries.csv',index=False)
    latest[latest.close_up|latest.touch_unclosed].sort_values(['close_up','closing_streak','amount_yuan'],ascending=False).to_csv(OUT/'latest_limit_events.csv',index=False)
    diagnostics=diagnose(z,dates)
    checks=dict(start=str(dates[0].date()),end=str(end.date()),sessions=len(dates),stock_days=len(z),latest_quotes=len(latest),latest_eligible=int(latest.limit_eligible.sum()),latest_close_up=int(latest.close_up.sum()),latest_touch_unclosed=int(latest.touch_unclosed.sum()),latest_big_move_nonlimit=int(latest.big_move_nonlimit.sum()),latest_close_down=int(latest.close_down.sum()),latest_limitup_on_lhb=int((latest.close_up&latest.lhb_available).sum()),latest_bands=latest[latest.close_up].limit_band.value_counts().to_dict(),raw_lhb_rows=len(lists),canonical_stock_day_rows=len(lhb),metadata_is_current_snapshot=True,live_changed=False)
    assert not z.duplicated(['date','ts_code']).any()
    assert not (z.close_up&z.touch_unclosed).any()
    finite=z[['next1','next_gap','next_intraday']].notna().all(axis=1)
    assert np.max(np.abs((1+z.loc[finite,'next_gap'])*(1+z.loc[finite,'next_intraday'])-1-z.loc[finite,'next1']))<1e-10
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    report(checks,latest,rank,diagnostics)
    plot_attention(market,sector,dates)
    print(json.dumps(checks,ensure_ascii=False,indent=2));print(rank[['industry','close_up','eligible','up_density','amount_share_change','band10_up','q_daily']].head(12).round(4).to_string(index=False))

def diagnose(z,dates):
    rows=[];rng=np.random.default_rng(2026111381);n=len(dates)
    ix=((rng.integers(0,n,(3000,int(np.ceil(n/5))))[:,:,None]+np.arange(5))%n).reshape(3000,-1)[:,:n]
    def ci(g,col):
        v=g.groupby('date')[col].agg(['sum','count']).reindex(dates,fill_value=0)
        den=v['count'].to_numpy()[ix].sum(1);boot=v['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
        return np.quantile(boot[den>0],[.025,.975]) if g.date.nunique()>1 else [np.nan,np.nan]
    for band in ['10%','20%','5%','30%']:
        s=z[z.limit_band.eq(band)]
        groups=[('close_up',s.close_up),('touch_unclosed',s.touch_unclosed),('big_move_nonlimit',s.big_move_nonlimit),('first_closing_up',s.close_up&s.first_closing_up),('repeat_closing_up',s.close_up&s.closing_streak.ge(2)),('lhb_positive',s.close_up&s.lhb_available&s.net_amount.gt(0)),('lhb_negative',s.close_up&s.lhb_available&s.net_amount.lt(0))]
        for label,flag in groups:
            candidates=s[flag]
            for col in ['next1','next5','next_gap','next_intraday']:
                g=candidates.dropna(subset=[col]);lo,hi=ci(g,col)
                rows.append(dict(limit_band=band,group=label,outcome=col,candidates=len(candidates),observed=len(g),missing=len(candidates)-len(g),days=g.date.nunique(),mean=g[col].mean(),ci_low=lo,ci_high=hi))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'price_response_diagnostics.csv',index=False);return summary

def report(checks,latest,rank,diagnostics):
    lines=['# 涨停股与交易注意力：第一轮研究','','这是一项独立的市场结构研究，原ETF策略与看板没有修改。目标是识别交易注意力在哪些方向聚集、如何扩散及随后是否持续；不把无法观察的资金真实目的当作事实。','',f'样本：{checks["start"]}至{checks["end"]}，{checks["sessions"]}个完整市场交易日。当前仅为数据管线与描述性初检，不足以覆盖不同年份的市场环境。',
    '## 能观察什么','',
    '1. 日线收盘价是否等于交易所当日涨停价；最高价是否触及涨停而收盘未停。按分比较原始价格，按实际涨停价区分5%、10%、20%、30%等限制。日线不能恢复封板时间、炸板次数或封单撤单。',
    '2. 行业涨停密度=收盘涨停家数/行业当日有有效限价且有行情的股票数。另在10%限幅样本中，以随机分配涨停名额作超几何参照，并按每日行业数作BH校正；它只衡量相对随机参照的聚集，不证明主力资金流入或预测能力。',
    '3. 行业成交额占全市场份额相对前20日均值的变化；换手率相对自身此前20个市场交易日均值。分母至少15个有效历史观察，缺失不填零。成交额是双边成交规模，不是净流入。',
    '4. 龙虎榜披露的买卖前五席位及机构专用席位。剔除多日榜单和可转债，同股同日按预先固定理由优先级只取一个统计口径。买方前五和卖方前五分别计入，不能把重叠席位、多个理由加总。匿名机构席位不是同一家机构的身份。',
    '## 最近一日','',f'有行情A股{checks["latest_quotes"]}只，其中有效限价样本{checks["latest_eligible"]}只；收盘涨停{checks["latest_close_up"]}只，日线触板但收盘未停{checks["latest_touch_unclosed"]}只，收盘跌停{checks["latest_close_down"]}只。收盘涨停中有单日龙虎榜口径的{checks["latest_limitup_on_lhb"]}只。',
    '涨停限幅分组：'+json.dumps(checks['latest_bands'],ensure_ascii=False),'',
    '| 行业 | 收盘涨停 | 有效样本 | 涨停密度 | 成交额份额较前20日变化 | 10%组涨停 | 随机参照日内BH值 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rank.head(12).itertuples():lines.append(f'| {r.industry} | {r.close_up} | {r.eligible} | {r.up_density:.2%} | {r.amount_share_change*100:+.2f}个百分点 | {r.band10_up:.0f} | {r.q_daily:.4f} |')
    lines+=['','行业分类来自本次stock_basic快照，不是历史时点行业档案；最近窗口只作近似描述，不宣称严格行业样本外预测。行业大小与交易制度不同，不能仅按涨停家数判断哪一行业更强。',
    '## 不能直接称作资金目的的四种可检验假设','',
    '- 板块性行情候选：同业涨停密度、成交份额及非涨停同业上涨比例一起增加，后续继续扩散。',
    '- 个股集中交易候选：少数股票连续收盘涨停，同业没有扩散，成交集中于少数标的。不能据此指认操纵或主力身份。',
    '- 轮动候选：原热点成交份额回落，新方向份额抬升，且新增方向并非仅一只股票。需检验先后关系，不将行业之间的净流量凭空配平。',
    '- 承接转弱候选：触板未收住比例增加、后续价格表现恶化。仅凭放量或开板不能断言出货。',
    '## 后续价格诊断','',
    'price_response_diagnostics.csv按限幅分别给出收盘涨停、触板未收住、观察窗内首次/连续收盘涨停，以及龙虎榜正负披露净额分组的次日、五日和次日跳空/日内变化。未有足够后续报价的信号保留并计入missing，不填零。涨跌幅由官方昨收口径计算，不能当作能买到涨停股的交易收益；涨停可能买不到，也没有扣交易费用。',
    '初步区间为3000次、5个交易日分块重采样，不代表真正新样本，多个分组未作统一显著性校正。龙虎榜多在盘后才发布；发布时点未核实前，不把该信息用于同日收盘交易。',
    '## 数据边界','',
    '完整涨停榜单、同花顺题材原因和开盘啦接口实际无权限，没有伪造封单、封板过程或题材数据。只用普通日线与涨跌停价重建基础样本。限制价格缺失或上市初期无通常限价的股票不纳入有效限价分母。另设大涨未收盘涨停对照：同日同限幅组涨幅排名前5%、涨幅为正且没有收盘涨停；95%只是固定选样口径，不是理论最佳阈值，也未以收益调优。它可包含触板未收住的股票，与该组不互斥。',
    '原始龙虎榜包含部分可转债、多日榜单和重复上榜理由，均不能当作同日A股新增资金相加。榜单净买额只是公开席位子集的买卖差，不是整个股票或行业的资金净流入。',
    '下一阶段应预先固定“行业聚集能否领先同业非涨停股或ETF上涨”的检验，补更长历史与不同制度阶段；避免事后挑涨停原因解释走势。当前不产出交易指令或资金身份结论。',
    '资料：[交易所限价数据接口](https://tushare.pro/document/2?doc_id=183)、[龙虎榜汇总](https://tushare.pro/document/2?doc_id=106)、[龙虎榜席位](https://tushare.pro/document/2?doc_id=107)。']
    lines+=['','![涨停注意力分布](limitup_attention.png)']
    lines+=['','## 反复连板还是多只股票扩散？','','industry_attention_concentration.csv分别给出窗口内涨停事件次数、发生过涨停的不同股票数、窗口报价股票并集、前1/3只股票占涨停事件的比例。它是事件集中度，不是持仓或资金金额集中度。行业图选择全观察期事件数前12行业，属于事后描述，不能拿这个名单回填预测。',
        '行业归类也不等于交易题材。跨行业的股票可能共享公告催化、题材或其他关联；目前没有可核对的题材时点档案，不据公司名字或涨停同步就认定炒作原因。']
    concentration=pd.read_csv(OUT/'industry_attention_concentration.csv')
    example=concentration[concentration.industry.eq('出版业')]
    if len(example):
        c=example.iloc[0];top3=int(round(c.top3_event_share*c.limit_events))
        lines+=['',f'本窗口出版业有{int(c.limit_events)}个收盘涨停事件，涉及{int(c.unique_limit_stocks)}只不同股票，行业有{int(c.quoted_stock_union)}只观察期报价股票；前三只贡献{top3}个事件。可将其列为聚集候选，但这不证明统一资金身份、真实目的、净流入或未来收益。事件次数不等于股票数，也不等于独立资金笔数。']
    (OUT/'涨停与资金偏好_研究框架及初检.md').write_text('\n'.join(lines),encoding='utf-8')

def plot_attention(market,sector,dates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    names=sector.groupby('industry').close_up.sum().nlargest(12).index
    heat=sector[sector.industry.isin(names)].pivot(index='industry',columns='date',values='up_density').reindex(index=names,columns=dates)*100
    fig,ax=plt.subplots(2,1,figsize=(13,9),height_ratios=[1,2],layout='constrained');x=np.arange(len(dates));ticks=np.unique(np.r_[np.arange(0,len(dates),5),len(dates)-1]).astype(int)
    ax[0].plot(x,market.reindex(dates).close_up,label='收盘涨停');ax[0].plot(x,market.reindex(dates).touch_unclosed,label='触板但收盘未停');ax[0].plot(x,market.reindex(dates).close_down,label='收盘跌停',alpha=.7)
    ax[0].legend(ncol=3);ax[0].set_ylabel('股票数');ax[0].set_title('市场涨停与日线触板情况（各类实际限幅合计）');ax[0].grid(alpha=.2)
    vmax=float(np.nanquantile(heat.to_numpy(),.95));im=ax[1].imshow(heat,aspect='auto',interpolation='nearest',cmap='YlOrRd',vmin=0,vmax=max(vmax,1))
    ax[1].set_yticks(np.arange(len(names)),names);ax[1].set_title('观察期涨停总数前12行业的密度；仅作事后描述')
    fig.colorbar(im,ax=ax[1],label='每百只有效样本中的收盘涨停数（颜色截断至95分位）',shrink=.8)
    for a in ax:a.set_xticks(ticks,[dates[t].strftime('%m-%d') for t in ticks],rotation=25)
    fig.suptitle(f'A股涨停注意力地图｜{dates[0]:%Y-%m-%d}至{dates[-1]:%Y-%m-%d}\n行业使用当前分类快照，不代表净资金流入或资金真实目的',fontsize=14)
    fig.savefig(OUT/'limitup_attention.png',dpi=140);plt.close(fig)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
