"""Short-history broad tail diagnostics; no actor inference or false large-sample precision."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_followup_results';DATA=ROOT/'data/etf_tail_minutes/sina_20261119'

def main():
    f=pd.read_parquet(OUT/'tail_features_and_outcomes.parquet');reps=pd.read_parquet(OUT/'historical_representatives.parquet');index=pd.read_csv(OUT/'index_daily_tail.csv',parse_dates=['date']);cal=pd.DatetimeIndex(index.date.sort_values());pos=pd.Series(np.arange(len(cal)),index=cal)
    # Require every day of the five-day label to have a validated complete source day.
    lookup=f.set_index(['code','date']).external_ok;ok5=np.ones(len(reps),dtype=bool)
    for h in range(1,6):
        mapdate=pd.Series(cal,index=cal).shift(-h);dates=reps.date.map(mapdate);check=lookup.reindex(pd.MultiIndex.from_arrays([reps.code,dates])).eq(True).to_numpy(dtype=bool);ok5&=check
    reps['all5_days_validated']=ok5
    valid1=reps.next_external_ok.eq(True)&np.isfinite(reps.forward_1);one=reps[valid1].copy();uniform=reps[ok5&np.isfinite(reps[['forward_1','forward_5']]).all(axis=1)].copy();uniform['excess_1']=uniform.forward_1-uniform.groupby('date').forward_1.transform('mean');uniform['excess_5']=uniform.forward_5-uniform.groupby('date').forward_5.transform('mean')
    factors=['share_abnormal','tail_amount_abnormal','rest_amount_abnormal','tail_return','pre_return'];targets=['forward_1','forward_5'];weekly=[]
    for date,g in uniform.groupby('date'):
        if len(g)<10:continue
        corr=g[factors+targets].rank().corr()
        for factor in factors:
            for target in targets:weekly.append(dict(date=date,factor=factor,target=target,n=len(g),IC=corr.loc[factor,target]))
    information=pd.DataFrame(weekly);information.to_csv(OUT/'daily_effect_information.csv',index=False);summ=[]
    for keys,g in information.groupby(['factor','target']):
        x=g.IC.dropna().to_numpy();leave=(x.sum()-x)/(len(x)-1) if len(x)>1 else x;summ.append(dict(factor=keys[0],target=keys[1],days=len(x),mean=float(np.mean(x)),median=float(np.median(x)),min_day=float(np.min(x)),max_day=float(np.max(x)),positive_days=int((x>0).sum()),leave_one_day_mean_min=float(np.min(leave)),leave_one_day_mean_max=float(np.max(leave))))
    summary=pd.DataFrame(summ);summary.to_csv(OUT/'effect_summary_short_history.csv',index=False)
    uniform['state']=np.char.add(np.where(uniform.share_abnormal.gt(0),'集中度增','集中度未增'),np.where(uniform.tail_return.gt(0),'_上涨','_未涨'));states=uniform.groupby(['date','state']).agg(n=('code','size'),return1=('forward_1','mean'),return5=('forward_5','mean'),excess1=('excess_1','mean'),excess5=('excess_5','mean')).reset_index();states.to_csv(OUT/'daily_states.csv',index=False);states.groupby('state').agg(days=('date','size'),observations=('n','sum'),return1=('return1','mean'),return5=('return5','mean'),excess1=('excess1','mean'),excess5=('excess5','mean')).to_csv(OUT/'state_summary.csv')
    pairs=[]
    for date,g in uniform.groupby('date'):
        up=g[g.tail_return.gt(0)];a=up[up.share_abnormal.gt(0)];b=up[up.share_abnormal.le(0)]
        if min(len(a),len(b))>=2:pairs.append(dict(date=date,n_high=len(a),n_other=len(b),return1_difference=a.forward_1.mean()-b.forward_1.mean(),return5_difference=a.forward_5.mean()-b.forward_5.mean()))
    pd.DataFrame(pairs).to_csv(OUT/'same_day_concentration_pairs.csv',index=False)
    raweligible=f[np.isfinite(f[['share_abnormal','tail_amount_abnormal','liquidity','tail_return']]).all(axis=1)&f.prior20_external_ok].copy();descriptive=raweligible.sort_values(['date','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['date','key']);descriptive['up']=descriptive.tail_return>0;descriptive['concentrated']=descriptive.share_abnormal>0;descriptive['more_absolute_tail']=descriptive.tail_amount_abnormal>0
    market=descriptive.groupby('date').agg(groups=('key','nunique'),up_fraction=('up','mean'),concentrated_fraction=('concentrated','mean'),median_share=('tail_share','median'),median_share_abnormal=('share_abnormal','median'),median_tail_amount_abnormal=('tail_amount_abnormal','median'),median_tail_return=('tail_return','median'));market=market.merge(index[['date','tail_return','pre_return']],on='date',how='left').rename(columns={'tail_return':'index_tail_return','pre_return':'index_pre_return'});market.to_csv(OUT/'market_tail_by_day.csv',index=False)
    boundary=descriptive[descriptive.share_abnormal.gt(0)];notmore=boundary.tail_amount_abnormal.le(0);binfo=dict(concentrated_group_days=len(boundary),concentrated_without_absolute_amount_increase=int(notmore.sum()),fraction=float(notmore.mean()))
    (OUT/'share_vs_absolute_amount.json').write_text(json.dumps(binfo,indent=2))
    latestdate=descriptive.date.max();latest=descriptive[descriptive.date.eq(latestdate)].copy();latest.to_csv(OUT/'latest_group_representatives.csv',index=False);all_latest=raweligible[raweligible.date.eq(latestdate)].copy();all_latest['type']=np.where(all_latest.key.eq('沪深300指数'),'CSI300_tracking','other_domestic_equity')
    money=all_latest.groupby('type').agg(ETF=('code','size'),day_amount=('day_amount','sum'),tail_amount=('tail_amount','sum'));money['tail_amount_fraction_of_day']=money.tail_amount/money.day_amount;money['share_of_observed_tail_money']=money.tail_amount/money.tail_amount.sum();money.to_csv(OUT/'latest_turnover_composition.csv')
    # CSI300 comparison is against its actual index, not a generic market-neutral claim.
    tracking=all_latest[all_latest.key.eq('沪深300指数')][['code','name','tail_share','tail_return','index_tail_return','tail_vs_300','tail_amount_abnormal','share_abnormal']].copy();tracking['ETF_tail_simple']=np.expm1(tracking.tail_return);tracking['index_tail_simple']=np.expm1(tracking.index_tail_return);tracking['tracking_change_bp']=tracking.tail_vs_300*10000;tracking.to_csv(OUT/'latest_CSI300_tracking_comparison.csv',index=False)
    # Exact last-three-minute price observations only where actual1minute bars were obtained.
    three=[]
    for code in ['000300.SH','510300.SH','159919.SZ']:
        path=DATA/f'{code}_1min.parquet'
        if not path.exists():continue
        d=pd.read_parquet(path);d['date']=d.trade_time.dt.normalize();d['clock']=d.trade_time.dt.strftime('%H:%M')
        for date,g in d.groupby('date'):
            z=g.set_index('clock').close
            if not all(t in z and z[t]>0 for t in ['14:30','14:57','15:00']):continue
            three.append(dict(code=code,date=date,continuous_logreturn=np.log(z['14:57']/z['14:30']),last3_logreturn=np.log(z['15:00']/z['14:57']),tail_logreturn=np.log(z['15:00']/z['14:30'])))
    three=pd.DataFrame(three);assert np.allclose(three.tail_logreturn,three.continuous_logreturn+three.last3_logreturn);three.to_csv(OUT/'exact_last3_observations.csv',index=False)
    cov=json.loads((OUT/'coverage.json').read_text());cov.update(effect_1day_ETF=one.code.nunique(),effect_1day_groups=one.key.nunique(),effect_1day_dates=one.date.nunique(),uniform_effect_ETF=uniform.code.nunique(),uniform_effect_groups=uniform.key.nunique(),uniform_effect_dates=uniform.date.nunique(),uniform_effect_first=str(uniform.date.min().date()),uniform_effect_last=str(uniform.date.max().date()),latest_descriptive_groups=len(latest),latest_descriptive_date=str(latestdate.date()))
    (OUT/'coverage.json').write_text(json.dumps(cov,indent=2));uniform.groupby('date').agg(ETF=('code','nunique'),groups=('key','nunique')).to_csv(OUT/'effect_coverage_by_day.csv')
    quality=pd.read_parquet(OUT/'daily_quality.parquet');quality.groupby('date').agg(ETF=('code','nunique'),complete=('source_complete','sum'),known_external=('external_available','sum'),passed_external=('external_ok','sum')).to_csv(OUT/'daily_quality_coverage.csv')
    audit=quality.groupby(['source_complete','historical_listing_ok','external_available','external_ok']).size().rename('ETF_days').reset_index();audit.to_csv(OUT/'quality_exclusion_breakdown.csv',index=False)
    # Independent actual-index identity check; latest day remains explicitly provisional.
    daily300=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');daily300['date']=pd.to_datetime(daily300.trade_date);icheck=index.merge(daily300[['date','open','close']],on='date',suffixes=('_minute','_daily'),validate='one_to_one');assert (icheck.open_minute-icheck.open_daily).abs().le(.002).all() and (icheck.close_minute-icheck.close_daily).abs().le(.002).all();icheck.to_csv(OUT/'index_identity_check.csv',index=False)
    cov['independent_index_daily_matches']=len(icheck);cov['cached_catalog_rows']=len(pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet'));cov['incomplete_ETF_days']=int((~quality.source_complete).sum());cov['complete_but_daily_mismatch_ETF_days']=int((quality.source_complete&quality.external_available&~quality.external_ok).sum());(OUT/'coverage.json').write_text(json.dumps(cov,indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(12,8.6),layout='constrained')
    axs[0,0].plot(market.date,market.up_fraction*100,label='代表ETF尾盘上涨比例');axs[0,0].plot(market.date,market.concentrated_fraction*100,label='代表ETF尾盘成交占比高于历史比例');axs[0,0].legend(fontsize=8);axs[0,0].set_ylabel('%');axs[0,0].set_title('成熟历史样本：市场尾盘状态',fontsize=11);axs[0,0].tick_params(axis='x',rotation=25)
    for code in ['000300.SH','510300.SH','159919.SZ']:
        d=pd.read_parquet(DATA/f'{code}_5min.parquet');d=d[d.trade_time.dt.normalize().eq(latestdate)];prices=d.set_index(d.trade_time.dt.strftime('%H:%M')).close;base=prices['14:30'];g=d[d.trade_time.dt.strftime('%H:%M').ge('14:00')];axs[0,1].plot(g.trade_time,(g.close/base-1)*100,label=code)
    import matplotlib.dates as mdates
    axs[0,1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'));axs[0,1].legend(fontsize=8);axs[0,1].set_ylabel('相对14:30价格（%）');axs[0,1].set_title(f'{latestdate:%m-%d} 指数与同类ETF，非资金身份',fontsize=11)
    for target,color in [('forward_1','#357ea0'),('forward_5','#c08050')]:
        vals=summary[summary.target.eq(target)].set_index('factor').reindex(['share_abnormal','tail_amount_abnormal','tail_return']);offset=-.12 if target=='forward_1' else .12;axs[1,0].scatter(np.arange(3)+offset,vals['mean'],label=target,color=color)
    axs[1,0].axhline(0,c='gray',lw=1);axs[1,0].set_xticks(range(3),['占比异常','尾盘成交额异常','尾盘涨跌']);axs[1,0].set_title('后续收益排名相关：仅短历史描述',fontsize=11);axs[1,0].legend(fontsize=8)
    bars=money.tail_amount/1e8;axs[1,1].bar(range(len(bars)),bars,color=['#357ea0','#98a8a0']);axs[1,1].set_xticks(range(len(bars)),['沪深300跟踪产品' if x=='CSI300_tracking' else '其他境内股票ETF' for x in bars.index]);axs[1,1].set_ylabel('尾盘成交额（亿元，撮合成交）');axs[1,1].set_title('成熟可观察产品的成交分布，非净流入',fontsize=11)
    fig.suptitle(f'尾盘广池短样本：{cov["downloaded_ETF"]}只原始ETF，约41日；效果共同样本{uniform.date.nunique()}日\n不报告显著性/年化，不用大量ETF伪增独立时间样本；资金身份未知',fontsize=11);fig.savefig(OUT/'tail_followup.png',dpi=160);plt.close(fig)
    lines=['# 尾盘行情继续验证：广池、跟踪指数与后续走势','',
        '**本轮取得1274只ETF分钟返回；有效样本须另经完整性、日线及历史资格核对。沪深300分钟日历只有41个完整交易日，后续效果共同样本仅15个信号日，只能作探索性描述。**','',
        '## 先说发现','',
        '1. 11月19日182个合格文本代表组中，86.8%尾盘上涨、74.2%尾盘成交量占比高于此前有效20日中位数，尾盘收益中位数约+0.35%。这是当日来源尚待独立日线确认的描述，不是后续预测。沪深300同期约+0.77%，两只先验选定的成熟300ETF约+0.72%与+0.83%，表明共同标的也上涨，不能据此判定是谁买入。',
        '2. 在所有占比异常为正的代表组—日中，约18%尾盘绝对成交额没有增加。因此“尾盘占比高”不能等同于“新增资金涌入”，更不能等同净流入。',
        '3. 共同样本209只曾入选ETF、182个文本组、15个信号日（10月22日至11月11日），各日池规模见明细。尾盘涨幅对下一开盘至收盘收益的日均排名相关为-0.150；对5日收益约-0.010。成交占比异常的对应相关为+0.053/-0.045，尾盘成交额异常为+0.042/-0.076。尺度依赖明显，不能认定“尾盘拉升就追”或“放量就延续”。这些是排名相关，不是策略收益率。',
        '4. 暂时更适合把尾盘指标作为“交易在哪个时段集中、共同标的是否推进”的状态坐标，与已有N/D/H/Q联合观察。下一步应继续积累新日期，再控制全天涨跌、波动和行业，检验是否仍有增量；本轮尚未建立因果解释或可执行规则。','',
        '## 数据与覆盖','',json.dumps(cov,ensure_ascii=False,indent=2),'',
        '沿用上一轮合并目录1871项的境内股票ETF计划池（本地历史目录文件1870行，二者快照不同），按各日上市/退市时间过滤；原Tushare分钟仍无权限，改用公开新浪接口。1274只请求均有返回，不等于1274只全部通过质量和20日基准资格。最终有859只至少一个合格日、500只可形成20个有效日基准；收益共同样本进一步缩小。旧东财样例和新浪在两只300ETF重叠日的成交总量、金额、收盘相互核对；新浪量为股，东财为手，差100倍需换算。成交额字段以实际返回为准，缺失不估算。','',
        '共70212个原始ETF—日中48579个不满足48柱完整日，完整日中另有712个与可用独立日线不符，480个最新日缺日线确认。少成交产品可能缺柱；本轮采取严格排除，不补零柱。因此结果偏向交易较连续、可核对的ETF，不能代表所有流动性层次。完整的排除交叉表另存，不能把“接口返回成功”误当“质量通过”。','',
        '按48根5分钟正常交易柱检查完整日，缺价格端点/负量不补；与Tushare日线核对成交量×100、成交额×1000及开收盘价，已知不符者排除。允许0.5%总量误差和约1个最小价格刻度误差，属于数据审计容差，不是收益优化。最新11月19日多数产品尚缺独立日线复核，只能作来源标注的当日描述；主效果要求信号日、基准20日及持有标签有日线核对。原始完整日、剔除原因及每日覆盖另存。',
        '公开接口只给最近约1970根柱，首日常不完整；少成交产品相同根数可向更早日期延伸，部分零散完整日最早6月11日，不能据此称已有连续半年广池分钟样本。沪深300完整分钟日历为9月16日至11月19日、41个交易日；主效果均为7月6日之后，缺乏制度前的可比广池与指数样本，不能研究沪市收盘制度变更的因果效果。[上交所制度公告](https://star.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20260424_10816474.shtml)。','',
        '## 占比升高与绝对成交增加分开','',
        'C_share=log(末30分钟成交量占比/此前20个同制度有效日占比中位数)；C_amount=log(末30分钟成交额/此前20日同段成交额中位数)；C_rest同理衡量其他时段成交额。基准不含当日，不跨沪市2026-07-06制度边界，缺历史不补。',
        '尾盘占比提高，可能是尾盘放量，也可能是其他时段更冷清。当前成熟代表样本的计数如下，分母为“占比异常为正”的组—日，不是独立市场周期：','',json.dumps(binfo,ensure_ascii=False,indent=2),'',
        '## 共同指数推进还是单只ETF偏离','',
        '对真正跟踪沪深300的文本组，比较ETF末30分钟收益与沪深300指数同期收益；差值是相对跟踪指数的价格变化，不是IOPV溢价或净值分解。二者共同上行不识别谁先买、谁推动谁，也不排除ETF套利传导，只说明并非仅观察到单只ETF孤立上涨。其他ETF相对300的差值不能称纯跟踪误差或beta中性收益。','',tracking.to_string(index=False),'',
        '末3分钟只用实际1分钟样例；5分钟最后一柱含14:55—14:57连续竞价，不能当纯集合竞价。逐值核对R30=连续阶段收益+末3分钟收益，明细另存。','',
        '## 后续延续或回吐','',
        '因子都在收盘后观测，1日收益从下一交易日开盘到当日收盘；5日收益同一开盘入场到第5个市场交易日收盘，按已知日复权因子调整。隔夜跳空另存、绝不混入下一开盘才买入的收益。全市场指数真实日期确定下一日，不按该ETF下一条记录跳过停牌。11月19日无未来标签，不评价其后续成败。',
        '代表先按之前20日实际成交额选，再检查未来标签；同文本组只选一只。比较1/5日用同样完整持有样本，未来5个交易日逐日质量均通过；没有因为某只ETF缺未来价格换另一只代表。因子相关先逐日跨组排名，再对日期等权。','',summary.to_string(index=False),'',
        '历史太短，不报告常规显著性、年化/夏普或胜率承诺；表中的正日数和留一日均值范围用于揭示少数日期依赖。即使有几百只ETF，也只有少量独立日期；1/5日窗口重叠，不能当海量独立观察。4种量价状态与同日比较全部保存，不只留最好的类别。',
        '最新成交分布是样本内ETF的撮合成交额，可用于研究交易在哪些产品集中，不是资金净流入，更不能判定国家队身份。','',
        '![尾盘广池短样本](tail_followup.png)','',
        '资金身份需要独立公开持仓/增持证据；普通买卖、指数调仓、被动执行、套利对冲及收盘机制均是可能解释。数据支持的价格/成交现象与参与者身份分开，不给未经验证的主体归因。无资金账户、费用、整手及盘口可成交模拟，不修改实盘/看板，不用本轮结果生成自动买入或减仓。','',
        '[每日市场形态](market_tail_by_day.csv) · [效果每日明细](daily_effect_information.csv) · [同日状态](daily_states.csv) · [逐日数据质量](daily_quality_coverage.csv) · [个体覆盖与排除](coverage_by_code.csv) · [沪深300跟踪对照](latest_CSI300_tracking_comparison.csv) · [末三分钟](exact_last3_observations.csv)']
    (OUT/'尾盘行情_广池短样本验证.md').write_text('\n'.join(lines),encoding='utf-8');checks=json.loads((OUT/'checks.json').read_text());checks.update(five_holding_days_each_validated=True,representatives_selected_before_future_labels=True,no_false_longhistory_significance=True,last3_identity_verified=True);(OUT/'checks.json').write_text(json.dumps(checks,indent=2));print(cov);print(summary.to_string(index=False));print('LATEST MARKET',market.tail(1).to_string(index=False));print(money.to_string());print(tracking[['code','ETF_tail_simple','index_tail_simple','tracking_change_bp']].to_string(index=False));print(binfo)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
