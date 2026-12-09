"""Minute tail-factor definitions and strictly labeled limited-data pilot, no actor attribution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_trading_results';STORE=ROOT/'data/etf_tail_minutes/20261119'

def expected_slots(freq):
    if freq=='1':return set(['09:30']+pd.date_range('2000-01-01 09:31','2000-01-01 11:30',freq='min').strftime('%H:%M').tolist()+pd.date_range('2000-01-01 13:01','2000-01-01 15:00',freq='min').strftime('%H:%M').tolist())
    return set(pd.date_range('2000-01-01 09:35','2000-01-01 11:30',freq='5min').strftime('%H:%M').tolist()+pd.date_range('2000-01-01 13:05','2000-01-01 15:00',freq='5min').strftime('%H:%M').tolist())

def main():
    OUT.mkdir(exist_ok=True);frames=[]
    for path in list((OUT/'inputs').glob('public_*min.parquet'))+list(STORE.glob('*min.parquet')):
        d=pd.read_parquet(path)
        if 'trade_time' not in d:continue
        freq='1' if '1min' in path.name else '5';d['freq']=freq;d['source_file']=str(path.relative_to(ROOT));frames.append(d[['ts_code','trade_time','open','high','low','close','vol','amount','freq','source_file']])
    bars=pd.concat(frames,ignore_index=True);bars.trade_time=pd.to_datetime(bars.trade_time);conflicts=bars.groupby(['ts_code','freq','trade_time'])[['close','vol','amount']].nunique().max(axis=1);bad=conflicts[conflicts>1].index;bars=bars[~pd.MultiIndex.from_frame(bars[['ts_code','freq','trade_time']]).isin(bad)].drop_duplicates(['ts_code','freq','trade_time']);bars['date']=bars.trade_time.dt.normalize();bars['clock']=bars.trade_time.dt.strftime('%H:%M');rows=[];audit=[]
    for (code,freq,date),g in bars.groupby(['ts_code','freq','date']):
        g=g.sort_values('trade_time');reg=g[((g.clock>='09:30')&(g.clock<='11:30'))|((g.clock>='13:00')&(g.clock<='15:00'))].copy();slots=expected_slots(freq);known=set(reg.clock);complete=slots.issubset(known);numeric=np.isfinite(reg[['close','vol','amount']]).all().all() and not reg[['vol','amount']].lt(0).any().any();totalv=reg.vol.sum();totala=reg.amount.sum();tail=reg[(reg.clock>'14:30')&(reg.clock<='15:00')];placebo=reg[(reg.clock>'14:00')&(reg.clock<='14:30')];prices=reg.set_index('clock').close
        positive=reg[reg.vol.gt(0)&reg.amount.gt(0)&reg.close.gt(0)];unitratio=(positive.amount/positive.vol/positive.close).median();unit=100 if abs(np.log(unitratio/100))<.05 else (1 if abs(np.log(unitratio))<.05 else np.nan)
        entry=dict(code=code,freq=freq,date=date,bars=len(reg),complete_slots=complete,missing_slots=len(slots-known),valid_numeric=bool(numeric),volume_unit_shares=unit,unit_ratio=unitratio,total_volume=totalv,total_amount=totala)
        audit.append(entry)
        if not complete or not numeric or totalv<=0 or totala<=0 or not np.isfinite(unit):continue
        if not all(t in prices and prices[t]>0 for t in ['14:00','14:30','15:00']):continue
        row=dict(**entry,tail_volume_share=tail.vol.sum()/totalv,tail_amount_share=tail.amount.sum()/totala,tail_return=np.log(prices['15:00']/prices['14:30']),placebo_amount_share=placebo.amount.sum()/totala,placebo_return=np.log(prices['14:30']/prices['14:00']),close_price=prices['15:00'],tail_regime='SH_call_since_20260706' if code.endswith('.SH') and date>=pd.Timestamp('2026-07-06') else ('SH_continuous_pre_20260706' if code.endswith('.SH') else 'SZ_call'))
        if freq=='1' and '14:57' in prices and prices['14:57']>0:
            last3=reg[(reg.clock>'14:57')&(reg.clock<='15:00')];row.update(last3_volume_share=last3.vol.sum()/totalv,last3_amount_share=last3.amount.sum()/totala,last3_return=np.log(prices['15:00']/prices['14:57']),pre_1457_return=np.log(prices['14:57']/prices['14:30']))
        rows.append(row)
    f=pd.DataFrame(rows).sort_values(['code','freq','date']);pd.DataFrame(audit).to_csv(OUT/'minute_quality_audit.csv',index=False)
    for (code,freq,regime),g in f.groupby(['code','freq','tail_regime']):
        prior=g.tail_volume_share.rolling(20,min_periods=20).median().shift(1);f.loc[g.index,'tail_volume_abnormal']=np.log(g.tail_volume_share/prior).where(prior.gt(0)&g.tail_volume_share.gt(0));f.loc[g.index,'prior_valid_days']=np.minimum(np.arange(len(g)),20)
    f.to_csv(OUT/'tail_daily_features.csv',index=False);checks=[]
    for (code,date),g in f.groupby(['code','date']):
        if set(g.freq)=={'1','5'}:
            a=g[g.freq.eq('1')].iloc[0];b=g[g.freq.eq('5')].iloc[0];volume_error=abs(a.total_volume-b.total_volume)/max(a.total_volume,b.total_volume);amount_error=abs(a.total_amount-b.total_amount)/max(a.total_amount,b.total_amount);checks.append(dict(code=code,date=date,volume_error=volume_error,amount_error=amount_error,close_difference=abs(a.close_price-b.close_price),within_half_percent=volume_error<=.005 and amount_error<=.005 and abs(a.close_price-b.close_price)<=.00101))
    pd.DataFrame(checks).to_csv(OUT/'cross_frequency_check.csv',index=False)
    # Separate external daily validation; Nov19daily was not available from prior Tushare refresh.
    daily=[]
    for code in f.code.unique():
        path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
        if path.exists():daily.append(pd.read_parquet(path,columns=['ts_code','date','vol','amount','close']))
    inputs=ROOT/'research/results/research_etf_short_shocks_results/inputs'
    for path in inputs.glob('fund_daily_*.parquet'):
        d=pd.read_parquet(path);d['date']=pd.to_datetime(d.trade_date);daily.append(d[['ts_code','date','vol','amount','close']])
    d=pd.concat(daily,ignore_index=True).drop_duplicates(['ts_code','date'],keep='last').rename(columns={'ts_code':'code','vol':'daily_vol','amount':'daily_amount','close':'daily_close'});v=f.merge(d,on=['code','date'],how='left',validate='many_to_one');v['daily_amount_error']=abs(v.total_amount-v.daily_amount*1000)/(v.daily_amount*1000);v['daily_volume_error']=abs(v.total_volume*v.volume_unit_shares-v.daily_vol*100)/(v.daily_vol*100);v[['code','freq','date','daily_amount_error','daily_volume_error','daily_close','close_price']].to_csv(OUT/'external_daily_check.csv',index=False)
    # Prefer1minute for same-day observed tail;5minute for20day baseline when available.
    latest=f[f.date.eq(f.date.max())].sort_values('freq').drop_duplicates('code');latest.to_csv(OUT/'latest_pilot.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True,layout='constrained');display=bars[bars.freq.eq('1')&bars.date.eq(bars.date.max())&bars.ts_code.isin(['510300.SH','159919.SZ'])&bars.clock.between('13:00','15:00')].copy()
    for code,g in display.groupby('ts_code'):
        g=g.sort_values('trade_time');p1430=g[g.clock.eq('14:30')].close.iloc[0];day=f[(f.code==code)&(f.freq=='1')&(f.date==g.date.iloc[0])].iloc[0];axs[0].plot(g.trade_time,(g.close/p1430-1)*100,label=code);axs[1].plot(g.trade_time,g.amount/day.total_amount*100,label=code)
    for ax in axs:
        ax.axvline(pd.Timestamp(str(bars.date.max().date())+' 14:30'),c='gray',ls='--',lw=1);ax.axvline(pd.Timestamp(str(bars.date.max().date())+' 14:57'),c='gray',ls=':',lw=1);ax.legend()
    import matplotlib.dates as mdates
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'));axs[0].set_ylabel('相对14:30价格变化（%）');axs[1].set_ylabel('每分钟成交额/全天成交额（%）');axs[0].set_title(f'{bars.date.max():%Y-%m-%d} 两只300ETF尾盘形态：受限试点，买方身份未知');fig.savefig(OUT/'tail_pilot.png',dpi=160);plt.close(fig)
    planned=json.loads((OUT/'download_summary.json').read_text());summary=dict(status='limited_pilot_not_market_inference',catalog=planned['catalog'],planned_domestic_ETFs=planned['eligible_ETFs'],actual_ETFs=bars.ts_code.nunique(),actual_first=str(bars.date.min().date()),actual_last=str(bars.date.max().date()),full_valid_ETF_days=len(f[['code','date']].drop_duplicates()),one_minute_days=int(f.freq.eq('1').sum()),five_minute_days=int(f.freq.eq('5').sum()),abnormal20_available_rows=int(f.tail_volume_abnormal.notna().sum()),conflicting_timestamp_rows=len(bad),network_circuit_open=planned['circuit_open'])
    (OUT/'pilot_coverage.json').write_text(json.dumps(summary,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(no_actor_identification_claim=True,no_daily_close_proxy_for_tail=True,unavailable_minute_data_not_zero=True,calendar_regime_recorded=True,no_live_change=True),indent=2));print(summary);print(latest[['code','freq','date','tail_volume_share','tail_amount_share','tail_return','last3_return']].to_string(index=False));print(f[f.tail_volume_abnormal.notna()][['code','date','tail_volume_share','tail_volume_abnormal']].tail().to_string(index=False));print(pd.DataFrame(checks).to_string(index=False))
    (OUT/'research_protocol.json').write_text(json.dumps(dict(status='New tail-observation module, definitions and limited pilot only; no marketwide return/actor inference.',primary='30min14:30-15:00 volume/amount share and logprice change;1minute final3minutes separate,5minute finalbar not auction-only. Fixed20priorvaliddays same-regime median baseline; insufficient baseline missing.',identity='Do not infer investor identity, manipulation, netcapital flow or policy intention from OHLCV. Public holdings disclosures only separate evidence, point-in-time discipline.',controls='Sameclock prior20days, prior30min14:00-14:30, pre-tail decline/risk, SH/SZ closingregime split20260706, month/quarterends and indexrebalances to be verified, samebenchmark duplicates and listing age. Keep marketcommon and relativeindustry effects separate.',outcomes='Planned nextopen-close and next5sessions, overnightgap separately not attainable nextopen entry return. No effect backtest yet because only4ETF/one mature20daybaseline and public connection failures; no livechange.'),indent=2))
    table=latest[['code','freq','date','tail_volume_share','tail_amount_share','tail_return','last3_volume_share','last3_return']].copy();table['tail_return_simple']=np.expm1(table.tail_return);table['last3_return_simple']=np.expm1(table.last3_return);table.to_csv(OUT/'latest_pilot_readable.csv',index=False)
    lines=['# 尾盘交易研究：定义、制度变化与受限试点','',
        '**状态：研究模块已加入，分钟数据受限；没有全市场规律、资金身份或盈利结论。**','',
        '## 研究什么','',
        '把“尾盘是否存在集中放量、价格上行、弱市支撑及后续延续”作为可观测问题；国家队参与作为需要额外独立证据的假设，不把尾盘现象自动命名为国家队买入或操纵。每笔成交都有买卖双方，成交额不是资金净流入；OHLCV也不提供账户身份。',
        '当前市场坐标N/D/H/Q保留，本模块是日内观察补充，不先把多个尾盘指标任意加权成第五条独立轴。','',
        '## 必须控制的真实制度变化','',
        '2026年7月6日起，沪市基金收盘阶段改为14:57—15:00集合竞价；深市基金此前已经采用收盘集合竞价，本次不改。更早时期的沪市基金最后三分钟仍属连续竞价，不能跨制度混算“收盘竞价异常”。盘后固定价格交易另列，不能混入正常尾盘。',
        '[上交所修订公告](https://star.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20260424_10816474.shtml) · [上交所2026交易规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml) · [证监局关于沪深规则差异的说明](https://www.csrc.gov.cn/shanghai/c105566/c7643909/content.shtml)','',
        '## 固定指标与计算口径','',
        '分钟标签按供应商末端时间读取并核对完整时槽。正常日内成交集合为9:30—11:30与13:00—15:00，14:30端点收盘价用作边界。末30分钟成交集合取14:30之后、15:00及之前；不是把14:30结束的前一分钟也算进去。1分钟数据另取14:57之后至15:00。5分钟15:00柱还包含14:55—14:57连续竞价，不能冒充纯集合竞价成交。',
        '- 尾盘成交量占比：`V30 = sum(volume_14:30以后至15:00) / sum(volume_正常日内)`。',
        '- 尾盘成交额占比：`A30 = sum(amount_尾盘) / sum(amount_正常日内)`，与V30分别保留，不叫净流入。',
        '- 异常占比：`CV30 = log(V30 / median(该ETF此前20个有效日同制度V30))`；不含当日，不跨制度预热，零分母/不足20日留空。',
        '- 尾盘价格变化：`R30 = log(P15:00 / P14:30)`；末三分钟`R3=log(P15:00/P14:57)`；连续阶段`Rpre=log(P14:57/P14:30)`，并核对`R30=Rpre+R3`。',
        '- 14:00—14:30同长度窗口作时段参照；未来再按当天14:30前涨跌、既有波动、市场状态、指数调样/月末季末等分层，不优化最赚钱窗口。',
        '占比无需假定全天240分钟均匀成交；先用同ETF同时间段历史基准，避免将正常日内成交节律当异常。数据中vol经金额/价格核对约为100股单位，金额为元；与Tushare日成交量的手、金额的千元先统一。均价字段是成交均价，不当作IOPV。','',
        '## 实际数据覆盖与限制','',json.dumps(summary,ensure_ascii=False,indent=2),'',
        '先从1871目录审查，1274只符合计划期历史上市资格的境内股票ETF列入扩池。Tushare etf_mins两次探测均返回未开通访问权限；[官方说明](https://tushare.pro/document/2?doc_id=387)明确历史分钟需单独权限。未使用日线收盘位置假装尾盘。',
        '本地已有AkShare可取得少量东财分钟样例，但广池下载实际少量请求后连续连接/代理错误，自动停止；2536个计划任务未发出，不能叫全市场已下载。实际只有4只ETF，2只成熟300ETF加2只刚上市ETF；两只300ETF跟踪同一市场，不能当两个独立市场，刚上市者没有20日基准。仅510300的5分钟样例有31个有效日、11个可计算滞后20日异常的观测。全部已取得数据都在制度调整后，不能据此检验制度变更前后。',
        '1分钟仅覆盖近5个交易日，5分钟现有样例2026-10-08起；历史长度不足。最新11月19日Tushare日线尚无有效返回，因此该日样例未完成独立日线复核；此前重叠日的分钟汇总与日线差异、跨频率差异均留档。最新510300的1/5分钟总量与收盘相符；159919最新日没有5分钟复核，仍是单源观察。','',
        '## 最新样例：不是市场结论','',table.to_string(index=False),'',
        '11月19日公开分钟样例中，510300末30分钟成交量占约60.8%、159919约93.4%；末30分钟价格分别约+0.72%、+0.83%。但末三分钟价格分别约-0.025%、-0.047%，主要放量上行出现在更早连续竞价阶段。不能将整个尾盘放量等同最后三分钟竞价拉升，更不能识别买方。样例ETF在取数之前按接口/宽基对照选取，不按结果选出；仍然只有一个宽基的两只相关产品。',
        '510300的5分钟样例里，11月19日V30相对前20个有效日中位数约2.63倍。它只验证指标能识别该样例的成交集中；不报告显著性、策略胜率或盈利。',
        '![尾盘受限样例](tail_pilot.png)','',
        '## 后续验证顺序','',
        '1. 补足稳定、跨行业跨宽基的分钟数据及制度调整前样本，继续按历史可用性和滞后流动性选代表；同指数重复ETF分组，不因少数样例给全市场结论。',
        '2. 先检验弱市尾盘是否更易同步放量上行、哪些产品集中；将14:30—14:57和末三分钟分开，保留正常日、月末/调样、沪深差异等对照。保持市场共同变化，另看行业相对变化，不能先减掉大盘再否定共同支撑现象。',
        '3. 再验证次日开盘到收盘、未来5日的延续或回吐；隔夜跳空单独报告，不把不可获得的收盘后涨幅算成下一开盘买入收益。数据不足前不选尾盘买入规则。',
        '4. 要讨论国家队身份，需独立公开增持或持仓披露等证据；季度持仓变化也不能定位某一天某一分钟。还需排除被动调仓、指数调整、套利对冲、流动性/订单执行等解释。','',
        '没有完整分钟历史和交易账户，不计算虚构年化/夏普/alpha/beta/回撤；没有启用交易、修改实盘或将受限样本当样本外。','',
        '[Tushare权限审计](minute_access_audit.csv) · [广池下载结果](download_summary.json) · [分钟质量](minute_quality_audit.csv) · [日线复核](external_daily_check.csv) · [跨频率复核](cross_frequency_check.csv) · [指标明细](tail_daily_features.csv)']
    (OUT/'尾盘交易研究_定义与数据试点.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
