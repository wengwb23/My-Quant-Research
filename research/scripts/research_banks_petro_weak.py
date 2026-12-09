"""Bank stocks and PetroChina weak-market behavior, known membership and original ticker labels."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_banks_petro_weak_results'
BIG={'601398.SH','601939.SH','601288.SH','601988.SH','601328.SH','601658.SH'}


def main():
 OUT.mkdir(exist_ok=True)
 membership=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');banks=membership[membership.l1_code.eq('801780.SI')].copy();banks['start']=pd.to_datetime(banks.in_date);banks['end']=pd.to_datetime(banks.out_date)
 codes=sorted(set(banks.ts_code)|{'601857.SH','600028.SH'})
 b=AShareStore().bars(codes=codes,start='2020-01-02',end='2026-11-13',columns=['ts_code','date','open','close','amount','adj_factor','pb','dv_ttm']);b['c']=b.close*b.adj_factor;b['o']=b.open*b.adj_factor
 market=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');market['date']=pd.to_datetime(market.trade_date);market=market.set_index('date').sort_index();cal=market.index
 market['past20']=market.close/market.close.shift(20)-1
 benchmark=pd.read_parquet(ROOT/'data/etf_full_history_2010/daily/510300.SH.parquet').set_index('date').reindex(cal);benchmark['c']=benchmark.adj_close;benchmark['o']=benchmark.open*benchmark.adj_factor
 weeks=pd.DataFrame({'date':cal},index=cal).groupby(cal.to_period('W-FRI')).date.agg(['first','last','size'])
 frames={code:a.set_index('date').reindex(cal) for code,a in b.groupby('ts_code')}
 counts={code:a.c.notna().cumsum() for code,a in frames.items()};rows=[];coverage=[]
 for week,w in weeks.iterrows():
  signal=w['last']
  if signal<pd.Timestamp('2020-01-02') or signal>pd.Timestamp('2026-11-13') or w['size']<4 or week+1 not in weeks.index:continue
  current=banks[banks.start.le(signal)&(banks.end.isna()|banks.end.gt(signal))].ts_code.unique();known=[]
  for code in list(current)+['601857.SH','600028.SH']:
   if code in frames and counts[code].at[signal]>=60 and frames[code].at[signal,'c']>0:known.append(code)
  groups={'全部银行':[c for c in current if c in known],'六大行':[c for c in current if c in known and c in BIG],'其他银行':[c for c in current if c in known and c not in BIG],'中石油':['601857.SH'] if '601857.SH' in known else [],'中石化对照':['600028.SH'] if '600028.SH' in known else []}
  for h in [1,4]:
   if week+h not in weeks.index:continue
   entry=weeks.loc[week+1,'first'];exit=weeks.loc[week+h,'last']
   if exit>pd.Timestamp('2026-11-13') or entry>=exit:continue
   bm=benchmark.at[exit,'c']/benchmark.at[entry,'o']-1
   if not np.isfinite(bm):continue
   for group,names in groups.items():
    if not names:continue
    returns=[];pbs=[];divs=[];paths=[]
    for code in names:
     a=frames[code];value=a.at[exit,'c']/a.at[entry,'o']-1 if a.at[entry,'o']>0 and a.at[exit,'c']>0 and a.at[entry,'amount']>0 and a.at[exit,'amount']>0 else np.nan
     returns.append(value);pbs.append(a.at[signal,'pb']);divs.append(a.at[signal,'dv_ttm'])
     paths.append(a.loc[entry:exit,'c']/a.at[entry,'o'] if a.at[entry,'o']>0 else pd.Series(np.nan,index=cal[(cal>=entry)&(cal<=exit)]))
    known_returns=np.isfinite(returns).all();gross=float(np.mean(returns)) if known_returns else np.nan
    nav=pd.concat(paths,axis=1)
    if nav.notna().all().all():
     wealth=np.r_[1,nav.mean(axis=1).to_numpy()];holding_dd=float((wealth/np.maximum.accumulate(wealth)-1).min())
    else:holding_dd=np.nan
    rows.append(dict(signal=signal,entry=entry,exit=exit,horizon=h,group=group,weak=bool(market.at[signal,'past20']<0),market_past20=market.at[signal,'past20'],gross=gross,benchmark=bm,excess=gross-bm,holding_dd=holding_dd,stocks=len(names),missing_returns=int((~np.isfinite(returns)).sum()),median_pb=float(np.nanmedian(pbs)) if np.isfinite(pbs).any() else np.nan,median_dividend_pct=float(np.nanmedian(divs)) if np.isfinite(divs).any() else np.nan,codes=','.join(names)))
  coverage.append(dict(signal=signal,bank_members=len(current),eligible_banks=len(groups['全部银行']),eligible_big=len(groups['六大行'])))
 d=pd.DataFrame(rows);d.to_csv(OUT/'date_results.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'period_coverage.csv',index=False);summary=[]
 for (h,group,weak),g in d.dropna(subset=['gross']).groupby(['horizon','group','weak']):
  lo,hi=block_interval(g,'gross');el,eh=block_interval(g,'excess');summary.append(dict(horizon=h,group=group,weak=weak,dates=len(g),gross=g.gross.mean(),low=lo,high=hi,benchmark=g.benchmark.mean(),excess=g.excess.mean(),excess_low=el,excess_high=eh,positive_fraction=g.gross.gt(0).mean(),beat_fraction=g.excess.gt(0).mean(),median_pb=g.median_pb.median(),median_dividend_pct=g.median_dividend_pct.median()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['horizon','group','weak','year']).agg(dates=('gross','count'),gross=('gross','mean'),benchmark=('benchmark','mean'),excess=('excess','mean'),positive_fraction=('gross',lambda x:x.gt(0).sum()/x.notna().sum()),median_pb=('median_pb','median'),median_dividend_pct=('median_dividend_pct','median')).to_csv(OUT/'yearly.csv')
 # Hindsight down-benchmark comparison explicitly separate from observable weak signal.
 d[d.benchmark.lt(0)].groupby(['horizon','group','weak']).agg(dates=('gross','count'),gross=('gross','mean'),benchmark=('benchmark','mean'),excess=('excess','mean')).to_csv(OUT/'future_market_down_hindsight.csv')
 banks[['ts_code','name','l1_code','l2_name','in_date','out_date']].to_csv(OUT/'bank_membership.csv',index=False)
 cov=dict(bank_membership_codes=banks.ts_code.nunique(),stock_codes_read=b.ts_code.nunique(),stock_rows=len(b),stock_start=str(b.date.min().date()),stock_end=str(b.date.max().date()),signal_dates=d.signal.nunique(),first_signal=str(d.signal.min().date()),last_signal=str(d.signal.max().date()),missing_selected_labels=int(d.missing_returns.sum()),bank_pool_min=int(pd.DataFrame(coverage).eligible_banks.min()),bank_pool_max=int(pd.DataFrame(coverage).eligible_banks.max()),no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 中石油与银行股的弱市表现','',
 '## 定义与样本','',
 '弱市=信号日沪深300价格指数过去20日收益负值。每周至少4个交易日才观测，从下一自然周开盘至第1/4自然周末收盘；不是全年买入持有，也不是年度账户收益。业绩基准为510300ETF同日复权开盘至收盘，避免股票复权与价格指数混比。入池至少60个已有交易日，当前银行行业成员按in/out区间；六大行与其他银行分开，组内事前等权持有，未来缺报价则整个组该期未知、不剔除后重配。','',
 '银行成分来自本地申万银行801780.SI历史区间，目前42个代码。这个档案是事后下载，不是原始历史公告版本，无法声称彻底消除幸存偏差。六大行名单明确固定：工行、建行、农行、中行、交行、邮储；它是机构类别对照，不按回测收益挑选。中石油601857.SH为主要研究，中石化600028.SH仅能源对照。','',
 '## 弱市与非弱市','',s.to_markdown(index=False),'',
 'gross为复权毛收益，positive_fraction为事件正收益比例，excess/beat_fraction分别衡量相对沪深300ETF的平均超额与胜率。不能把超额正理解为绝对赚钱。95%区间是半年块2000次重抽样分位，四周标签重叠、多次探索未校正，不是单次持有收益区间。','',
 '## 估值与收益来源线索','',
 'PB和dv_ttm取信号日股票日线基本面字段，显示各组当时的中位数，仅描述不因果；dv_ttm是历史分红率不是未来承诺。复权收益已含分红调整影响，不额外重复加股息，未模拟到账/税收/再投资。行业和个股可能同时带有市场、价值、红利、能源价格及利率信用周期暴露，本轮尚未进行完整归因，不能把抗跌归因于国家队或某一种机制。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '数据使用本地2020—2026全市场股票库的全部银行及两家能源公司，未只挑现成几只银行。2010—2019股票资料不在当前库，不能声称古早十年回测。当前冻结成熟标签至11月13日，非11月24日最新行情。真实成交涨跌停、手续费、直接股票卖出印花税、整手和股息税未进账本；这些均是毛收益诊断，不提供虚构统一账户指标/四档现金回测。无实盘规则或ETF看板变更。','',
 '[逐年弱市结果](yearly.csv) · [逐期池规模](period_coverage.csv) · [全部银行](bank_membership.csv) · [随后大盘也跌：事后对照](future_market_down_hindsight.csv)']
 (OUT/'中石油与银行股的弱市表现研究.md').write_text('\n'.join(report),encoding='utf-8');print(s[s.horizon.eq(4)&s.weak].to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 d=pd.read_csv(OUT/'date_results.csv',parse_dates=['signal']);weak=d[d.weak&d.horizon.eq(4)].copy();pairs=[]
 for left,right in [('六大行','其他银行'),('中石油','六大行')]:
  a=weak[weak.group.eq(left)][['signal','gross']].merge(weak[weak.group.eq(right)][['signal','gross']],on='signal',suffixes=('_left','_right')).dropna();a['difference']=a.gross_left-a.gross_right;lo,hi=block_interval(a,'difference');pairs.append(dict(left=left,right=right,dates=len(a),difference=a.difference.mean(),low=lo,high=hi))
 pd.DataFrame(pairs).to_csv(OUT/'same_date_pairs.csv',index=False)
 weak.groupby('group').agg(dates=('gross','count'),min_return=('gross','min'),return_10percent=('gross',lambda x:x.quantile(.1)),median_holding_dd=('holding_dd','median'),worst_holding_dd=('holding_dd','min'),holding_dd_known=('holding_dd','count')).to_csv(OUT/'holding_risk.csv')
 y=pd.read_csv(OUT/'yearly.csv');y=y[y.horizon.eq(4)&y.weak&y.group.isin(['中石油','六大行','其他银行'])]
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
 for group,g in y.groupby('group'):ax.plot(g.year,g.gross*100,marker='o',label=group)
 ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('弱市观察后四周平均毛收益（%）');ax.set_title('分年弱市事件均值｜复权收益，非年度账户收益');ax.legend();ax.set_xticks(sorted(y.year.unique()));fig.savefig(OUT/'weak_years.png',dpi=160);plt.close(fig)
 p=OUT/'中石油与银行股的弱市表现研究.md';s=p.read_text(encoding='utf-8')
 text='''## 本轮发现

此前微观候选尚未确认稳定独立可交易价值，不等于全部无效。换到明确企业类别，2020年至2026-11-13成熟资料中，弱市信号后四周：中石油平均毛收益+2.256%、正收益比例56.2%；六大行等权+1.638%、65.4%；全部银行等权+0.780%、53.6%；其他银行+0.628%、51.7%。大组缺报价日期不完全相同，同日期配对另存，不能把不同支持均值直接相减。

六大行的平均超额相对510300ETF约+1.627个百分点，半年块区间[+0.480,+2.813]；中石油超额约+2.245个百分点，区间[-0.121,+4.569]仍跨零。四周重叠及反复探索未全路径校正，不能据单次区间结论做实盘配置。

分年反例很重要：六大行2020/2021弱市四周均值约-0.083%/-0.398%；中石油2020约-2.294%，2024/2025虽绝对上涨却落后同日大盘。2022/2023中石油约+1.693%/+4.939%，六大行约+0.662%/+1.737%，值得继续研究而非直接称万能避险。当前结果不识别国家队/护盘行为，也不等于全天市场下跌时它们必涨。

后续重点应把中石油的能源周期暴露与银行内部的大行/股份行/城农商行差异分开，检验低估值、分红及市场暴露的作用；PB与历史股息率只能提供描述线索，不能据此确定因果。日内持有期风险另存，结束时收益正也可能经历显著下跌。

![弱市分年](weak_years.png)

'''
 if '## 本轮发现' not in s:s=s.replace('## 定义与样本',text+'## 定义与样本',1)
 s+='\n\n[同日期配对](same_date_pairs.csv) · [四周持有期风险](holding_risk.csv)。持有期回撤为单次固定篮子的日终回撤，非全策略最大回撤；缺完整日线则未知。60日预热从本地2020年起累计，因此早期等待不能解释为择时。\n';p.write_text(s,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
