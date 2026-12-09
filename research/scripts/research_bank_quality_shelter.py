"""Local bank quality pilot; no inferred SOE ownership or new network requests."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
from research_weak_theme_continuation import block_interval
OUT=ROOT/'research/results/research_bank_quality_shelter_results'
BIG={'601398.SH','601939.SH','601288.SH','601988.SH','601328.SH','601658.SH'}
FACTORS=['profitability','stability','dividend','cheapness','size']


def main():
 OUT.mkdir(exist_ok=True)
 m=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');m=m[m.l1_code.eq('801780.SI')].copy();m['start']=pd.to_datetime(m.in_date);m['end']=pd.to_datetime(m.out_date)
 meta=pd.read_parquet(ROOT/'data/a_share_foundation/metadata/20261116/securities.parquet').set_index('ts_code');listing=pd.to_datetime(meta.list_date)
 f=pd.read_parquet(ROOT/'data/bank_financial_history_20261115/announced_by_20261113.parquet')[['ts_code','ann_date','end_date','roa_yearly','roe_yearly']].drop_duplicates();f['ann']=pd.to_datetime(f.ann_date);f['period']=pd.to_datetime(f.end_date)
 f=f[f.period.dt.month.eq(12)&f.period.dt.day.eq(31)].copy();f['list_date']=f.ts_code.map(listing);f=f[f.ann.ge(f.list_date)]
 conflict=f.groupby(['ts_code','ann','period'])[['roa_yearly','roe_yearly']].nunique().max(axis=1).gt(1);bad=set(conflict[conflict].index)
 f.loc[[tuple(x) in bad for x in f[['ts_code','ann','period']].to_numpy()],['roa_yearly','roe_yearly']]=np.nan
 f=f.drop_duplicates(['ts_code','ann','period']);bycode={code:g for code,g in f.groupby('ts_code')}
 original=pd.read_csv(ROOT/'research/results/research_banks_petro_weak_results/date_results.csv',parse_dates=['signal','entry','exit']);signals=original.drop_duplicates(['signal','horizon'])
 b=AShareStore().bars(codes=m.ts_code.unique(),start='2020-01-02',end='2026-11-13',columns=['ts_code','date','open','close','adj_factor','amount','pb','dv_ttm','total_mv']);b['c']=b.close*b.adj_factor;b['o']=b.open*b.adj_factor
 bs={code:g.set_index('date') for code,g in b.groupby('ts_code')};rows=[];audit=[]
 for s in signals.itertuples():
  members=m[m.start.le(s.signal)&(m.end.isna()|m.end.gt(s.signal))].ts_code.unique()
  for code in members:
   record=dict(signal=s.signal,horizon=s.horizon,code=code,status='unknown');audit.append(record)
   if code not in bs or s.signal not in bs[code].index:record['status']='missing_signal_quote';continue
   a=bs[code];t=a.loc[s.signal]
   if not t.c>0 or len(a.loc[:s.signal].dropna(subset=['c']))<60:record['status']='quote_warmup';continue
   if code not in bycode:record['status']='no_public_annual_reports';continue
   # Treat same-day announcements as after-close unknown; retain latest available revision per report year.
   annual=bycode[code];annual=annual[annual.ann.lt(s.signal)].sort_values(['period','ann']).drop_duplicates('period',keep='last').tail(4)
   if len(annual)<4 or annual.period.dt.year.diff().dropna().ne(1).any():record['status']='fewer_than4_consecutive_public_years';continue
   if (s.signal-annual.period.max()).days>550:record['status']='stale_annual_report';continue
   if annual[['roa_yearly','roe_yearly']].isna().any().any():record['status']='unknown_or_conflicting_profitability';continue
   if not t.pb>0 or not np.isfinite(t.dv_ttm) or not t.total_mv>0:record['status']='missing_valuation_dividend_size';continue
   value=np.nan
   if s.entry in a.index and s.exit in a.index:
    en=a.loc[s.entry];ex=a.loc[s.exit]
    if en.o>0 and ex.c>0 and en.amount>0 and ex.amount>0:value=ex.c/en.o-1
   record['status']='eligible';rows.append(dict(signal=s.signal,entry=s.entry,exit=s.exit,horizon=s.horizon,code=code,weak=bool(s.weak),gross=value,benchmark=s.benchmark,profitability=annual.roa_yearly.mean(),stability=-annual.roa_yearly.std(ddof=1),dividend=t.dv_ttm,cheapness=-np.log(t.pb),size=np.log(t.total_mv),positive_roa_years=int(annual.roa_yearly.gt(0).sum()),roe_mean=annual.roe_yearly.mean(),big=code in BIG,latest_ann=annual.ann.max(),latest_period=annual.period.max()))
 q=pd.DataFrame(rows);q.to_parquet(OUT/'point_in_time_panel.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'coverage_exclusions.csv',index=False);events=[];ics=[]
 for (signal,h),g in q.groupby(['signal','horizon']):
  if len(g)<10:continue
  choices={'all_eligible':g,'big_eligible':g[g.big]}
  n=max(1,int(np.ceil(len(g)/3)))
  for col in FACTORS:choices[col]=g.sort_values([col,'code'],ascending=[False,True]).head(n)
  score=g[FACTORS[:4]].rank(pct=True).mean(axis=1);choices['quality_value']=g.loc[score.sort_values(ascending=False,kind='stable').head(n).index]
  for rule,a in choices.items():
   if a.empty:continue
   # Frozen choice; group missing label means unknown, never drop then reweight.
   known=a.gross.notna().all();events.append(dict(signal=signal,horizon=h,weak=bool(g.weak.iloc[0]),rule=rule,gross=a.gross.mean() if known else np.nan,benchmark=g.benchmark.iloc[0],stocks=len(a),codes=','.join(a.code)))
  known=g[g.gross.notna()]
  for col in FACTORS:ics.append(dict(signal=signal,horizon=h,weak=bool(g.weak.iloc[0]),factor=col,IC=known[col].corr(known.gross,method='spearman') if known[col].nunique()>1 else np.nan))
 d=pd.DataFrame(events);d['excess']=d.gross-d.benchmark;d.to_csv(OUT/'date_choices.csv',index=False);pd.DataFrame(ics).to_csv(OUT/'date_IC.csv',index=False);summary=[]
 baseline=d[d.rule.eq('all_eligible')][['signal','horizon','gross']].rename(columns={'gross':'baseline'});d=d.merge(baseline,on=['signal','horizon'],validate='many_to_one');d['vs_bank_pool']=d.gross-d.baseline
 for (h,weak,rule),g in d.dropna(subset=['gross','baseline']).groupby(['horizon','weak','rule']):
  lo,hi=block_interval(g,'vs_bank_pool');summary.append(dict(horizon=h,weak=weak,rule=rule,dates=len(g),gross=g.gross.mean(),excess=g.excess.mean(),vs_bank_pool=g.vs_bank_pool.mean(),low=lo,high=hi,hit=g.gross.gt(0).mean(),mean_stocks=g.stocks.mean()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False);d.assign(year=d.signal.dt.year).groupby(['horizon','weak','rule','year']).agg(dates=('gross','count'),gross=('gross','mean'),vs_bank_pool=('vs_bank_pool','mean')).to_csv(OUT/'yearly.csv')
 q.groupby('signal').agg(stocks=('code','nunique'),big=('big','sum'),positive4_roa=('positive_roa_years',lambda x:x.eq(4).mean())).to_csv(OUT/'period_coverage.csv')
 cov=dict(scope='bank pilot, not full historical SOE universe',bank_codes=m.ts_code.nunique(),eligible_codes=q.code.nunique(),signal_dates=q.signal.nunique(),first=str(q.signal.min().date()),last=str(q.signal.max().date()),label_end='2026-11-13',conflicting_annual_keys=len(bad),eligible_rows=len(q),exclusions=pd.DataFrame(audit).status.value_counts().to_dict(),no_live_change=True,no_new_OOS=True,ownership_download_blocked='automatic approval review could not run due usage limit; no bypass attempted')
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 优质国企弱市研究：银行财务韧性试点','',
 '## 范围与时点','',
 '全央国企实控人下载受到自动审批额度限制，本轮仅完成本地42银行对照，不将未知所有制归国企。六大行是已明确类别；其他银行不假设全为国有。身份历史尚未完整核验，因此不称全体国企策略。','',
 '每周信号用此前已公告的连续四个年度ROA/ROE，公告日严格早于信号；拒绝上市前公告记录、同公告同报告期冲突值、过旧年度。最后四个年度报告不等于最新四个季度。数据为事后下载的历史报表，公告时点过滤不能消除所有回溯修订，未声称原始公告版本。','',
 '## 质量与估值定义','',
 '盈利能力=四年度ROA均值；稳定性=-四年度ROA样本标准差；分红=信号日历史dv_ttm；便宜程度=-log(PB)；规模=log总市值。ROA/ROE原始百分数单位保留，只在银行内部排名。质量估值组合为盈利/稳定/历史分红/便宜四项截面百分位等权均值，选前ceil(N/3)，与单指标和规模对照同池。四项等权及三分组为冻结研究设置，不是理论最优参数。','',
 '连续盈利只能说明过去没有会计亏损，不代表资产质量、未来利润或现金分红安全；银行ROA稳定还可能涉及计提节奏和风险确认。本轮没有完整净息差、不良迁徙/拨备、资本充足及分红公告档案，不能定义完整“优质”。','',
 '## 同池结果','',s.to_markdown(index=False),'',
 '收益为下周开盘至1/4自然周末复权毛收益，弱市=信号CSI300过去20日负。基准all_eligible是当时同时满足四年财报与估值条件的所有银行，不是全42银行。big_eligible是同池六大行子集，早期可能不足6只。先定选择，再查未来报价，未知整期不替换。均值为独立事件，不是年度账户回报；半年块2000次区间未校正历史反复试验。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '2010—2019股票行情不足，未虚构十年回测，2020起预热后信号支持仍受新股四年公开年度历史限制。资料冻结11月13日成熟标签，非最新行情；公司分类历史下载非原公告档案，退市/修订等限制保留。无实盘或看板修改，无现金账户，不报告虚构净收益、夏普、Alpha/Beta、回撤修复、换手及四档正式账户指标。','',
 '[逐年](yearly.csv) · [排除明细](coverage_exclusions.csv) · [逐期池](period_coverage.csv) · [时点面板](point_in_time_panel.parquet)']
 (OUT/'银行财务韧性与估值试点.md').write_text('\n'.join(report),encoding='utf-8');print(s[s.horizon.eq(4)&s.weak].to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 q=pd.read_parquet(OUT/'point_in_time_panel.parquet');assert q.latest_ann.lt(q.signal).all()
 checks=dict(announcements_strictly_before_signal=True,all_four_roa_positive_fraction=float(q.positive_roa_years.eq(4).mean()),no_live_change=True,full_SOE_identity_not_verified=True)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
 s=pd.read_csv(OUT/'summary.csv');z=s[s.horizon.eq(4)&s.weak].set_index('rule').reindex(['big_eligible','size','dividend','quality_value','stability','cheapness','profitability'])
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');ax.errorbar(range(len(z)),z.vs_bank_pool*100,yerr=[(z.vs_bank_pool-z.low)*100,(z.high-z.vs_bank_pool)*100],fmt='o',capsize=4);ax.axhline(0,color='gray',lw=.7);ax.set_xticks(range(len(z)),['合格六大行','大市值','高历史股息率','质量估值组合','ROA稳定','低PB','高ROA']);ax.set_ylabel('相对同池银行均值的四周收益差（百分点）');ax.set_title('银行试点：151个弱市周｜毛收益诊断、未校正重复试验');fig.savefig(OUT/'quality_comparison.png',dpi=160);plt.close(fig)
 last=q[q.signal.eq(q.signal.max())&q.big].drop_duplicates('code').copy();last['pb']=np.exp(-last.cheapness);last[['signal','code','profitability','stability','dividend','pb','latest_ann','latest_period']].to_csv(OUT/'frozen_big_bank_profile.csv',index=False)
 p=OUT/'银行财务韧性与估值试点.md';text=p.read_text(encoding='utf-8')
 conclusion='''## 本轮发现

本地42银行均曾满足研究条件，逐期合格银行不同；151个弱市四周共同日期中，合格银行均值+0.967%，合格六大行子集+1.706%，大市值三分组+1.437%，高历史股息率+1.277%，四项质量估值组合+1.214%。六大行相对同池优势+0.740个百分点、区间[+0.187,+1.341]，大市值+0.471、区间[+0.075,+0.825]；其他单项和质量组合区间跨零，所有反复尝试未全路径校正。

重要限制：每个合格观察的四年度ROA都为正，意味着“四年盈利”在这批银行中没有筛选力，不能仅据持续账面盈利认定优质或信用风险低。ROA稳定、高ROA与低PB也尚未证明独立的弱市保护作用。当前更像规模和机构类别线索，不是已经解释政策支持/资产质量的因果。

逐年仍有失败，六大行合格子集2020/21四周事件均值负；质量组合没有稳定覆盖全部弱市。早期六大行子集不足6只，不能与前轮完整6行组合直接混用。资料和估值冻结至既有11月13日成熟标签，最新公开画像仅11月6日信号，不作今天买入建议。

全央国企身份下载未执行：自动审批检查因额度限制无法完成，未认定不安全，也未通过其他渠道绕过。当前研究只能称银行试点，缺完整历史控制人、净息差/拨备/不良迁徙/资本和现金分红记录；后续应扩企业身份与风险证据，不从近期收益追认“优质”。

![财务与估值对照](quality_comparison.png)

'''
 if '## 本轮发现' not in text:text=text.replace('## 范围与时点',conclusion+'## 范围与时点',1)
 text+='\n\n[冻结六大行财务画像](frozen_big_bank_profile.csv)，仅研究信息，不是当前持仓或推荐清单。\n';p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
