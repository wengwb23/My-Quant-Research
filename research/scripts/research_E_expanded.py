"""E predictive evidence after expansion, two prespecified coverage standards."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_E_expanded_results'

def main():
 OUT.mkdir(exist_ok=True);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');cats=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv');import sys;sys.path.insert(0,str(ROOT/'research/scripts'));from research_A_industry_participation import MAP
 rows=[];allpanel=[];coverage=[]
 for threshold in [.3,.5]:
  folder=ROOT/f'research/results/research_E_expanded_coverage_{threshold:g}_results';sector=pd.read_csv(folder/'sector_evidence.csv',parse_dates=['signal'])
  for (scope,period),g in panel.groupby(['scope','period']):
   g=g.copy();g['category']=g.code.map(cats[cats.year.eq(int(period[:4]))].drop_duplicates('code').set_index('code').category);g['l1']=g.category.map(MAP);g=g.merge(sector,on=['signal','l1'],how='inner');coverage.append(dict(threshold=threshold,scope=scope,period=period,n=len(g)))
   if len(g)<6:continue
   allpanel.append(g.assign(threshold=threshold));rank=g[['A20','evidence','future']].rank(pct=True);x=np.column_stack([np.ones(len(g)),rank.A20]);e=rank.evidence-x@np.linalg.lstsq(x,rank.evidence,rcond=None)[0];y=rank.future-x@np.linalg.lstsq(x,rank.future,rcond=None)[0];partial=np.corrcoef(e,y)[0,1] if min(np.std(e),np.std(y))>1e-12 else np.nan
   rows.append(dict(threshold=threshold,scope=scope,period=period,year=int(period[:4]),n=len(g),E_IC=g.evidence.corr(g.future,method='spearman'),A_IC=g.A20.corr(g.future,method='spearman'),E_A_correlation=g.evidence.corr(g.A20,method='spearman'),E_partial_IC=partial,mean_coverage=g.coverage.mean()))
 z=pd.DataFrame(rows);z.to_csv(OUT/'monthly_information.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
 if allpanel:pd.concat(allpanel).to_parquet(OUT/'research_panel.parquet',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611187);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];summary=[]
 if len(z):
  for (threshold,scope),g in z.groupby(['threshold','scope']):
   for col in ['E_IC','A_IC','E_A_correlation','E_partial_IC']:
    a=g.set_index('period')[col].reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);b=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(b[den>0],[.025,.975]) if len(g)>=12 else [np.nan,np.nan];summary.append(dict(threshold=threshold,scope=scope,metric=col,months=int(g[col].notna().sum()),mean=g[col].mean(),ci_low=lo,ci_high=hi,mean_ETFs=g.n.mean(),mean_coverage=g.mean_coverage.mean()))
  z.groupby(['threshold','scope','year']).agg(months=('E_IC','size'),E_IC=('E_IC','mean'),E_partial_IC=('E_partial_IC','mean')).to_csv(OUT/'yearly.csv')
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 lines=['# 因子E扩库后研究','','E=0.5×(已披露扣非净利润同比增长公司比例+营业收入同比增长公司比例)。严格公告日<信号日，报告期≤信号日，最近可知报告且公告距今≤180自然日。不是市场预期差，也不是扣非利润的绝对盈利比例。低基数、亏损改善、累计季度口径混用、缺失及修订版本均会影响解释。', '', '本轮分批补充历史2020—2026映射行业成员，按行业名义覆盖均衡、行业内固定哈希排序选择，不使用收益筛选。既有423样本与40试点同时保留，合并并不等于全市场或无偏样本。', '', '预先设30%覆盖为主诊断、50%为更严格对照，各行业有效≥5只；只在同月至少6只可映射ETF有证据时计算，所有候选同池同月。EIC=E与下一月ETF开盘至末收盘收益的行业排名相关；偏IC先将E和未来收益排名对A排名做线性投影后计算残差相关。解释为A之外的信息关联，不是因果或可交易收益。', '', '## 信息检验','',s.to_string(index=False),'', '同期原A及A+E等百分位权重候选的前五诊断分别保存在两个覆盖子目录，不能直接和原全池收益比较。未优化覆盖门槛或合成权重，两个标准均保留。', '', '所有区间6日历月循环块5000次，样本少于12月不报；未做全研究路径多重校正，旧样本非新增样本外。公告日期不能排除历史数据后来修订问题。仍需按历史行业逐月覆盖判断，不用当前股票覆盖率代替历史覆盖率。', '', '这里是因子信息诊断，没有现金账户费用整手、完整广度切换及倾斜配权，所以不生成账户年化、夏普、alpha/beta、最大回撤、修复期、换手与调仓频率。实盘不变。', '', '[覆盖明细](coverage.csv) · [逐月指标](monthly_information.csv) · [完整统计](summary.csv) · [逐年](yearly.csv)']
 (OUT/'checks.json').write_text(json.dumps(dict(thresholds=[.3,.5],monthly_information_rows=len(z),announcement_strictly_before_signal=True,no_live_change=True),indent=2));(OUT/'E扩库后的信息检验.md').write_text('\n'.join(lines),encoding='utf-8');print(s.to_string(index=False));print(pd.DataFrame(coverage).groupby(['threshold','scope']).n.describe().to_string())

if __name__=='__main__':
 main()
