"""Actual-account return-source attribution using explicitly limited style proxies."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research_weekly_stocks import load
from research_etf_extended_history import ROOT,DATA
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_return_sources_results'
STOCK=ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8'
ACCOUNT=ROOT/'research/results/research_etf_A04_day_night_results/accounts_continuous_10000'
COLS=['market','spread','Size','Momentum','Liquidity','EarningsYield','Volatility']
LABELS={'market':'市场超额收益','spread':'500−300混合价差','Size':'大市值−小市值',
        'Momentum':'长期强势−弱势','Liquidity':'高换手−低换手','EarningsYield':'高盈利收益率−低盈利收益率',
        'Volatility':'高波动−低波动','rf':'无风险基准项','unexplained':'完整数据日未解释项（加回费用）',
        'missing':'缺因子日未解释项','fees':'实际交易费用'}
if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:
 plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False


def build_volatility():
 data,dates,_=load()
 ret=data['adj_close'].pct_change(fill_method=None)
 vol=ret.rolling(20,min_periods=20).std()
 mom=data['adj_close'].shift(20)/data['adj_close'].shift(252)-1
 turn=data['turn'].rolling(20,min_periods=20).mean()
 caps=pd.read_parquet(ROOT/'data/monthly_stock_size/monthly_size.parquet')
 ind=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet').set_index(['date','code']).industry
 pe=pd.read_parquet(ROOT/'data/daily_basic.parquet').pivot(index='date',columns='code',values='pe_ttm')
 frames=[];audit=[]
 for signal,g in caps.groupby('signal'):
  t=pd.Timestamp(signal)
  if t not in dates:continue
  g=g.set_index('code').copy()
  g['industry']=ind.reindex(pd.MultiIndex.from_arrays([[t]*len(g),g.index])).to_numpy()
  g['Size']=np.log(g.total_mv.where(g.total_mv.gt(0)))
  g['Momentum']=mom.loc[t].reindex(g.index)
  g['Liquidity']=np.log(turn.loc[t].where(lambda x:x>0)).reindex(g.index)
  g['EarningsYield']=(1/pe.loc[t].where(pe.loc[t].ne(0))).reindex(g.index)
  g['Volatility']=vol.loc[t].reindex(g.index)
  g=g.replace([np.inf,-np.inf],np.nan).dropna(subset=['industry','Size','Momentum','Liquidity','EarningsYield','Volatility'])
  g=g[g.groupby('industry').Size.transform('size').ge(8)]
  days=dates[dates.to_period('M')==t.to_period('M')+1]
  if g.empty or not len(days):continue
  rr=ret.loc[days,g.index];pieces=[]
  for _,group in g.groupby('industry'):
   order=group.sort_values(['Volatility','code']);n=len(order)//3
   high,low=order.index[-n:],order.index[:n]
   hi=rr[high].mean(axis=1).where(rr[high].notna().mean(axis=1).ge(.8))
   lo=rr[low].mean(axis=1).where(rr[low].notna().mean(axis=1).ge(.8))
   pieces.append(hi-lo)
  block=pd.concat(pieces,axis=1)
  frames.append(block.mean(axis=1).where(block.notna().mean(axis=1).ge(.8)).rename('Volatility'))
  audit.append(dict(signal=t,first=days[0],last=days[-1],stocks=len(g),industries=g.industry.nunique()))
 result=pd.concat(frames).sort_index()
 assert result.index.is_unique
 result.to_frame().to_parquet(OUT/'volatility_factor.parquet')
 pd.DataFrame(audit).to_csv(OUT/'volatility_universe_audit.csv',index=False)
 return result


def regression(g,cols):
 return sm.OLS(g.strategy-g.rf,sm.add_constant(g[cols],has_constant='add')).fit(cov_type='HAC',cov_kwds={'maxlags':5})


def main():
 OUT.mkdir(exist_ok=True)
 volatility=build_volatility()
 styles=pd.read_parquet(STOCK/'factor_returns.parquet').join(volatility)
 raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
 px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 returns=px.pct_change(fill_method=None)
 history=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/monthly.parquet').query("rule=='original'").sort_values('entry')
 h=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/holdings.parquet').query("rule=='original'")
 ledger=pd.read_parquet(ACCOUNT/'daily_nav.parquet').query("rule=='original'").set_index('date').sort_index()
 trades=pd.read_parquet(ACCOUNT/'trades.parquet').query("rule=='original'")
 nav=ledger.value
 prior=nav.shift().fillna(10000)
 account_returns=nav/prior-1
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
 known=pd.merge_asof(pd.DataFrame({'date':nav.index}),rates,on='date',direction='backward',
                     allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 rf=(1+known.shift()/100)**(1/252)-1
 d=pd.DataFrame({'strategy':account_returns,'rf':rf,'market':returns['510300.SH']-rf,
                 'spread':returns['510500.SH']-returns['510300.SH']}).reindex(nav.index).join(styles)
 d['branch']=''
 for row in history.itertuples():
  d.loc[(d.index>row.entry)&(d.index<=row.exit),'branch']='普涨追强' if row.breadth>=.7 else '低波防守'
 d.loc[d.index[0],'branch']='普涨追强' if history.iloc[0].breadth>=.7 else '低波防守'
 assert d.branch.ne('').all()
 fees=trades.groupby('date').fee.sum().reindex(d.index,fill_value=0)
 d['value']=nav;d['prior']=prior;d['fee']=fees
 d.to_parquet(OUT/'account_and_factor_panel.parquet')
 # Regression samples are identical within each model comparison.
 complete=d.dropna(subset=['strategy','rf',*COLS])
 models={'market':['market'],'old_two':['market','spread'],'stock_four':['market','Size','Momentum','Liquidity','EarningsYield'],
         'all_six':COLS[:-1],'all_seven':COLS,'stock_five':['market','Size','Momentum','Liquidity','EarningsYield','Volatility']}
 rows=[];fits={}
 for label,g in [('all',complete),*[(name,g) for name,g in complete.groupby('branch')],
                 *[(str(y),g) for y,g in complete.groupby(complete.index.year)]]:
  for model,cols in models.items():
   fit=regression(g,cols)
   fits[(label,model)]=fit
   for term in fit.params.index:
    ci=fit.conf_int().loc[term]
    rows.append(dict(sample=label,model=model,term=term,beta=fit.params[term],t=fit.tvalues[term],
                     low=ci.iloc[0],high=ci.iloc[1],r2=fit.rsquared,n=len(g),start=g.index.min(),end=g.index.max()))
 results=pd.DataFrame(rows)
 results.to_csv(OUT/'factor_regressions.csv',index=False)
 complete[COLS].corr().to_csv(OUT/'factor_correlations.csv')
 # Dynamic attribution uses branch-specific, ex-post coefficients; it is not a forecast.
 amounts=[];contributions=[]
 for model,cols,end in [('old_full',['market','spread'],d.index.max()),
                        ('all_seven',COLS,complete.index.max()),
                        ('stock_five',models['stock_five'],complete.index.max())]:
  block=d.loc[:end].copy()
  valid=block[cols+['rf']].notna().all(axis=1)
  valid.iloc[0]=False
  model_fits={}
  for branch,g in block[valid].groupby('branch'):
   model_fits[branch]=regression(g,cols)
  components=pd.DataFrame(0.,index=block.index,columns=['rf',*cols,'unexplained','missing','fees'])
  components.rf=block.rf.fillna(0)*block.prior
  components.fees=-block.fee
  for branch,fit in model_fits.items():
   days=block.index[valid&block.branch.eq(branch)]
   for col in cols:components.loc[days,col]=block.loc[days,col]*fit.params[col]*block.loc[days,'prior']
  explained=components[['rf',*cols,'fees']].sum(axis=1)
  actual=block.strategy*block.prior
  components.loc[valid,'unexplained']=actual[valid]-explained[valid]
  components.loc[~valid,'missing']=actual[~valid]-explained[~valid]
  assert np.allclose(components.sum(axis=1),actual,atol=1e-8)
  assert np.isclose(components.to_numpy().sum(),block.value.iloc[-1]-10000)
  for scope,g in [('all',components),*[(name,components.loc[block.branch.eq(name)]) for name in block.branch.unique()]]:
   for col,value in g.sum().items():
    amounts.append(dict(model=model,sample=scope,term=col,cny=value,initial_capital_contribution=value/10000,
                        start=block.index.min(),end=end,observations=len(g),total_return=block.value.iloc[-1]/10000-1))
  contributions.append(components.assign(model=model,branch=block.branch))
 pd.DataFrame(amounts).to_csv(OUT/'linked_return_contributions.csv',index=False)
 pd.concat(contributions).to_parquet(OUT/'daily_linked_contributions.parquet')
 # Reconstruct stock positions to attribute actual net P&L by ETF, without style assumptions.
 price= pd.read_parquet(DATA/'daily.parquet',columns=['date','ts_code','close']).pivot(index='date',columns='ts_code',values='close').sort_index()
 div=pd.read_parquet(ROOT/'research/results/research_etf_A04_day_night_results/dividends.parquet')
 div=div.dropna(subset=['ex_date','record_date','pay_date','div_cash'])[['ts_code','ex_date','div_cash']].drop_duplicates()
 assert not div.duplicated(['ts_code','ex_date']).any()
 div=div.set_index(['ts_code','ex_date']).div_cash
 position={};pending={};previous_values={};pnl_rows=[]
 for date,value in nav.items():
  # Include dividend receivables on ex-date, then replace them with cash on payment.
  for code,n in position.items():
   key=(code,date.strftime('%Y%m%d'))
   if key in div.index:pending[code]=pending.get(code,0)+n*float(div.loc[key])
  daily=trades[trades.date.eq(date)]
  cashflow={}
  for t in daily.itertuples():
   code=t.code;cashflow.setdefault(code,0.)
   if t.event=='trade':
    position[code]=position.get(code,0)+t.signed_shares
    cashflow[code]+=-t.signed_shares*t.price_or_action_cash-t.fee-t.stamp_duty
   elif t.event=='split_ratio':position[code]=position.get(code,0)*t.price_or_action_cash
   elif t.event=='dividend_cash':
    cashflow[code]+=t.price_or_action_cash
    pending[code]=pending.get(code,0)-t.price_or_action_cash
  codes=set(position)|set(previous_values)|set(cashflow)|set(pending)
  values={}
  for code in codes:
   mark=price.loc[:date,code].ffill().iloc[-1] if position.get(code,0) else 0.
   values[code]=position.get(code,0)*mark+pending.get(code,0)
   pnl=values[code]-previous_values.get(code,0)+cashflow.get(code,0)
   if abs(pnl)>1e-10:pnl_rows.append(dict(date=date,code=code,branch=d.at[date,'branch'],pnl=pnl))
  position={code:n for code,n in position.items() if n}
  pending={code:v for code,v in pending.items() if abs(v)>1e-8}
  previous_values={code:v for code,v in values.items() if v}
 pnl=pd.DataFrame(pnl_rows)
 assert np.isclose(pnl.pnl.sum(),nav.iloc[-1]-10000), 'Dividend receivable or corporate-action mismatch'
 actual_change=nav-nav.shift().fillna(10000)
 assert np.allclose(pnl.groupby('date').pnl.sum().reindex(nav.index,fill_value=0),actual_change,atol=1e-7)
 metadata=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 pnl['category']=pnl.code.map(metadata.category_proxy)
 pnl.to_parquet(OUT/'actual_etf_pnl.parquet',index=False)
 sectors=pnl.groupby('category').pnl.sum().sort_values(ascending=False)
 sectors.to_csv(OUT/'actual_sector_pnl.csv')
 sector_branch=pnl.groupby(['branch','category']).pnl.sum().unstack('branch').fillna(0)
 sector_branch.to_csv(OUT/'sector_branch_pnl.csv')
 # Ex-ante target exposure from the existing rolling ETF style fits, never future returns.
 est=pd.read_parquet(STOCK/'etf_style_exposures.parquet')
 merged=h.merge(est,on=['entry','code'],how='left',validate='one_to_one')
 coverage=merged.groupby('entry').apply(lambda g:g.loc[g.beta_Size.notna(),'weight'].sum(),include_groups=False)
 assert coverage.ge(1-1e-10).all(), 'Do not silently renormalize uncovered holdings'
 exposure_cols=['beta_market','beta_spread','beta_Size','beta_Momentum','beta_Liquidity','beta_EarningsYield']
 exp=pd.DataFrame({col:(merged[col]*merged.weight).groupby(merged.entry).sum() for col in exposure_cols})
 exp=exp.join(history.set_index('entry').breadth).assign(branch=lambda g:np.where(g.breadth.ge(.7),'普涨追强','低波防守'))
 exp.to_csv(OUT/'ex_ante_style_exposures.csv')
 exp_summary=exp.groupby('branch')[exposure_cols].mean()
 exp_summary.to_csv(OUT/'ex_ante_style_summary.csv')
 # A score is not the whole portfolio: compare characteristics across the full eligible section.
 feature=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 cross=est.merge(feature[['entry','code','vol20','amount20']],on=['entry','code'],validate='one_to_one')
 corr=[]
 for entry,g in cross.groupby('entry'):
  for col in ['beta_Size','beta_Momentum','beta_Liquidity','beta_EarningsYield','vol20','amount20']:
   corr.append(dict(entry=entry,breadth=g.breadth.iloc[0],feature=col,
                    rank_corr=g.original.corr(g[col],method='spearman')))
 pd.DataFrame(corr).to_csv(OUT/'A_style_rank_correlations.csv',index=False)
 # Charts keep money attribution separate from regression exposure.
 fig,axes=plt.subplots(2,2,figsize=(15,10))
 for branch,g in exp.groupby('branch'):
  axes[0,0].scatter(g.index,g.beta_Momentum,label=branch,s=15)
 axes[0,0].set_title('目标持仓：长期动量代理暴露随分支变化');axes[0,0].axhline(0,color='gray',linewidth=.7);axes[0,0].legend()
 coefficients=results.query("sample=='all' and model=='all_seven' and term!='const'").set_index('term').reindex(COLS)
 yy=np.arange(len(COLS))
 axes[0,1].errorbar(coefficients.beta,yy,xerr=np.vstack([coefficients.beta-coefficients.low,coefficients.high-coefficients.beta]),fmt='o',capsize=3)
 axes[0,1].set_yticks(yy,[LABELS[k] for k in COLS],fontsize=8);axes[0,1].invert_yaxis();axes[0,1].axvline(0,color='gray',linewidth=.7)
 axes[0,1].set_title('2020-01至2026-09：净收益风格回归及95%区间')
 a=pd.DataFrame(amounts).query("model=='all_seven' and sample=='all'").set_index('term').initial_capital_contribution*100
 axes[1,0].barh([LABELS[k] for k in a.index],a.to_numpy());axes[1,0].invert_yaxis();axes[1,0].set_xlabel('对初始本金收益的贡献（百分点）')
 axes[1,0].set_title('至2026-09分状态归因；未解释项不能称为纯alpha')
 names={'telecom':'通信','oil_gas':'油气','metals':'有色金属','bank':'银行','chemicals':'化工',
        'consumer':'消费','defense':'国防军工','environment':'环保','healthcare':'医疗医药','electronics':'电子'}
 sectors.head(10).rename(index=names).sort_values().plot.barh(ax=axes[1,1])
 axes[1,1].set_title('至2026-11-02实际净损益：前十行业');axes[1,1].set_xlabel('元；初始1万元');axes[1,1].set_ylabel('')
 for ax in axes.flat:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'attribution.png',dpi=160);plt.close(fig)
 print('COMMON',complete.index.min(),complete.index.max(),len(complete), 'TOTAL NAV',nav.iloc[-1])
 print('COEFFICIENTS',results.query("sample=='all' and model=='all_seven'").round(5).to_string(index=False))
 print('STATE FITS',results.query("sample!='all' and model=='all_seven'").head(16).round(4).to_string(index=False))
 print('EX ANTE',exp_summary.round(4).to_string())
 print('ATTRIBUTION',pd.DataFrame(amounts).query("sample=='all'").round(4).to_string(index=False))
 print('SECTORS',sectors.round(2).to_string())


if __name__=='__main__':main()
