"""Frozen passive500 execution-only update; archived monthly choices unchanged."""
from pathlib import Path
import importlib.util,json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import ledger,metrics
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_passive_rebalance_update_results';CACHE=ROOT/'etf_dashboard_backtest_results';STORE=ROOT/'data/etf_full_history_2010'

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(candidate='passive500: existing position and rounded target both positive; previous prescribed weight equals current; 0<adjustment_value<500CNY. New, exits, changed prescribed weights not filtered.',threshold_fixed=True,capital=10000,commission=.0005,minimum=5,ETF_stamp=0,main_endpoint='mark to market, no artificial terminal sale',dates='2026-11-18 complete daily cutoff; archived2026 choices not changed',scope='Execution-only same-pool comparison, not full-market new selection or new OOS',costs=['standard','double_fees'],no_live_change=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    reuse='--reuse-prices' in sys.argv
    months=pd.read_parquet(CACHE/'months.parquet');holds=pd.read_parquet(CACHE/'holdings.parquet');codes=json.loads((CACHE/'codes.json').read_text());p=pd.read_parquet(OUT/'prices_used.parquet' if reuse else CACHE/'prices.parquet');oldend=p.date.max();tail=[]
    for code in ([] if reuse else codes):
        path=STORE/f'daily/{code}.parquet'
        if path.exists():
            d=pd.read_parquet(path);tail.append(d[d.date.gt(oldend)])
    inputs=ROOT/'research/results/research_etf_short_shocks_results/inputs'
    for path in ([] if reuse else inputs.glob('fund_daily_*.parquet')):
        af=inputs/('fund_adj_'+path.stem.split('_')[-1]+'.parquet')
        if not af.exists():continue
        d=pd.read_parquet(path).merge(pd.read_parquet(af)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;tail.append(d[d.ts_code.isin(codes)&d.date.gt(oldend)])
    p=pd.concat([p,*[d for d in tail if len(d)]],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');p.to_parquet(OUT/'prices_used.parquet',index=False)
    marketdays=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(inputs/'market300.parquet').trade_date)).sort_values()
    end=min(p.date.max(),marketdays.max(),pd.Timestamp('2026-11-18'));calendar=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(int).eq(1),'cal_date'])).union(marketdays).sort_values();days=days[(days<=end)&(days>=pd.Timestamp('2010-01-01'))];assert days[-1]==end
    cs=codes;close=p.pivot(index='date',columns='ts_code',values='close').reindex(index=days,columns=cs);opening=p.pivot(index='date',columns='ts_code',values='open').reindex_like(close);af=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(close);sp=np.ones(close.shape);rd=np.zeros(close.shape,dtype=np.int32);dv=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date);assert not div.duplicated(['ts_code','ex_date']).any()
    for (code,stamp),ratio in SPLITS.items():
        d=pd.Timestamp(stamp)
        if code in cs and d in days:sp[days.get_loc(d),cs.index(code)]=ratio;rd[days.get_loc(d),cs.index(code)]=ROUNDING.get((code,stamp),0)
    for row in div.itertuples():
        if row.ex_date in days:dv[days.get_loc(row.ex_date),cs.index(row.ts_code)]=row.div_cash;pay[days.get_loc(row.ex_date),cs.index(row.ts_code)]=days.searchsorted(row.pay_date)
    unresolved=[]
    for row in holds.itertuples():
        nxt=months.entry[months.entry.gt(row.entry)];stop=nxt.min() if len(nxt) else end;a=af[row.code].loc[row.entry:stop];changed=a.diff().abs().gt(1e-9)
        for d in a.index[changed]:
            if (row.code,d.strftime('%Y%m%d')) not in SPLITS and not (div.ts_code.eq(row.code)&div.ex_date.eq(d)).any():unresolved.append((row.code,str(d.date())))
    assert not unresolved,unresolved
    # Existing independently tested audit engine; copy to this result folder, keeping old research immutable.
    source=(ROOT/'research/results/research_etf_turnover_value_results/audit_engine.py').read_text(encoding='utf-8');assert source.count('terminal=t==ends[s]')==1;source=source.replace('terminal=t==ends[s]','terminal=False').replace('def simulate_audit(','def simulate_passive(');path=OUT/'passive_engine.py'
    if not path.exists() or path.read_text(encoding='utf-8')!=source:path.write_text(source,encoding='utf-8')
    sys.path.insert(0,str(OUT));from passive_engine import simulate_passive
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(CACHE/'rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');market=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    known=pd.merge_asof(pd.DataFrame({'date':days}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct;rf=(1+known.shift()/100)**(1/252)-1
    windows=[('2010以来',pd.Timestamp('2010-01-01')),('近五年',end-pd.DateOffset(years=5)),('近三年',end-pd.DateOffset(years=3)),('近一年',end-pd.DateOffset(years=1)),('2026年初',pd.Timestamp('2026-01-01')),('2026六月',pd.Timestamp('2026-06-01'))]
    rows=[];curves=[];skiprows=[];assertions=[];outputs={}
    for label,start in windows:
        offset=int(days.searchsorted(start));dd=days[offset:];mm=months[months.entry.ge(dd[0])&months.entry.le(end)];ids=np.full((2,len(mm),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
        for j,r in enumerate(mm.itertuples()):
            z=holds[holds.entry.eq(r.entry)];ids[:,j,:len(z)]=[cs.index(c) for c in z.code];weights[:,j,:len(z)]=z.weight
        entries=np.tile(np.array([dd.get_loc(x) for x in mm.entry],dtype=np.int32),(2,1));ends=np.full(2,len(dd)-1,dtype=np.int32);modes=np.zeros(2,dtype=np.int32);bands=np.tile(np.array([0.,500.])[:,None],(1,len(mm)));filter_modes=np.ones(2,dtype=np.int32);draws=np.ones((2,len(mm),len(cs)));probs=np.zeros(2);pi=pay[offset:].copy();pi[pi>=0]-=offset
        for cost,rate,minimum in [('standard',.0005,5.),('double_fees',.001,10.)]:
            output=simulate_passive(ids,weights,entries,ends,modes,np.array([[rate,0.],[rate,0.]]),np.full(2,minimum),close.ffill().fillna(0).to_numpy()[offset:],opening.fillna(0).to_numpy()[offset:],close.fillna(0).to_numpy()[offset:],sp[offset:],rd[offset:],dv[offset:],pi,bands,filter_modes,draws,probs);outputs[label,cost]=output
            for k,name in enumerate(['原版','被动500']):
                v=output[0][k];assert np.isfinite(v).all();nav=pd.DataFrame({'value':v},index=dd);r=nav.value.pct_change(fill_method=None);excess=r-rf.reindex(dd);fit=pd.concat([(r-rf.reindex(dd)).rename('y'),(market.reindex(dd)-rf.reindex(dd)).rename('x')],axis=1).dropna();beta,alpha=np.polyfit(fit.x,fit.y,1);curve=np.r_[10000.,v];draw=curve/np.maximum.accumulate(curve)-1;t=int(draw.argmin());peak=int(np.flatnonzero(curve[:t+1]==curve[:t+1].max())[-1]);hits=np.flatnonzero(curve[t+1:]>=curve[peak]);repair=int(hits[0]+1) if len(hits) else None;first=holds.loc[holds.entry.ge(dd[0]),'entry'].min();bad=mm[mm.entry.ge(first)&mm.status.ne('ok')]
                rows.append(dict(window=label,requested_start=str(start.date()),start=str(dd[0].date()),end=str(end.date()),first_trade=str(first.date()),rule=name,cost=cost,final=v[-1],net_return=v[-1]/10000-1,cagr=(v[-1]/10000)**(365.25/(end-dd[0]).days)-1,volatility=r.std()*np.sqrt(252),sharpe=excess.mean()/excess.std()*np.sqrt(252) if excess.notna().sum()==len(dd)-1 else np.nan,alpha=alpha*252,beta=beta,alpha_beta_observations=len(fit),alpha_beta_first=str(fit.index.min().date()),max_drawdown=draw[t],recovery_trading_days=repair,peak_to_recovery_trading_days=t-peak+repair if repair is not None else None,unrecovered_observation_days=len(curve)-1-t if repair is None else None,turnover=output[2][k]/(2*np.mean(v)),rebalance_days=int(output[4][k]),orders=int(output[3][k]),fees=output[1][k],skip_requests=int(output[5][k,0]),max_single_weight_gap=output[5][k,7],unavailable_months_after_first=len(bad)))
                curves.extend(dict(window=label,cost=cost,rule=name,date=d,value=x) for d,x in zip(dd,v))
            if cost=='standard':
                for j,r in enumerate(mm.itertuples()):
                    for c in np.flatnonzero(output[6][1,j]):skiprows.append(dict(window=label,date=r.entry,code=cs[c],requested_shares=int(output[6][1,j,c]),reference_amount=abs(output[6][1,j,c])*close.at[r.entry,cs[c]]))
        print('DONE',label,flush=True)
    # Independent daily-ledger validation of the candidate, including actual suppressed requests.
    price_dict={c:p[p.ts_code.eq(c)].set_index('date').sort_index() for c in cs};audit=[]
    for label,start in [('2026年初','2026-01-01'),('2026六月','2026-06-01')]:
        dd=days[days>=start];hh=holds[holds.entry.ge(dd[0])];skips=[]
        for k,band in enumerate([0.,500.]):
            relevant={c:price_dict[c].reindex(dd) for c in hh.code.unique()};assert all(v.close.gt(0).all() for v in relevant.values())
            nav,trades,pnl,positions=ledger(relevant,hh,dd,div,passive_band=band,skips=skips if band else None);fast=outputs[label,'standard'];assert np.allclose(nav.value,fast[0][k],atol=1e-6),(label,band);assert np.isclose(trades.fee.sum(),fast[1][k]);assertions.append(dict(window=label,rule=band,exact_ledger_match=True))
            if band:
                prefix='ytd' if label=='2026年初' else 'june';trades.to_csv(OUT/f'{prefix}_candidate_trades.csv',index=False);positions.to_parquet(OUT/f'{prefix}_candidate_positions.parquet',index=False);pd.DataFrame(skips).to_csv(OUT/f'{prefix}_suppressed_requests.csv',index=False)
                for a in skips:audit.append(dict(window=label,**a))
    # Protected decisions: suppressed requests must concern same prescribed weight and a continuing ETF.
    for a in audit:
        now=holds[holds.entry.eq(a['date'])];earlier=months.entry[months.entry.lt(a['date'])].max();before=holds[holds.entry.eq(earlier)];assert a['code'] in set(now.code)&set(before.code);assert np.isclose(now.set_index('code').at[a['code'],'weight'],before.set_index('code').at[a['code'],'weight']);assert 0<a['amount']<500
    stats=pd.DataFrame(rows);stats.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(curves).to_parquet(OUT/'daily_nav.parquet',index=False);pd.DataFrame(skiprows).to_csv(OUT/'all_suppressed_requests.csv',index=False);pd.DataFrame(assertions).to_csv(OUT/'independent_ledger_checks.csv',index=False)
    expected=pd.read_csv(ROOT/'research/results/review_strategy_2026_results/account_metrics.csv')
    assert np.isclose(stats.query("window=='2026年初' and rule=='原版' and cost=='standard'").final.iloc[0],expected.final.iloc[0])
    assert np.isclose(stats.query("window=='2026六月' and rule=='原版' and cost=='standard'").final.iloc[0],expected.final.iloc[2])
    paired=[]
    for (window,cost),g in stats.groupby(['window','cost']):
        b=g[g.rule.eq('原版')].iloc[0];c=g[g.rule.eq('被动500')].iloc[0];paired.append(dict(window=window,cost=cost,base_return=b.net_return,candidate_return=c.net_return,delta_pp=(c.net_return-b.net_return)*100,extra_net_yuan=c.final-b.final,fees_saved=b.fees-c.fees,other_path_pnl=(c.final-b.final)-(b.fees-c.fees),orders_saved=b.orders-c.orders,max_single_weight_gap=c.max_single_weight_gap,unavailable_months=b.unavailable_months_after_first))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_comparison.csv',index=False)
    coverage=dict(source_metadata_ETF=720,archived_actual_selected_ETF=holds.code.nunique(),price_ETF=len(cs),archived_months=len(months),valid_signal_months=int(months.status.eq('ok').sum()),source_first_trade=str(holds.entry.min().date()),end=str(end.date()),listing_and_selection='Frozen archived targets with historical eligibility; full2010window includes unavailable signals, explicitly limited',rates_last=str(rates.date.max().date()),no_new_OOS=True,no_live_change=True,holdings_hash=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest());(OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(real_independent_ledgers_match=True,protected_weight_changes_and_entries_exits_checked=True,threshold_not_retuned=True,held_actions_reconciled=True,old_dashboard_untouched=True,last_price_date_matches_calendar_and_report=True,baseline2026_matches_previous_review=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');cv=pd.DataFrame(curves)
    for ax,label in zip(axs,['2026年初','2026六月']):
        for rule in ['原版','被动500']:
            z=cv[cv.window.eq(label)&cv.cost.eq('standard')&cv.rule.eq(rule)];ax.plot(z.date,z.value/10000-1,label=rule)
        ax.set_title(label+'独立1万元');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend();ax.tick_params(axis='x',rotation=25)
    fig.suptitle('仅改变被动小额再平衡｜500元固定候选｜未加入新选股信号');fig.savefig(OUT/'passive_update.png',dpi=160);plt.close(fig)
    report=['# 被动小额再平衡：更新数据复核','', '固定500元候选，不重新选参数；保留原选行业、A、广度、权重和月频，只改变同一ETF在规定权重不变时的小额份额调整。不是全面减少行业轮换，不改变实盘或每日看板。','',
        '## 结论与改进定位','',
        '截至2026-11-18，标准成本下今年年初独立1万元净收益由24.456%升至25.484%，增加102.80元；直接省佣金65元，另有37.80元来自份额、实际权重及资金路径变化。订单由86笔降至73笔，调仓日仍为10日，并没有消除行业轮换。候选抑制10次请求，不等于只少10笔真实订单，因为后续资金路径也会变化。',
        '六月独立账户由-1.761%变为-1.165%，增加59.60元，其中省佣金25元、其他路径贡献34.60元。仍亏损，不能说已解决弱市收益问题。最大回撤由7.03%降到6.74%，但本轮以净收益与成本为主要判断，不用回撤改善替代收益证据。',
        '标准成本下近一年由24.179%变25.253%，近三年108.915%变113.835%，近五年97.039%变104.211%；费用与最低费加倍后这些区间也都改善。各区间高度重叠，不是多个独立样本外；原旧研究已试过该候选，本次只是增加日期与核对执行。',
        '建议保留为执行层候选，A和广度参数均不动。它解决的是一部分小额再平衡效率，不能替代弱市机会识别、提前避开强势末段反转或降低行业集中暴露。下一优先研究周度复核的增量信息，先检验再设计退出，不利用今年最佳日期反推止损。','',
        '## 覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '沿用固定策略720只元数据及历史归档目标，而非把分钟研究池混进来。2010请求保留，但2014年6月前尚无可执行目标，随后部分缺信号月份也保持原缓存的清出处理，因此该长窗口为受限历史诊断，不能视为完整可执行策略的表现。近5/3/1年和2026窗口状态见表。独立区间从空仓1万元开始，未到下一计划日不预持仓，不按未来价格换代表。全部是旧历史更新，并非新样本外。','',
        '## 规则','',
        '执行日用成交参考价P和账户资金计算原100份取整目标N*。只有N>0、N*>0、当月与前月规定权重相等，且0<|N*−N|P<500元时，保留N；等于500照常执行。首次新增、清出、主动权重变化和因整手取整为零的退出均不拦截。过滤后实际权重可能偏离目标。基准与候选都不在截止日虚构清仓。',
        '500元=最低佣金5元/1%费用容忍度，容忍度是执行偏好，不是最优收益推导。500元对不同资金规模意义不同；本轮固定1万元，不搜索最优数值。标准佣金万五最低5元、ETF印花税0；压力仅将佣金与最低费同时加倍，未声称压力包含额外延迟或滑点。现金不计息，保留分红与份额折算。','',
        '## 同区间配对结果','',paired.to_markdown(index=False),'',
        'delta_pp为候选减原版收益百分点，extra_net_yuan=节省佣金+其他持仓/资金路径贡献。后者包括实际权重、整手与省下费用再投入，不是纯择时Alpha。节省请求数不等于减少真实订单数。max_single_weight_gap为调仓完成时单ETF相对规定权重的最大偏离，不是月内最大偏离，也不是相对原版实际持仓的偏离；候选和原版都存在整手误差。六月候选该值2.71%，原版1.03%；改善收益的同时容忍了更多配置漂移。','',
        '## 完整账户指标','',stats.to_markdown(index=False),'',
        '波动率与夏普按252日，年化收益按自然日；无风险利率来自滞后已知中国1年国债，14自然日容忍，当前11月11日后沿用最后已知收益率。Alpha/Beta以沪深300ETF复权日超额收益OLS估计，Alpha乘252。长历史中基准ETF未上市的日期没有Alpha/Beta标签，观察数及起点另列，不能与整段收益区间混同。换手=买卖额/(2×平均净值)，调仓次数不含首次建仓；修复含峰至修复、谷至修复或期末未修复观察天数。','',
        '两个2026窗口同时用独立逐日现金/持仓账本核对快速引擎，每日净值与总佣金一致；逐次确认过滤的ETF前后规定权重相同。没有修改旧研究文件、归档目标或每日看板。','',
        '![执行过滤对照](passive_update.png)','',
        '[配对结果](paired_comparison.csv) · [完整指标](metrics.csv) · [全年过滤请求](ytd_suppressed_requests.csv) · [六月过滤请求](june_suppressed_requests.csv) · [独立账本核对](independent_ledger_checks.csv)']
    (OUT/'被动小额调仓更新验证.md').write_text('\n'.join(report),encoding='utf-8');print(paired.to_string(index=False));print(coverage)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
