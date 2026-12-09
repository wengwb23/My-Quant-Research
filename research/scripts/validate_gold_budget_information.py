"""Causal gold-average control, fixed-half reference and two-capital cash accounts."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';DUAL=ROOT/'research/results/research_dual_capital_strategy_audit_results';REF=ROOT/'research/results/research_gold_budget_reference_results';PREV=ROOT/'research/results/compare_live_rule_gold_defense_results';OUT=ROOT/'research/results/validate_gold_budget_information_results';END=pd.Timestamp('2026-11-13')
BASE='黄金现金基线';DYN='动态黄金预算';AVG='此前黄金均仓';HALF='黄金固定半仓';PURE='黄金独立模块';LIVE='实盘归档池';FULL='全目录动态池';MODELS=[BASE,DYN,AVG,HALF];CAPITALS=[10000,100000]

class CashContext:
    def __init__(self,codes):
        raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
        self.by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')};self.F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');self.days=self.F.index[self.F.index<=END]
        self.rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(self.days);close=self.rc.ffill().fillna(0.);self.lookup={c:{(d,'close'):v for d,v in zip(self.days,close[c].to_numpy())} for c in codes}
        div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);self.div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
        for c in ['ex_date','pay_date']:self.div[c]=pd.to_datetime(self.div[c])
        self.div=self.div[~(self.div.ts_code.eq('512390.SH')&self.div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(self.div.div_cash,.1))]
        assert not self.div.duplicated(['ts_code','ex_date']).any()
        for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
        self.rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');source=(EXT/'account_engine.py').read_text(encoding='utf-8');self.engines={}
        assert source.count('cash=10000.')==1 and source.count('lastvalue=10000.')==1
        for capital in CAPITALS:
            text=source.replace('cash=10000.',f'cash={capital}.').replace('lastvalue=10000.',f'lastvalue={capital}.');doubled=text.replace('max(5.,','max(10.,').replace('*.0005','*.001')
            anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])";assert doubled.count(anchor)==1
            adverse=doubled.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace("daily[c]-=fee;trades.append","daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
            for fee,s in [('标准费用',text),('双倍费用',doubled),('双费_延迟一日_双边15bp',adverse)]:
                engine=types.ModuleType(f'info_{capital}_{fee}');exec(compile(s,fee+'.py','exec'),engine.__dict__);self.engines[capital,fee]=engine

    def run(self,g,start,stop,capital,fee,label):
        days=self.days[(self.days>=pd.Timestamp(start))&(self.days<=pd.Timestamp(stop))];h=g[g.entry.between(days[0],days[-1])].copy();assert len(h) and h.signal.lt(h.entry).all()
        if fee.startswith('双费_'):
            h['entry']=h.entry.map(dict(zip(self.days[:-1],self.days[1:])));h=h[h.entry.le(days[-1])]
        codes=sorted(h.code.unique());nav,tr,p,pos=self.engines[capital,fee].ledger({c:types.SimpleNamespace(at=self.lookup[c]) for c in codes},h,days,self.div)
        assert np.isclose(p.pnl.sum(),nav.value.iloc[-1]-capital,atol=1e-6)
        if tr.empty:tr=pd.DataFrame(columns=['date','code','shares','price','amount','fee','side','terminal']);tr.date=pd.to_datetime(tr.date);tr.terminal=tr.terminal.astype(bool)
        if len(tr):
            minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate));price=np.array([self.rc.at[d,c] for d,c in zip(tr.date,tr.code)])
            assert np.isfinite(price).all() and all(self.by[c].at[d,'vol']>0 for d,c in zip(tr.date,tr.code))
            if fee.startswith('双费_'):price*=np.where(tr.side.eq('buy'),1.0015,.9985)
            assert np.allclose(tr.price,price)
        if len(pos):assert all(pd.notna(self.rc.at[d,c]) for d,c in zip(pos.date,pos.code))
        v=nav.copy();v.value*=10000/capital;tt=tr.copy()
        for c in ['amount','fee']:tt[c]=pd.to_numeric(tt[c])*10000/capital
        r=metrics(v,tt,self.F.market,self.rates,label);r.update(capital=capital,final=float(nav.value.iloc[-1]),fees=float(tr.fee.sum()),first_signal=str(h.signal.min().date()),first_trade=str(tr.date.min().date()) if len(tr) else None,actual_etfs=tr.code.nunique(),planned_rebalance_dates=h.entry.nunique())
        if nav.value.pct_change().std()<1e-12:r['sharpe']=np.nan;r['sharpe_status']='zero_portfolio_volatility'
        x=np.r_[capital,nav.value];draw=x/np.maximum.accumulate(x)-1;bt=int(draw.argmin());pk=int(np.flatnonzero(x[:bt+1]==x[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk
        if np.isclose(r['max_drawdown'],0):
            for c in ['peak','trough','recovery','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']:r[c]=None
        return r,nav,tr,p

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(date='2026-11-27',cutoff=str(END.date()),models=MODELS,capital=CAPITALS,question='Does current goldriskbudget add information beyond lower goldinvestment?',average='Past qualifiedgoldmonths nominal dynamicbudgets only;exclude current;firstqualifiedgoldmonth budget1;not fullsamplemean,notactualholdingsmean',half='50percent only when original goldtrend entry qualifies;stocks unchanged;not unconditionalhalf gold',fixed='OriginalA,B.7,gold20/60,monthlytiming,universe,representatives,costs unchanged;no500filter',diagnostics='Oldhistory cash cyclicgoldbudget shifts;pairedmonthlynetloggrowth blockbootstrap1/3/6months;not executablefuturestrategy or untouchedOOS',no_live_change=True,no_newOOS=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    original=pd.read_parquet(PREV/'targets.parquet');original=original[original.rule.isin(['黄金现金基线','仅黄金风险限仓'])].copy();original.rule=original.rule.replace({'仅黄金风险限仓':DYN})
    pure=pd.read_parquet(REF/'targets.parquet');pure=pure[pure.pool.eq(PURE)&pure.rule.isin(['黄金现金基线','仅黄金联合风险预算'])].copy();pure.rule=pure.rule.replace({'仅黄金联合风险预算':DYN});original=pd.concat([original,pure],ignore_index=True)
    cat=pd.read_parquet(STORE/'catalog.parquet');gold=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code'])
    controls=[];audit=[]
    for pool,g in original[original.rule.eq(BASE)].groupby('pool'):
        history=[];past_signals=[]
        for entry,z in g.groupby('entry'):
            d=original[original.pool.eq(pool)&original.rule.eq(DYN)&original.entry.eq(entry)];active=z[z.weight.gt(0)];isgold=bool(len(active) and active.code.isin(gold).all());mean=float(np.mean(history)) if history else 1.;c=float(d.weight.sum()/z.weight.sum()) if isgold else None
            if isgold:assert not past_signals or max(past_signals)<z.signal.iloc[0]
            for model,budget in [(AVG,mean),(HALF,.5)]:
                chosen=z.assign(rule=model,weight=z.weight*budget if isgold else z.weight);controls.extend(chosen.to_dict('records'))
                audit.append(dict(pool=pool,entry=entry,signal=z.signal.iloc[0],rule=model,asset='黄金' if isgold else '行业或现金',budget=budget if isgold else np.nan,prior_gold_count=len(history),latest_prior_signal=max(past_signals) if past_signals else pd.NaT,current_dynamic_budget=c))
            if isgold:history.append(c);past_signals.append(z.signal.iloc[0])
    targets=pd.concat([original,pd.DataFrame(controls)],ignore_index=True);targets.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'causal_average_audit.csv',index=False)
    assert targets.signal.lt(targets.entry).all() and targets.groupby(['pool','rule','entry']).weight.sum().le(1+1e-12).all()
    # Reuse exact established BASE/DYN two-capital accounts on five full-strategy pools.
    oldm=pd.read_csv(DUAL/'account_metrics.csv');oldm=oldm[oldm.rule.isin(['黄金现金基线','仅黄金风险限仓'])&oldm.execution.eq('严格调仓')].copy();oldm.rule=oldm.rule.replace({'仅黄金风险限仓':DYN})
    def select_old(f):
        z=f[f.rule.isin(['黄金现金基线','仅黄金风险限仓'])&f.execution.eq('严格调仓')].copy();z['rule']=z.rule.replace({'仅黄金风险限仓':DYN});return z
    oldn=select_old(pd.read_parquet(DUAL/'nav.parquet'));oldt=select_old(pd.read_parquet(DUAL/'trades.parquet'));oldp=select_old(pd.read_parquet(DUAL/'detail_pnl.parquet'))
    ctx=CashContext(sorted(set(targets.code)|{'510300.SH'}));results=oldm.to_dict('records');curves=[oldn];trades=[oldt];pnls=[oldp];cache={};count=0
    purejobs=pd.read_csv(REF/'account_metrics.csv');purejobs=purejobs[purejobs.pool.eq(PURE)&purejobs.rule.eq(BASE)]
    for (pool,model),g in targets.groupby(['pool','rule']):
        if pool!=PURE and model in [BASE,DYN]:continue
        jobs=oldm[oldm.pool.eq(pool)&oldm.rule.eq(BASE)] if pool!=PURE else pd.concat([purejobs.assign(capital=capital) for capital in CAPITALS],ignore_index=True)
        for job in jobs.itertuples():
            tags=dict(pool=pool,rule=model,capital=int(job.capital),account=job.account,fee_case=job.fee_case)
            if job.coverage!='complete':results.append(dict(**tags,coverage=job.coverage,requested_start=job.requested_start,requested_end=job.requested_end));continue
            start=pd.Timestamp(job.requested_start);stop=pd.Timestamp(job.requested_end);dd=ctx.days[(ctx.days>=start)&(ctx.days<=stop)];key=(pool,model,job.capital,str(dd[0]),str(dd[-1]),job.fee_case)
            if key not in cache:cache[key]=ctx.run(g,start,stop,int(job.capital),job.fee_case,job.account);count+=1
            r,nav,tr,p=cache[key];rec=dict(r);rec.update(tags,coverage='complete',requested_start=job.requested_start,requested_end=job.requested_end);results.append(rec);curves.append(nav.reset_index().assign(**tags));trades.append(tr.assign(**tags))
            if job.account in ['2020至2025','2026年内','历史截至2025','早期2014至2018']:pnls.append(p.assign(**tags))
        print('GOLD_INFORMATION',pool,model,'new unique accounts',count,flush=True)
    m=pd.DataFrame(results);m.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False);pd.concat([z for z in trades if len(z)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'detail_pnl.parquet',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(new_unique_cash_accounts=count,capitals=CAPITALS,causal_average_excludes_current_and_future=True,industry_targets_unchanged=True,all_quotes_fees_and_profit_checked=True,no_live_change=True,no_newOOS=True),indent=2),encoding='utf-8');print('GOLD_INFORMATION_ACCOUNTS_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
