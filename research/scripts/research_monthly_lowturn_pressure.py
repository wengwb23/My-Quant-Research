"""Fixed conditional tests: pressure within quiet stocks, no parameter search."""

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
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from check_monthly_pressure import variants,CONTROLS
from research_weekly_stocks import load,simulate,metrics,engine_checks
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_lowturn_pressure_results'
PREV=ROOT/'research/results/research_monthly_turnover_candidates_results'

def prepare(d):
    z=pd.read_parquet(PREV/'scored_panel.parquet').sort_values(['signal','industry','code']).reset_index(drop=True)
    v=variants(d)['generic_down'];z['generic_down']=[v.at[r.signal,r.code] for r in z.itertuples()]
    assert z.generic_down.notna().all()
    z['pressure_residual']=np.nan
    for signal,g in z.groupby('signal'):
        rank=g.groupby('industry')[['downside_pressure','generic_down']+CONTROLS].rank(pct=True)
        rank-=rank.groupby(g.industry).transform('mean')
        xx=np.column_stack([np.ones(len(g)),rank[CONTROLS+['generic_down']]])
        yy=rank.downside_pressure.to_numpy()
        z.loc[g.index,'pressure_residual']=yy-xx@np.linalg.lstsq(xx,yy,rcond=None)[0]
    rank=z.groupby(['signal','industry'])[['turn20','downside_pressure','pressure_residual']].rank(pct=True)
    z['low_turn']=-rank.turn20
    z['blend75_raw']=.75*z.low_turn+.25*rank.downside_pressure
    z['blend75_residual']=.75*z.low_turn+.25*rank.pressure_residual
    # Within every industry, the diagnostic low group is exactly floor(n/2).
    z['turn_order']=z.groupby(['signal','industry']).turn20.rank(method='first')
    z['industry_n']=z.groupby(['signal','industry']).code.transform('size')
    z['low_half']=z.turn_order.le(np.floor(z.industry_n/2))
    choices=pd.read_csv(ROOT/'research/results/research_monthly_hierarchy_results/sector_choices.csv',parse_dates=['signal'])
    pairs=set(map(tuple,choices[choices.selected][['signal','industry']].to_numpy()))
    z['selected_sector']=[(r.signal,r.industry) in pairs for r in z.itertuples()]
    return z

def plans(z,alternative_ties=False):
    rng=np.random.default_rng(42);codes=sorted(z.code.unique());priority=dict(zip(codes,rng.permutation(len(codes))))
    rows=[];pools=[]
    for signal,g in z.groupby('signal'):
        for scope,b,k in [('five',g[g.selected_sector],4),('all',g,2)]:
            count=b.industry.nunique()
            if scope=='five':assert count==5
            for industry,c in b.groupby('industry'):
                c=c.copy();c['priority']=c.code.map(priority) if alternative_ties else c.code
                pool=c.sort_values(['turn20','code']).head(max(k,int(np.ceil(len(c)/2))))
                pools.append([scope,signal,industry,len(c),len(pool),k,len(pool)>k])
                def add(rule,picked):
                    for r in picked.itertuples():rows.append([scope+'_'+rule,r.signal,r.entry,r.exit,r.code,r.industry,1/count/len(picked)])
                add('industry_equal',c);add('screen_equal',pool)
                for rule in ['low_turn','blend75_raw','blend75_residual']:
                    add(rule,c.sort_values([rule,'priority'],ascending=[False,True]).head(k))
                add('screen_raw',pool.sort_values(['downside_pressure','priority'],ascending=[False,True]).head(k))
                add('screen_residual',pool.sort_values(['pressure_residual','priority'],ascending=[False,True]).head(k))
    h=pd.DataFrame(rows,columns=['strategy','signal','entry','exit','code','industry','weight'])
    assert np.allclose(h.groupby(['strategy','entry']).weight.sum(),1)
    for name,g in h[h.strategy.str.startswith('five_')].groupby('strategy'):
        assert np.allclose(g.groupby(['entry','industry']).weight.sum(),.2)
        if name not in ['five_industry_equal','five_screen_equal']:assert g.groupby('entry').size().eq(20).all()
    return h,pd.DataFrame(pools,columns=['scope','signal','industry','candidates','pool','picks','selection_possible'])

def diagnostic(z):
    rows=[]
    for scope,b in [('all',z),('five',z[z.selected_sector])]:
        for group,c in [('low',b[b.low_half]),('high',b[~b.low_half])]:
            for signal,g in c.groupby('signal'):
                for target in ['forward_month','forward_first5','forward_rest']:
                    q=g[['industry','downside_pressure',target,'generic_down']+CONTROLS].dropna()
                    rank=q.groupby('industry')[['downside_pressure',target,'generic_down']+CONTROLS].rank(pct=True)
                    rank-=rank.groupby(q.industry).transform('mean')
                    xx=np.column_stack([np.ones(len(q)),rank[CONTROLS+['generic_down']]])
                    resid=lambda v:v-xx@np.linalg.lstsq(xx,v,rcond=None)[0]
                    x=resid(rank.downside_pressure.to_numpy());y=resid(rank[target].to_numpy())
                    rows.append([scope,group,signal,target,len(q),rank.downside_pressure.corr(rank[target]),np.corrcoef(x,y)[0,1]])
    a=pd.DataFrame(rows,columns=['scope','turn_group','signal','target','n','ic','partial_ic'])
    a.to_csv(OUT/'conditional_ic.csv',index=False)
    summary=[]
    for period,b in [('all',a),('2020_2022',a[a.signal.dt.year<=2022]),('2023_2026',a[a.signal.dt.year>=2023])]:
        for key,g in b.groupby(['scope','turn_group','target']):summary.append([period,*key,len(g),g.n.mean(),g.ic.mean(),g.partial_ic.mean(),hac(g.partial_ic,lag=3)])
    pd.DataFrame(summary,columns=['period','scope','turn_group','target','months','mean_n','mean_ic','mean_partial_ic','partial_hac_t']).to_csv(OUT/'conditional_ic_summary.csv',index=False)
    diffs=[]
    for (scope,target),b in a.groupby(['scope','target']):
        w=b.pivot(index='signal',columns='turn_group',values='partial_ic');diff=w.low-w.high
        diffs.append([scope,target,diff.mean(),hac(diff,lag=3)])
    pd.DataFrame(diffs,columns=['scope','target','low_minus_high_ic','hac_t']).to_csv(OUT/'conditional_ic_difference.csv',index=False)

def evaluate(d,dates,h):
    summaries=[];cohorts=[];ledgers=[];terminal=[];execution=[]
    for cost,buy,sell in [(0,0,0),(20,.0005,.0015),(30,.001,.002)]:
        for name,g in h.groupby('strategy'):
            l,t=simulate(d,dates,g,buy,sell);summaries.append([name,cost]+metrics(l));previous=1
            # Include all calendar holding months, including the three no-new-buy months.
            month=l.groupby(l.date.dt.to_period('M')).tail(1)
            for r in month.itertuples():cohorts.append([name,cost,r.date, r.wealth/previous-1]);previous=r.wealth
            l['strategy']=name;l['roundtrip_bps']=cost;ledgers.append(l)
            if cost==20:
                t.to_parquet(OUT/f'trades_{name}.parquet',index=False)
                terminal.append(l.iloc[-1])
                for (side,reason),q in t.groupby(['side','reason']):execution.append([name,side,reason,len(q)])
    s=pd.DataFrame(summaries,columns=['strategy','roundtrip_bps','cagr','annual_vol','max_drawdown','wealth']);s.to_csv(OUT/'summary.csv',index=False)
    c=pd.DataFrame(cohorts,columns=['strategy','roundtrip_bps','month_end','return']);c.to_csv(OUT/'monthly_returns.csv',index=False)
    daily=pd.concat(ledgers,ignore_index=True);daily.to_parquet(OUT/'daily_ledger.parquet',index=False)
    pd.DataFrame(terminal).to_csv(OUT/'terminal_audit.csv',index=False)
    pd.DataFrame(execution,columns=['strategy','side','reason','events']).to_csv(OUT/'execution_audit.csv',index=False)
    for (name,cost),g in daily.groupby(['strategy','roundtrip_bps']):
        np.testing.assert_allclose((1+g['return']).cumprod(),g.wealth)
        assert np.isclose((1+c[c.strategy.eq(name)&c.roundtrip_bps.eq(cost)]['return']).prod(),g.wealth.iloc[-1])
    return s,c

def comparisons(c):
    rows=[];years=[];leave=[]
    for cost,g in c.groupby('roundtrip_bps'):
        w=g.pivot(index='month_end',columns='strategy',values='return')
        for scope in ['five','all']:
            for rule in ['blend75_raw','blend75_residual','screen_raw','screen_residual','screen_equal']:
                for benchmark in (['low_turn','screen_equal'] if rule!='screen_equal' else ['low_turn']):
                    diff=w[scope+'_'+rule]-w[scope+'_'+benchmark];v=diff.to_numpy();rng=np.random.default_rng(42);n=len(v)
                    bs=[v[((rng.integers(0,n,int(np.ceil(n/6)))[:,None]+np.arange(6))%n).ravel()[:n]].mean() for _ in range(2000)]
                    lo,hi=np.quantile(bs,[.025,.975]);t=hac(diff,lag=3)
                    rows.append([scope,rule,benchmark,cost,n,diff.mean(),t,2*norm.sf(abs(t)),lo,hi])
                    for year,q in diff.groupby(diff.index.year):years.append([scope,rule,benchmark,cost,year,len(q),q.mean()])
                    for year in sorted(diff.index.year.unique()):
                        q=diff[diff.index.year!=year];leave.append([scope,rule,benchmark,cost,year,q.mean(),hac(q,lag=3)])
    a=pd.DataFrame(rows,columns=['scope','rule','benchmark','roundtrip_bps','months','mean_monthly_active','hac_t','approx_p','ci_low','ci_high'])
    # Four pre-fixed primary rules against low turnover, adjust only this local family.
    a['primary_bh_q']=np.nan
    ix=a[a.scope.eq('five')&a.benchmark.eq('low_turn')&a.roundtrip_bps.eq(20)&~a.rule.eq('screen_equal')].sort_values('approx_p').index
    adj=a.loc[ix,'approx_p'].to_numpy()*len(ix)/np.arange(1,len(ix)+1)
    a.loc[ix,'primary_bh_q']=np.minimum.accumulate(adj[::-1])[::-1].clip(max=1)
    a.to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.DataFrame(years,columns=['scope','rule','benchmark','roundtrip_bps','year','months','mean_active']).to_csv(OUT/'yearly_comparisons.csv',index=False)
    pd.DataFrame(leave,columns=['scope','rule','benchmark','roundtrip_bps','omitted_year','mean_active','hac_t']).to_csv(OUT/'leave_one_year.csv',index=False)

def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,_=load();z=prepare(d)
    h,p=plans(z);diagnostic(z);z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'planned_holdings.parquet',index=False);p.to_csv(OUT/'screening_pools.csv',index=False)
    # Selection must be unchanged if all future labels are erased.
    blinded=z.copy();blinded[['forward_month','forward_first5','forward_rest','target']]=np.nan
    hh,_=plans(blinded);pd.testing.assert_frame_equal(h,hh)
    s,c=evaluate(d,dates,h);comparisons(c)
    alt,_=plans(z,alternative_ties=True);sensitivity=[]
    for name,g in alt.groupby('strategy'):
        if name.endswith('equal'):continue
        l,_=simulate(d,dates,g,.0005,.0015)
        base=h[h.strategy.eq(name)];overlap=len(base[['entry','code']].merge(g[['entry','code']],on=['entry','code']))/len(base)
        sensitivity.append([name,overlap]+metrics(l))
    pd.DataFrame(sensitivity,columns=['strategy','holding_overlap','cagr','annual_vol','max_drawdown','wealth']).to_csv(OUT/'tie_sensitivity.csv',index=False)
    # Freeze old baseline/account implementation: compare exact matched primary holdings and returns.
    previous=pd.read_parquet(PREV/'planned_holdings.parquet');a=previous[previous.strategy.eq('selected_low_turn')]
    b=h[h.strategy.eq('five_low_turn')];cols=['signal','entry','exit','code','industry','weight']
    pd.testing.assert_frame_equal(a[cols].sort_values(['entry','code']).reset_index(drop=True),b[cols].sort_values(['entry','code']).reset_index(drop=True))
    prev=pd.read_csv(PREV/'summary.csv');pv=prev[prev.strategy.eq('selected_low_turn')&prev.roundtrip_bps.eq(20)].cagr.iloc[0]
    np.testing.assert_allclose(pv,s[s.strategy.eq('five_low_turn')&s.roundtrip_bps.eq(20)].cagr.iloc[0])
    audit={'holding_calendar_months':c.month_end.nunique(),'signal_months':z.signal.nunique(),'stock_months':len(z),
        'primary':'fixed5 industries,4stocks each; compare four fixed candidate rules to low-turnover benchmark',
        'screen':'take lowest ceil(n/2) turnover names, minimum k; then pick k by pressure (k4 primary,k2 all-industry)',
        'blend':'75% low-turnover rank +25% pressure rank, fixed before this run',
        'residual':'industry-demeaned signal ranks regressed on size, turnover, volatility, past returns, anomalies, frequency and generic downside using current features only',
        'checks':['future-label-blind selection','100% weights / primary industry20%','engine checks','daily/monthly wealth reconciliation','exact old baseline holdings and CAGR reproduction','fixedseed42 tie sensitivity'],
        'limitations':['Same previously explored history; not a pristine holdout','Local BH adjustment does not cover prior repeated research',
           '2020March,2021September,2022August: no new purchases; cash/pending positions retained','Historical membership, industry mapping, corporate actions, stale quotes, lots and impact limitations persist']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)

if __name__=='__main__':main()
