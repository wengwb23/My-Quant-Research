"""Pre-fixed event path test. Latest event, already-observed five-day reaction only."""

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
from threadpoolctl import threadpool_limits
from research_weekly_stocks import load,simulate,metrics,engine_checks
from research_corporate_action_audit import nonparticipation
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_event_repair_results'
PREV=ROOT/'research/results/research_monthly_lowturn_controls_results'
RULES={
 'event':'own turnover / mean(previous20) >=1.5; most recent event within last20 market sessions including signal',
 'confirmation':'latest event age >=5 and next5 returns observable by signal; never substitute an older event for an unconfirmed newer one',
 'down':'event stock return minus leave-one-out peer mean <0',
 'repair':'sum(next5 log(stock gross return / peer gross return)) >0; relative recovery, not necessarily full loss recovery',
 'holding':'fixed previous5 sectors, monthly first open to last close; same old universe; no threshold/window/weight search',
 'primary_rules':['repair first then low turnover, fallback others by low turnover','avoid confirmed continued weakness, rank remaining by low turnover; fill shortage by low turnover'],
 'independent':'only confirmed repaired downward-event names, rank by observed5day reaction; max4 per sector,5% each; unfilled slots cash; compare same planned sector cash allocation'}

def daily_context(d):
    t=d['turn'];anomaly=t/t.shift(1).rolling(20,min_periods=20).mean().where(lambda v:v>1e-8)
    r=d['adj_close'].pct_change(fill_method=None)
    m=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
    m=m.merge(r.rename_axis(index='date',columns='code').stack().rename('r').reset_index(),on=['date','code'],how='left',validate='one_to_one')
    g=m.groupby(['date','industry']).r;n=g.transform('count')-m.r.notna().astype(int)
    peer=((g.transform('sum')-m.r)/n).where(n>=4)
    m['relative']=m.r-peer;m['relative_log']=np.log1p(m.r)-np.log1p(peer)
    result={'anomaly':anomaly}
    for name in ['relative','relative_log','industry']:
        result[name]=m.pivot(index='date',columns='code',values=name).reindex(index=t.index,columns=t.columns)
    return result

def event_at(c,code,signal,current_industry):
    i=c['anomaly'].index.get_loc(signal);a=c['anomaly'][code].iloc[max(0,i-19):i+1]
    hit=a[a.ge(1.5)]
    if hit.empty:return [pd.NaT,np.nan,np.nan,np.nan,np.nan,'none']
    event=hit.index[-1];k=c['anomaly'].index.get_loc(event);age=i-k
    shock=c['relative'].at[event,code];strength=c['anomaly'].at[event,code]
    if age<5:return [event,age,strength,shock,np.nan,'unconfirmed']
    industries=c['industry'][code].iloc[k:k+6]
    post=c['relative_log'][code].iloc[k+1:k+6]
    if pd.isna(shock) or post.isna().any() or not industries.eq(current_industry).all():
        return [event,age,strength,shock,np.nan,'missing_context']
    recovery=post.sum()
    status=('down_repair' if recovery>0 else 'down_weak') if shock<0 else ('up_continue' if recovery>0 else 'up_fade')
    return [event,age,strength,shock,recovery,status]

def build(d):
    z=pd.read_parquet(PREV/'scored_panel.parquet');c=daily_context(d)
    names=['event_date','event_age','event_anomaly','event_shock','recovery5','event_status']
    events=pd.DataFrame([event_at(c,r.code,r.signal,r.industry) for r in z.itertuples()],columns=names,index=z.index)
    z=pd.concat([z,events],axis=1);z['is_repair']=z.event_status.eq('down_repair');z['is_weak']=z.event_status.eq('down_weak')
    observed=z.recovery5.notna();assert (z.loc[observed,'event_date']<z.loc[observed,'signal']).all()
    assert z.loc[observed,'event_age'].ge(5).all()
    # Prefix recomputation checks that the next5 reaction never accesses observations after the signal.
    cut=pd.Timestamp('2021-12-31');prefix=daily_context({k:v.loc[:cut] for k,v in d.items()})
    for r in z[z.signal.eq(cut)].itertuples():
        full=event_at(c,r.code,cut,r.industry);short=event_at(prefix,r.code,cut,r.industry)
        assert full[-1]==short[-1]
        np.testing.assert_allclose(full[1:5],short[1:5],equal_nan=True)
    # A newer unconfirmed event cannot be replaced with an older confirmed event.
    ix=pd.bdate_range('2020-01-01',periods=30);frame=lambda value:pd.DataFrame(value,index=ix,columns=['x'])
    synthetic={'anomaly':frame(1.),'relative':frame(-.02),'relative_log':frame(.001),'industry':frame('A')}
    synthetic['anomaly'].iloc[-12,0]=2.;synthetic['anomaly'].iloc[-2,0]=2.
    assert event_at(synthetic,'x',ix[-1],'A')[-1]=='unconfirmed'
    synthetic['anomaly'].iloc[-2,0]=1.
    assert event_at(synthetic,'x',ix[-1],'A')[-1]=='down_repair'
    return z

def plans(z):
    rows=[];coverage=[]
    for signal,g in z[z.selected_sector].groupby('signal'):
        for industry,b in g.groupby('industry'):
            def add(name,picked,w):
                for r in picked.itertuples():rows.append([name,r.signal,r.entry,r.exit,r.code,r.industry,w])
            low=b.sort_values(['turn20','code']).head(4)
            add('low_turn',low,.05);add('industry_equal',b,.2/len(b))
            add('repair_priority',b.sort_values(['is_repair','turn20','code'],ascending=[False,True,True]).head(4),.05)
            add('avoid_weak',b.sort_values(['is_weak','turn20','code'],ascending=[True,True,True]).head(4),.05)
            repaired=b[b.is_repair].sort_values(['recovery5','code'],ascending=[False,True]).head(4)
            count=len(repaired);coverage.append([signal,industry,len(b),int(b.is_repair.sum()),int(b.is_weak.sum()),count])
            add('event_only',repaired,.05)
            if count:
                add('event_exposure_equal',b,.05*count/len(b))
                add('event_exposure_lowturn',low,.05*count/4)
    h=pd.DataFrame(rows,columns=['strategy','signal','entry','exit','code','industry','weight'])
    for name in ['low_turn','industry_equal','repair_priority','avoid_weak']:
        a=h[h.strategy.eq(name)];assert np.allclose(a.groupby('entry').weight.sum(),1)
        assert np.allclose(a.groupby(['entry','industry']).weight.sum(),.2)
    index=pd.MultiIndex.from_frame(z[z.selected_sector][['entry','industry']].drop_duplicates())
    expected=None
    for name in ['event_only','event_exposure_equal','event_exposure_lowturn']:
        a=h[h.strategy.eq(name)].groupby(['entry','industry']).weight.sum().reindex(index,fill_value=0)
        if expected is None:expected=a
        else:np.testing.assert_allclose(a,expected)
    return h,pd.DataFrame(coverage,columns=['signal','industry','candidates','repaired','continued_weak','event_picks'])

def diagnostics(z):
    rows=[];ics=[]
    controls=['log_size','vol20','turn20','ret5','ret20','event_shock','event_age','event_anomaly']
    for scope,b in [('all',z),('five',z[z.selected_sector])]:
        for signal,g in b.groupby('signal'):
            for target in ['forward_first5','forward_rest','forward_month']:
                for status,q in g.groupby('event_status'):
                    industry_mean=g.groupby('industry')[target].mean()
                    excess=q[target]-q.industry.map(industry_mean)
                    rows.append([scope,signal,status,target,len(q),excess.notna().sum(),excess.mean()])
                q=g[g.event_status.isin(['down_repair','down_weak'])][['industry','recovery5',target]+controls].dropna()
                if len(q)-q.industry.nunique()<len(controls)+12 or q.industry.nunique()<3:continue
                rank=q.groupby('industry')[['recovery5',target]+controls].rank(pct=True)
                rank-=rank.groupby(q.industry).transform('mean')
                xx=np.column_stack([np.ones(len(q)),rank[controls]])
                residual=lambda y:y-xx@np.linalg.lstsq(xx,y,rcond=None)[0]
                x=residual(rank.recovery5.to_numpy());y=residual(rank[target].to_numpy())
                if np.std(x)<1e-10 or np.std(y)<1e-10:continue
                ics.append([scope,signal,target,len(q),np.corrcoef(x,y)[0,1]])
    a=pd.DataFrame(rows,columns=['scope','signal','status','target','candidates','observed_labels','mean_industry_excess']);a.to_csv(OUT/'event_groups.csv',index=False)
    a.groupby(['scope','status','target']).agg(months=('signal','size'),average_candidates=('candidates','mean'),mean_gross_industry_excess=('mean_industry_excess','mean'),hac_t=('mean_industry_excess',lambda v:hac(v,lag=3))).to_csv(OUT/'event_group_summary.csv')
    ic=pd.DataFrame(ics,columns=['scope','signal','target','n','partial_ic']);ic.to_csv(OUT/'conditional_ic.csv',index=False)
    ic.groupby(['scope','target']).agg(months=('partial_ic','size'),mean_partial_ic=('partial_ic','mean'),hac_t=('partial_ic',lambda v:hac(v,lag=3) if len(v)>=24 else np.nan)).to_csv(OUT/'conditional_ic_summary.csv')

def evaluate(d,dates,h):
    rows=[];months=[];ledgers=[];ex=[];start=pd.Timestamp('2020-01-02');end=pd.Timestamp('2026-09-30')
    for cost,buy,sell in [(0,0,0),(20,.0005,.0015),(30,.001,.002)]:
        for name in ['low_turn','industry_equal','repair_priority','avoid_weak','event_only','event_exposure_equal','event_exposure_lowturn']:
            g=h[h.strategy.eq(name)];l,t=simulate(d,dates,g,buy,sell,simulation_start=start,simulation_end=end)
            rows.append([name,cost]+metrics(l)+[l.cash_weight.mean()])
            previous=1
            for r in l.groupby(l.date.dt.to_period('M')).tail(1).itertuples():
                months.append([name,cost,r.date,r.wealth/previous-1]);previous=r.wealth
            l['strategy']=name;l['roundtrip_bps']=cost;ledgers.append(l)
            if cost==20:
                t.to_parquet(OUT/f'trades_{name}.parquet',index=False)
                for (side,reason),q in t.groupby(['side','reason']):ex.append([name,side,reason,len(q)])
    s=pd.DataFrame(rows,columns=['strategy','roundtrip_bps','cagr','annual_vol','max_drawdown','wealth','mean_cash_weight']);s.to_csv(OUT/'summary.csv',index=False)
    c=pd.DataFrame(months,columns=['strategy','roundtrip_bps','month_end','return']);c.to_csv(OUT/'monthly_returns.csv',index=False)
    daily=pd.concat(ledgers,ignore_index=True);daily.to_parquet(OUT/'daily_ledger.parquet',index=False)
    pd.DataFrame(ex,columns=['strategy','side','reason','events']).to_csv(OUT/'execution_audit.csv',index=False)
    daily[daily.roundtrip_bps.eq(20)].groupby('strategy').tail(1).to_csv(OUT/'terminal_audit.csv',index=False)
    for (name,cost),g in daily.groupby(['strategy','roundtrip_bps']):
        np.testing.assert_allclose((1+g['return']).cumprod(),g.wealth)
        assert np.isclose((1+c[c.strategy.eq(name)&c.roundtrip_bps.eq(cost)]['return']).prod(),g.wealth.iloc[-1])
    return s,c

def comparisons(c):
    rows=[];years=[]
    pairs=[('repair_priority','low_turn'),('avoid_weak','low_turn'),('event_only','event_exposure_equal'),('event_only','event_exposure_lowturn')]
    for cost,g in c.groupby('roundtrip_bps'):
        w=g.pivot(index='month_end',columns='strategy',values='return')
        for name,bench in pairs:
            diff=w[name]-w[bench];v=diff.to_numpy();n=len(v);rng=np.random.default_rng(42)
            bs=[v[((rng.integers(0,n,int(np.ceil(n/6)))[:,None]+np.arange(6))%n).ravel()[:n]].mean() for _ in range(2000)]
            lo,hi=np.quantile(bs,[.025,.975]);rows.append([name,bench,cost,n,diff.mean(),hac(diff,lag=3),lo,hi])
            for year,q in diff.groupby(diff.index.year):years.append([name,bench,cost,year,len(q),q.mean()])
    pd.DataFrame(rows,columns=['strategy','benchmark','roundtrip_bps','months','mean_active','hac_t','ci_low','ci_high']).to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.DataFrame(years,columns=['strategy','benchmark','roundtrip_bps','year','months','mean_active']).to_csv(OUT/'yearly_comparisons.csv',index=False)

def main():
    OUT.mkdir(exist_ok=True);(OUT/'fixed_rules.json').write_text(json.dumps(RULES,ensure_ascii=False,indent=2),encoding='utf8')
    engine_checks();d,dates,_=load();z=build(d);h,coverage=plans(z)
    blind=z.copy();blind[['forward_month','forward_first5','forward_rest','target']]=np.nan
    hh,_=plans(blind);pd.testing.assert_frame_equal(h,hh)
    z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'planned_holdings.parquet',index=False);coverage.to_csv(OUT/'event_coverage.csv',index=False);diagnostics(z)
    fixed,rights=nonparticipation(d);s,c=evaluate(fixed,dates,h);comparisons(c)
    baseline=pd.read_csv(ROOT/'research/results/research_corporate_action_results/summary.csv')
    expected=baseline[baseline.strategy.eq('low_turn')&baseline.roundtrip_bps.eq(20)&baseline.basis.eq('rights_nonparticipation')].wealth.iloc[0]
    np.testing.assert_allclose(expected,s[s.strategy.eq('low_turn')&s.roundtrip_bps.eq(20)].wealth.iloc[0])
    audit={'signal_months':z.signal.nunique(),'calendar_months':c.month_end.nunique(),'stock_months':len(z),'missing_future_labels_retained':int(z.forward_month.isna().sum()),
        'rules':RULES,'rights_accounting':rights,'checks':['prefix event reconstruction at2021-12-31','newer unconfirmed event must not be replaced','synthetic confirmed repair',
        'future-label-blind holdings','same industries and primary weights','same planned sector/cash exposure for independent-event controls','daily/monthly reconciliation','corrected prior baseline wealth reproduced'],
        'limitations':['Same repeatedly explored history, no pristine holdout','Independent-event accounts are sparse with cash; compare exposure-matched controls, not annual CAGR to full-investment baseline',
        'Price recovery is relative, not full recovery or evidence of main-player intent','Known rights correction retained; other actions and unsold September merger holdings remain disclosed, no future October settlement used']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
