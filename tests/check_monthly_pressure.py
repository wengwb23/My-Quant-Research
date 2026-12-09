"""Exploratory follow-up to pressure signals; no claim of fresh holdout."""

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
from research_context import hac
from research_weekly_stocks import load,simulate,metrics

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_monthly_turnover_candidates_results'
CONTROLS=['log_size','turn20','vol20','ret5','ret20','anomaly1','anomaly5','freq_total']

def variants(d):
    t=d['turn'];a=t/t.shift(1).rolling(20,min_periods=20).mean().where(lambda v:v>1e-8)
    la=np.log(a.where(a>0)).clip(lower=0);r=d['adj_close'].pct_change(fill_method=None)
    m=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
    m=m.merge(r.rename_axis(index='date',columns='code').stack().rename('r').reset_index(),on=['date','code'],how='left')
    g=m.groupby(['date','industry']).r;n=g.transform('count')-m.r.notna().astype(int)
    m['relative']=(m.r-(g.transform('sum')-m.r)/n).where(n>=4)
    rel=m.pivot(index='date',columns='code',values='relative').reindex(index=t.index,columns=t.columns)
    scale=rel.shift(1).rolling(20,min_periods=20).std().where(lambda v:v>1e-8);u=rel/scale
    mean=lambda v:v.rolling(20,min_periods=20).mean()
    return {'down_raw':mean(la*(-rel).clip(lower=0)),
        'down_clip3':mean(la*(-u.clip(-3,3)).clip(lower=0)),
        'generic_down':mean((-u).clip(lower=0))}

def main():
    d,dates,_=load();z=pd.read_parquet(Q/'scored_panel.parquet')
    for name,frame in variants(d).items():z[name]=[frame.at[r.signal,r.code] for r in z.itertuples()]
    assert z[['down_raw','down_clip3','generic_down']].notna().all().all()
    choices=pd.read_csv(ROOT/'research/results/research_monthly_hierarchy_results/sector_choices.csv',parse_dates=['signal'])
    pairs=set(map(tuple,choices[choices.selected][['signal','industry']].to_numpy()))
    z['selected_sector']=[(r.signal,r.industry) in pairs for r in z.itertuples()]
    diag=[]
    for scope,b in [('all_industries',z),('selected5',z[z.selected_sector])]:
        for signal,g in b.groupby('signal'):
            for target in ['forward_month','forward_first5','forward_rest']:
                for factor in ['downside_pressure','signed_pressure','down_raw','down_clip3']:
                    c=g[[factor,target,'industry','generic_down']+CONTROLS].dropna()
                    rank=c.groupby('industry')[[factor,target,'generic_down']+CONTROLS].rank(pct=True)
                    rank-=rank.groupby(c.industry).transform('mean')
                    for extra in [False,True]:
                        cols=CONTROLS+(['generic_down'] if extra else [])
                        xx=np.column_stack([np.ones(len(c)),rank[cols]])
                        resid=lambda v:v-xx@np.linalg.lstsq(xx,v,rcond=None)[0]
                        ic=np.corrcoef(resid(rank[factor].to_numpy()),resid(rank[target].to_numpy()))[0,1]
                        diag.append([scope,signal,target,factor,extra,ic])
    a=pd.DataFrame(diag,columns=['scope','signal','target','factor','control_generic_down','partial_ic']);a.to_csv(Q/'pressure_ic.csv',index=False)
    summary=a.groupby(['scope','target','factor','control_generic_down']).agg(months=('partial_ic','size'),mean_partial_ic=('partial_ic','mean'),hac_t=('partial_ic',lambda v:hac(v,lag=3)))
    summary.to_csv(Q/'pressure_robustness.csv')
    # Residualize only currently observed signals, with no future return in portfolio scores.
    for factor in ['downside_pressure','signed_pressure']:z['resid_'+factor]=np.nan
    for signal,g in z.groupby('signal'):
        rank=g.groupby('industry')[['downside_pressure','signed_pressure','generic_down']+CONTROLS].rank(pct=True)
        rank-=rank.groupby(g.industry).transform('mean')
        xx=np.column_stack([np.ones(len(g)),rank[CONTROLS+['generic_down']]])
        for factor in ['downside_pressure','signed_pressure']:
            v=rank[factor].to_numpy();res=v-xx@np.linalg.lstsq(xx,v,rcond=None)[0]
            z.loc[g.index,'resid_'+factor]=res*(1 if factor=='downside_pressure' else -1)
    z['low_turn']=-z.groupby(['signal','industry']).turn20.rank(pct=True)
    rows=[]
    for signal,g in z.groupby('signal'):
        for scope,b,count in [('all',g,2),('five',g[g.selected_sector],4)]:
            industries=b.industry.nunique()
            for ind,c in b.groupby('industry'):
                def add(name,chosen,w):
                    for r in chosen.itertuples():rows.append([name,r.signal,r.entry,r.exit,r.code,r.industry,w])
                add(scope+'_equal',c,1/industries/len(c))
                for rule in ['low_turn','resid_downside_pressure','resid_signed_pressure']:
                    chosen=c.sort_values([rule,'code'],ascending=[False,True]).head(count)
                    add(scope+'_'+rule,chosen,1/industries/count)
    h=pd.DataFrame(rows,columns=['strategy','signal','entry','exit','code','industry','weight'])
    assert np.allclose(h.groupby(['strategy','entry']).weight.sum(),1)
    h.to_parquet(Q/'pressure_planned_holdings.parquet',index=False)
    results=[];returns=[]
    for cost in [20,30]:
        for name,g in h.groupby('strategy'):
            l,t=simulate(d,dates,g,(5 if cost==20 else 10)/1e4,(15 if cost==20 else 20)/1e4)
            results.append([name,cost]+metrics(l));previous=1
            for r in g[['entry','exit']].drop_duplicates().sort_values('entry').itertuples():
                nav=l.loc[l.date.eq(r.exit),'wealth'].iloc[0];returns.append([name,cost,r.entry,nav/previous-1]);previous=nav
    s=pd.DataFrame(results,columns=['strategy','roundtrip_bps','cagr','annual_vol','max_drawdown','wealth']);s.to_csv(Q/'pressure_account_summary.csv',index=False)
    r=pd.DataFrame(returns,columns=['strategy','roundtrip_bps','entry','return']);r.to_csv(Q/'pressure_account_months.csv',index=False)
    comparisons=[]
    for cost,b in r.groupby('roundtrip_bps'):
        a=b.pivot(index='entry',columns='strategy',values='return')
        for scope in ['all','five']:
            for rule in ['resid_downside_pressure','resid_signed_pressure']:
                for baseline in ['equal','low_turn']:
                    diff=a[scope+'_'+rule]-a[scope+'_'+baseline]
                    comparisons.append([scope,rule,baseline,cost,diff.mean(),hac(diff,lag=3)])
    pd.DataFrame(comparisons,columns=['scope','rule','benchmark','roundtrip_bps','monthly_active','hac_t']).to_csv(Q/'pressure_account_comparisons.csv',index=False)
    base=pd.read_parquet(ROOT/'research/results/research_monthly_hierarchy_results/feature_panel.parquet')
    missing=sorted(set(base[base.entry.dt.year.ge(2020)].signal)-set(z.signal))
    (Q/'excluded_signal_months.txt').write_text('\n'.join(str(x.date()) for x in missing)+'\nReason: common feature pool leaves fewer than4 names in at least one fixed selected industry. No new purchases in these holding months; available cash stays cash, unresolved positions remain in the account.\n',encoding='utf8')
    print(summary.loc[(slice(None),'forward_month',slice(None),True),:].to_string());print(s[s.roundtrip_bps.eq(20)].to_string(index=False))

if __name__=='__main__':main()
