"""Causal frozen-industry preference control, fixed using pre-2020 choices only."""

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

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_monthly_hierarchy import ROOT,OUT
from research_weekly_stocks import load,simulate,metrics
from research_context import hac


def main():
    panel=pd.read_parquet(OUT/'feature_panel.parquet')
    past=panel[panel.entry<pd.Timestamp('2020-01-01')]
    chosen=[]
    for signal,g in past.groupby('signal'):
        v=g[['industry','sector_vol20']].drop_duplicates().sort_values(['sector_vol20','industry']).iloc[:5]
        chosen.extend(v.industry)
    prior=pd.Series(chosen).value_counts()/len(chosen)
    prior.rename_axis('industry').rename('frozen_weight').to_csv(OUT/'pre2020_industry_prior.csv')
    z=pd.read_parquet(OUT/'scored_panel.parquet');rows=[]
    for entry,g in z.groupby('entry'):
        active=prior.reindex(g.industry.unique()).fillna(0);active/=active.sum()
        for ind,b in g.groupby('industry'):
            if active[ind]<=0:continue
            for row in b.itertuples():rows.append([entry,row.exit,row.code,active[ind]/len(b)])
    plans=pd.DataFrame(rows,columns=['entry','exit','code','weight'])
    assert np.allclose(plans.groupby('entry').weight.sum(),1)
    plans.to_parquet(OUT/'frozen_industry_plans.parquet',index=False)
    d,dates,_=load();l,t=simulate(d,dates,plans,.0005,.0015)
    l.to_parquet(OUT/'frozen_industry_ledger.parquet',index=False)
    t.to_parquet(OUT/'frozen_industry_trades.parquet',index=False)
    records=[];previous=1.
    for row in plans[['entry','exit']].drop_duplicates().sort_values('entry').itertuples():
        nav=l.loc[l.date.eq(row.exit),'wealth'].iloc[0];records.append([row.entry,nav/previous-1]);previous=nav
    r=pd.DataFrame(records,columns=['entry','frozen_return']).set_index('entry')
    c=pd.read_csv(OUT/'monthly_returns.csv',parse_dates=['entry']);c=c[c.roundtrip_bps.eq(20)]
    wide=c.pivot(index='entry',columns='strategy',values='return').join(r,validate='one_to_one')
    diff=wide.selected_industry_all-wide.frozen_return
    pd.DataFrame({'industry_timing_active':diff}).to_csv(OUT/'frozen_industry_comparison_periods.csv')
    rng=np.random.default_rng(42);values=diff.to_numpy();boot=[]
    for _ in range(2000):
        starts=rng.integers(0,len(values),int(np.ceil(len(values)/6)))
        idx=((starts[:,None]+np.arange(6))%len(values)).ravel()[:len(values)];boot.append(values[idx].mean())
    lo,hi=np.quantile(boot,[.025,.975])
    summary=pd.DataFrame([['frozen_pre2020_industry_weights']+metrics(l)],columns=['strategy','cagr','annual_vol','max_drawdown','wealth'])
    summary.to_csv(OUT/'frozen_industry_summary.csv',index=False)
    paired=pd.DataFrame([[past.signal.nunique(),len(diff),diff.mean(),hac(diff,lag=3),lo,hi]],columns=['prior_training_months','test_months','mean_monthly_active','hac_t','ci_low','ci_high'])
    paired.to_csv(OUT/'frozen_industry_comparison.csv',index=False)
    print(summary.to_string(index=False));print(paired.to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
