"""Matched market-state comparisons and identical-label style-neutral signal tests."""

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
from pathlib import Path
from research_context import hac
from research_etf_extended_history import ROOT

OUT=ROOT/'research/results/research_etf_matched_mechanisms_results'
SOURCE=ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8'


def summarize(values):
    values=values.dropna()
    return dict(n=len(values),mean=values.mean(),median=values.median(),
                positive=int(values.gt(0).sum()),hac_t=hac(values,3),
                without_best3=values.drop(values.nlargest(3).index).mean() if len(values)>3 else np.nan)


def match_states(g,market_caliper,vol_caliper):
    # Matching is performed using only signal-date characteristics, never outcomes.
    pairs=[]
    for i in range(len(g)):
        for j in range(i+1,len(g)):
            a,b=g.iloc[i],g.iloc[j]
            m=abs(a.market20-b.market20);v=abs(a.market_vol-b.market_vol)
            if m>market_caliper or v>vol_caliper or abs(a.breadth-b.breadth)<.2:
                continue
            if abs((a.entry-b.entry).days)>3*366:continue
            distance=(m/market_caliper)**2+(v/vol_caliper)**2
            pairs.append((distance,i,j))
    used=set();records=[]
    for distance,i,j in sorted(pairs):
        if i in used or j in used:continue
        used.update((i,j))
        first,second=g.iloc[i],g.iloc[j]
        hi,lo=(first,second) if first.breadth>second.breadth else (second,first)
        row=dict(high_entry=hi.entry,low_entry=lo.entry,high_breadth=hi.breadth,low_breadth=lo.breadth,
                 high_market=hi.market20,low_market=lo.market20,
                 high_vol=hi.market_vol,low_vol=lo.market_vol,distance=distance)
        for strategy in ['raw','adjusted','raw_persistent','adjusted_persistent']:
            row[strategy]=hi[strategy]-hi.lowvol-(lo[strategy]-lo.lowvol)
        records.append(row)
    return pd.DataFrame(records).sort_values('high_entry')


def main():
    OUT.mkdir(exist_ok=True)
    state=pd.read_parquet(ROOT/'research/results/research_etf_mechanism_results/monthly.parquet').query("entry>='2020-01-01'").reset_index(drop=True)
    matching=[]
    for m,v in [(.01,.002),(.02,.003),(.03,.004)]:
        pairs=match_states(state,m,v)
        pairs.to_parquet(OUT/f'matched_{m:g}_{v:g}.parquet',index=False)
        for name in ['raw','adjusted','raw_persistent','adjusted_persistent']:
            matching.append(dict(market_caliper=m,vol_caliper=v,momentum=name,
                breadth_gap=(pairs.high_breadth-pairs.low_breadth).mean(),
                market_gap=(pairs.high_market-pairs.low_market).mean(),
                **summarize(pairs[name])))
    matches=pd.DataFrame(matching);matches.to_csv(OUT/'matched_summary.csv',index=False)
    print('MATCHES',matches.round(5).to_string(index=False))
    e=pd.read_parquet(SOURCE/'etf_style_exposures.parquet')
    rows=[]
    for date,g in e.groupby('entry'):
        # The SAME future target and SAME complete ETF universe are used for both signals.
        common=g.dropna(subset=['original','all_style','forward','all_style_future_residual']).copy()
        if len(common)<8:continue
        row=dict(entry=date,breadth=g.breadth.iloc[0],n=len(common))
        for signal in ['original','all_style']:
            for target in ['forward','all_style_future_residual']:
                row[signal+'_'+target]=common[signal].corr(common[target],method='spearman')
            top=common.sort_values([signal,'code'],ascending=[False,True]).head(5)
            row[signal+'_top5_residual']=top.all_style_future_residual.mean()
            row[signal+'_top5_actual']=top.forward.mean()
        rows.append(row)
    ic=pd.DataFrame(rows).sort_values('entry')
    ic['ic_delta_actual']=ic.all_style_forward-ic.original_forward
    ic['ic_delta_residual']=ic.all_style_all_style_future_residual-ic.original_all_style_future_residual
    ic['portfolio_delta_actual']=ic.all_style_top5_actual-ic.original_top5_actual
    ic['portfolio_delta_residual']=ic.all_style_top5_residual-ic.original_top5_residual
    ic.to_parquet(OUT/'identical_label_predictions.parquet',index=False)
    summaries=[]
    for label,g in [('all',ic),('wide',ic[ic.breadth.ge(.7)]),('other',ic[ic.breadth.lt(.7)]),
                    ('before2023',ic[ic.entry.dt.year.lt(2023)]),('2023on',ic[ic.entry.dt.year.ge(2023)])]:
        for col in ['original_forward','all_style_forward','original_all_style_future_residual',
                    'all_style_all_style_future_residual','ic_delta_actual','ic_delta_residual',
                    'portfolio_delta_actual','portfolio_delta_residual']:
            summaries.append(dict(sample=label,metric=col,**summarize(g[col])))
    s=pd.DataFrame(summaries);s.to_csv(OUT/'style_signal_summary.csv',index=False)
    print('STYLE',s.round(5).to_string(index=False))
    print('YEARS',ic.groupby(ic.entry.dt.year)[['original_all_style_future_residual','all_style_all_style_future_residual',
                                             'portfolio_delta_actual']].mean().round(4).to_string())


if __name__=='__main__':main()
