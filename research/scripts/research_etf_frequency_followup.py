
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
import pandas as pd,numpy as np
q=Path('research/results/research_etf_frequency_followup_results');q.mkdir(exist_ok=True)
old=Path('research/results/research_etf_frequency_compare_results')
a=pd.read_parquet(old/'holdings.parquet')
m=a[a.rule.eq('monthly')].set_index('entry')
w=a[a.rule.eq('weekly')].set_index('entry')
end=a.exit.max()
rows=[];branch=None;pending=None;count=0
for date in m.index.union(w.index).sort_values():
    if date in w.index:
        seen=w.loc[date,'branch']
        count=count+1 if pending==seen else 1
        pending=seen
    if date in m.index:
        r=m.loc[date];count=0;pending=None
    elif count>=2 and pending!=branch:
        r=w.loc[date];count=0;pending=None
    else:continue
    branch=r.branch;rows.append([date,r.codes,branch])
g=pd.DataFrame(rows,columns=['entry','codes','branch']).assign(rule='confirm_twice')
g['exit']=g.entry.shift(-1).fillna(end)
# Use the same eligibility and regression, shortening only ranking signals.
src=source_path('research_etf_frequency_fast.py').read_text(encoding='utf-8-sig')
src=src[:src.index('cache={};rows=[]')]
src=src.replace("Q=ROOT/'research/results/research_etf_frequency_compare_results'","Q=ROOT/'research/results/research_etf_frequency_followup_results'")
src=src.replace("col=px.columns","vol_short=np.log(px/px.shift()).rolling(10).std()\ncol=px.columns")
src=src.replace("mr=px.loc[:,PROXIES].iloc[i]/px.loc[:,PROXIES].iloc[i-20]-1","mr=px.loc[:,PROXIES].iloc[i]/px.loc[:,PROXIES].iloc[i-10]-1")
src=src.replace("old=px.loc[:,PROXIES].iloc[i-20]/px.loc[:,PROXIES].iloc[i-40]-1","old=px.loc[:,PROXIES].iloc[i-10]/px.loc[:,PROXIES].iloc[i-20]-1")
src=src.replace("raw=px.iat[i,j]/px.iat[i-20,j]-1","raw=px.iat[i,j]/px.iat[i-10,j]-1")
src=src.replace("f['vol20'].iat[i,j],raw,now,adjusted(px.iat[i-20,j]/px.iat[i-40,j]-1","vol_short.iat[i,j],raw,now,adjusted(px.iat[i-10,j]/px.iat[i-20,j]-1")
env={}
with __import__('threadpoolctl').threadpool_limits(limits=1):
    exec(compile(src,'research_etf_frequency_fast.py','exec'),env)
    short=[]
    for r in w.itertuples():
        t=env['fast'](r.signal)
        short.append([r.Index,r.exit,[x['code'] for x in t['targets']],t['branch']])
short=pd.DataFrame(short,columns=['entry','exit','codes','branch']).assign(rule='weekly_short')
pd.concat([a[a.rule.isin(['monthly','weekly'])],g,short],ignore_index=True).to_parquet(q/'holdings.parquet',index=False)
src=source_path('research_etf_frequency_hybrid.py').read_text(encoding='utf-8-sig')
src=src.replace("research/results/research_etf_frequency_compare_results","research/results/research_etf_frequency_followup_results")
src=src[:src.index('m=a[')]+src[src.index('rows=[];paths=[]'):]
exec(compile(src,'research_etf_frequency_hybrid.py','exec'),{})
