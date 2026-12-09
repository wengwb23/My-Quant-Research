"""Verify cold starts, immediate state changes, eligibility, and no future-price use."""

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

import json
import numpy as np
import pandas as pd
from research_etf_lowvol_rotation import OUT,RULES,plans,choose

def main():
 codes=list('ABCDEFG');days=pd.bdate_range('2019-01-01',periods=240);rng=np.random.default_rng(2026111301)
 px=pd.DataFrame(10*np.exp(np.cumsum(rng.normal(0,.01,(len(days),len(codes))),axis=0)),index=days,columns=codes)
 signals=days[[150,170,190,210]];base=pd.DataFrame({'signal':signals,'entry':days[[151,171,191,211]],'breadth':[.2,.2,.8,.2]})
 g=pd.DataFrame({'code':codes,'vol20':np.arange(1,8)/100}).set_index('code');second=g.copy();second.loc['A','vol20']=.08
 groups=[g,second,g,g];ids=np.array([[0,1,2,3,4],[1,2,3,4,5],[2,3,4,5,6],[0,1,2,3,4]],dtype=np.int32)
 weights=np.array([[.2]*5,[.2]*5,[.3,.25,.2,.15,.1],[.2]*5])
 full,w,_=plans(base,groups,px,ids,weights,codes,0,None,'unit_full')
 cold,_,_=plans(base,groups,px,ids,weights,codes,1,None,'unit_reset')
 keep=RULES.index('keep_valid')
 assert set(full[keep,1])==set(ids[0]) and set(cold[keep,0])==set(ids[1])
 assert np.all(full[:,2]==ids[2]) and np.all(w[:,2]==weights[2])
 assert np.all(full[:,3]==ids[3]) # transition into defense must not wait for parity
 forced=groups.copy();forced[1]=second.drop(index='A')
 result,_,_=plans(base,forced,px,ids,weights,codes,0,None,'unit_eligibility')
 assert np.all(result[:,1]!=0)
 p=['A','B','C','D','E'];original=['B','C','D','E','F']
 a,audit=choose(second,px,signals[1],p,original,'risk_cost20','unit_risk')
 altered=px.copy();altered.loc[altered.index>signals[1]]*=100
 b,_=choose(second,altered,signals[1],p,original,'risk_cost20','unit_changed_future')
 assert a==b and audit['risk_chosen']<=audit['risk_reference']+1e-12
 checks=dict(cold_reset_changes_stateful_first_basket=True,high_branch_immediate=True,high_to_low_immediate=True,ineligible_retention_forbidden=True,future_prices_do_not_change_choice=True)
 (OUT/'unit_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks,flush=True)

if __name__=='__main__':main()
