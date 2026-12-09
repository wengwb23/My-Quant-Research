"""Offline order sizing. Inputs are hypothetical or user-supplied; never sends orders."""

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

import argparse,json,math
from pathlib import Path
def plan(weights,positions,quotes,cash,lot,fee):
    if not (cash>=0 and lot>0 and 0<=fee<1 and all(0<=w<=1 for w in weights.values()) and sum(weights.values())<=1+1e-9):
        raise ValueError("Invalid cash, lot, fee or target weights")
    codes=sorted(set(weights)|set(positions))
    if any(c not in quotes or not math.isfinite(quotes[c]) or quotes[c]<=0 for c in codes):
        raise ValueError("Every current or target position needs a positive reference price")
    if any(n<0 or n%lot for n in positions.values()):
        raise ValueError("This simulator requires current holdings in whole configured lots")
    nav=cash+sum(positions.get(c,0)*quotes[c] for c in codes)
    targets={c:math.floor(nav*weights.get(c,0)/quotes[c]/lot)*lot for c in codes}
    orders=[]
    for c in codes:
        n=positions.get(c,0)-targets[c]
        if n>0:
            cash+=n*quotes[c]*(1-fee);orders.append(dict(code=c,side='sell',shares=n,reference_price=quotes[c]))
    for c in codes:
        n=min(targets[c]-positions.get(c,0),math.floor(cash/(quotes[c]*(1+fee))/lot)*lot)
        if n>0:
            cash-=n*quotes[c]*(1+fee);orders.append(dict(code=c,side='buy',shares=n,reference_price=quotes[c]))
    return dict(mode='simulation_only',reference_nav=nav,estimated_cash_after=cash,orders=orders)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');a=p.parse_args()
    print(json.dumps(plan(**json.loads(Path(a.input).read_text(encoding='utf-8-sig'))),indent=2))
