"""Future outcomes cannot change phase labels; missing market days break history."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_phases import phases
from validate_limitup_phase_mechanism import contrast

def main():
    days=pd.bdate_range('2024-01-01',periods=8)
    p=pd.DataFrame(dict(date=days,sector='S',row=np.arange(8),density=[0.,0.,0.,.1,.2,.01,.01,.01],peer_up0=[.5,.5,.5,.5,.8,.1,.1,.1],heat=['cold']*3+['hot','hot','cold','cold','cold'],peer_next5=np.zeros(8)))
    a=phases(p,days,3).set_index('date')
    assert a.at[days[3],'phase']=='new_heat'
    assert a.at[days[4],'phase']=='expanding'
    assert a.at[days[5],'phase']=='fading'
    assert np.isclose(a.at[days[4],'delta_q'],.2-.1/3)
    q=p.copy();q['peer_next5']=np.arange(8)*100
    assert phases(q,days,3).phase.equals(phases(p,days,3).phase)
    q=p[p.date.ne(days[2])]
    assert phases(q,days,3).set_index('date').at[days[3],'phase']=='unknown'
    q=p.copy();q.loc[q.date.gt(days[4]),['density','peer_up0']]=999
    b=phases(q,days,3).set_index('date')
    assert a.loc[:days[4],'phase'].equals(b.loc[:days[4],'phase'])
    d=pd.DataFrame(dict(date=np.repeat(days[:2],4),phase=['expanding','expanding','other','other']*2,peer_next5=[1.,3.,5.,7.,2.,np.nan,6.,8.]))
    v=contrast(d,'expanding','peer_next5',2)
    assert len(v)==1 and v.iloc[0]==-4
    v=contrast(d,'expanding','peer_next5',1)
    assert len(v)==2 and v.iloc[1]==-5
    print('PASS: strict prior windows; startup/expansion/fading; missing session not skipped; no future outcome leakage')

if __name__=='__main__':main()
