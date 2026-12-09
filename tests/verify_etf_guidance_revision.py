"""Boundary checks: valid version chains, same period and pre-signal information."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_guidance_revision import revision_pairs,OUT

def row(day,low,high,first='2020-01-01',period='20191231'):
    return dict(ts_code='000001.SZ',ann_date=day,end_date=period,first_ann_date=first,net_profit_min=low,net_profit_max=high)

def main():
    original=pd.DataFrame([row('20200101',100,120),row('20200110',150,170)])
    p,_=revision_pairs(original);assert len(p)==1 and p.iloc[0].state=='up' and p.iloc[0].clear=='up'
    assert np.isclose(p.iloc[0].revision,2*(160-110)/(160+110))
    same_date=pd.concat([original,pd.DataFrame([row('20200110',1,2)])],ignore_index=True)
    assert revision_pairs(same_date)[0].empty
    mismatch=original.copy();mismatch.loc[1,'first_ann_date']='20190101';assert revision_pairs(mismatch)[0].empty
    missing=original.copy();missing.loc[0,'first_ann_date']='20191201';assert revision_pairs(missing)[0].empty
    zero=pd.DataFrame([row('20200101',0,0),row('20200110',0,0)]);p0,_=revision_pairs(zero);assert p0.iloc[0].revision==0 and p0.iloc[0].state=='same'
    loss=pd.DataFrame([row('20200101',-200,-100),row('20200110',-100,-50)]);pl,_=revision_pairs(loss);assert pl.iloc[0].state=='up' and pl.iloc[0].clear=='overlap'
    different=original.copy();different.loc[1,'end_date']='20200331';assert revision_pairs(different)[0].empty
    extended=pd.concat([original,pd.DataFrame([row('20200201',180,200)])],ignore_index=True)
    pe,_=revision_pairs(extended);pd.testing.assert_frame_equal(p,pe.iloc[:1].reset_index(drop=True))
    events=pd.read_parquet(OUT/'events.parquet');assert (events.previous_announcement<events.announcement).all() and (events.entry>events.announcement).all()
    result=dict(first_version_required=True,lineage_required=True,same_period=True,conflicting_same_date_rejected=True,symmetric_change_correct=True,zero_denominator=True,loss_narrowing_not_sign_reversal=True,future_announcement_invariance=True,event_entry_after_announcement=True)
    (OUT/'unit_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
