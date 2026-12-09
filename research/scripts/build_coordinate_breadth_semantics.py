"""Rebuild original D/H cohort to recover early/late participation levels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_coordinate_meaning_effect_results'

def main():
    OUT.mkdir(exist_ok=True);p=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet');needed=p[['signal','period','sector','D','H']].drop_duplicates();mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');mem['start']=pd.to_datetime(mem.in_date);mem['finish']=pd.to_datetime(mem.out_date);store=AShareStore();rows=[]
    for year,u in needed.groupby(needed.signal.dt.year):
        d=store.bars(start=f'{year-1}-10-01',end=str(min(pd.Timestamp(f'{year}-12-31'),pd.Timestamp('2026-11-13')).date()),columns=['ts_code','date','close','pre_close','up_limit','down_limit','turnover_rate'])
        def wide(c):return d.pivot(index='date',columns='ts_code',values=c).sort_index()
        cl=wide('close');pr=wide('pre_close');up=wide('up_limit');dn=wide('down_limit');turn=wide('turnover_rate');cal=cl.index
        for signal,g in u.groupby('signal'):
            period=g.period.iloc[0];week=cal[(cal>=pd.Period(period,'W-FRI').start_time)&(cal<=signal)];a=cal.get_loc(week[0]);ratio=up.loc[signal]/pr.loc[signal]-1;tol=.005/pr.loc[signal]+.0001;band=((ratio-.1).abs()<=tol)|((ratio-.2).abs()<=tol);valid=band&up.loc[signal].gt(dn.loc[signal])&dn.loc[signal].gt(0)&pr.loc[signal].gt(0)
            m=mem[mem.start.lt(signal)&(mem.finish.isna()|mem.finish.gt(signal))];amb=m.groupby('ts_code').l1_code.nunique();m=m[~m.ts_code.isin(amb[amb>1].index)].drop_duplicates('ts_code');by=m.groupby('l1_code').ts_code.apply(list)
            for q in g.itertuples():
                codes=pd.Index(by[q.sector]).intersection(cl.columns);cc=codes[valid.reindex(codes).fillna(False)];known=cl.loc[week,cc].notna().all()&up.loc[week,cc].gt(dn.loc[week,cc]).all()&dn.loc[week,cc].gt(0).all();hit=((cl.loc[week,cc]*100).round()==(up.loc[week,cc]*100).round()).any();cc=cc[known&~hit];dayret=cl.loc[week,cc]/pr.loc[week,cc]-1;prior=turn.iloc[a-20:a][cc];base=prior.mean().where(prior.notna().sum()>=15);now=turn.loc[week,cc];h=np.log(now.mean().where(now.notna().all())/base).replace([np.inf,-np.inf],np.nan);good=dayret.notna().all()&h.notna();cc=cc[good];early=dayret.iloc[:2][cc].gt(0).mean().mean();late=dayret.iloc[-2:][cc].gt(0).mean().mean();assert np.isclose(late-early,q.D,atol=1e-12) and np.isclose(h[cc].median(),q.H,atol=1e-12)
                rows.append(dict(signal=signal,sector=q.sector,early_up=early,late_up=late,week_up=dayret[cc].gt(0).mean().mean(),D=q.D,H=q.H,peers=len(cc)))
        print('STOCK',year,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'breadth_levels.csv',index=False);print('COHORT_RECONSTRUCTED',len(rows))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
