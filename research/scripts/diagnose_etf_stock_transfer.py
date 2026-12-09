"""Check stock factor information within industries and across frozen ETF states."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import project_paths  # sets project import paths
from a_share_store import STORE
from etf_review_candidate import gold_universe

R=ROOT/'research/results'
OUT=R/'research_etf_stock_transfer'


def build():
    s=pd.read_parquet(R/'research_monthly_peer_turnover_results/scored_panel.parquet')
    fields=['ts_code','date','circ_mv']
    s=s[s.signal.ge('2020-01-02')].copy()
    mv=STORE.bars(codes=sorted(s.code.unique()),start=str(s.signal.min().date()),
                  end=str(s.signal.max().date()),columns=fields)
    mv=mv[mv.date.isin(s.signal)&mv.circ_mv.gt(0)].rename(columns={'ts_code':'code','date':'signal'})
    s=s.merge(mv,on=['code','signal'],how='left',validate='one_to_one')
    h=pd.read_parquet(ROOT/'etf_personal_backtest_results/20200101_e007_100000/holdings.parquet')
    h=h[h.entry.dt.to_period('M').eq(h.signal.dt.to_period('M')+1)]
    h['month']=h.entry.dt.to_period('M')
    gold=gold_universe(ROOT/'data/etf_full_history_2010')
    state=h.groupby('month').code.apply(lambda v:'gold' if v.isin(gold.index).any() else 'high')
    s['month']=s.entry.dt.to_period('M')
    s['state']=s.month.map(state).fillna('cash')
    return s


def compare(s):
    labels=['circ_mv','turn20','ret20','relative_event_balance','forward_month']
    q=s.dropna(subset=labels).copy()
    q['low_turn']=-q.turn20
    signs=[]
    for (month,industry),g in q.groupby(['month','industry']):
        if len(g)<8:
            continue
        ranks=g[['circ_mv','low_turn','ret20','relative_event_balance']].rank(pct=True)
        for factor,controls in [('low_turn',['circ_mv','ret20']),
                               ('ret20',['circ_mv','low_turn']),
                               ('relative_event_balance',['circ_mv','low_turn','ret20'])]:
            x=np.column_stack([np.ones(len(g)),ranks[controls]])
            f=ranks[factor]
            z=f-x@np.linalg.lstsq(x,f,rcond=None)[0]
            for name,score in [('raw',f),('controlled',z)]:
                if score.max()-score.min()<1e-10:
                    continue
                high=g.loc[score>score.median()+1e-10,'forward_month']
                low=g.loc[score<score.median()-1e-10,'forward_month']
                if min(len(high),len(low))<2:
                    continue
                signs.append(dict(month=month,industry=industry,state=g.state.iloc[0],factor=factor,mode=name,
                                  n=len(g),high=high.mean(),low=low.mean(),spread=high.mean()-low.mean()))
    return pd.DataFrame(signs)


def summary(d):
    by=d.groupby(['factor','mode','state','month'])[['high','low','spread']].mean().reset_index()
    rows=[]
    for label,frame in [('all',by),*list(by.groupby('state'))]:
        for (factor,mode),g in frame.groupby(['factor','mode']):
            blocks=[a.spread.to_numpy() for _,a in g.groupby(g.month.dt.asfreq('Q'))]
            ci=[np.nan,np.nan]
            if len(blocks)>=5:
                ids=np.random.default_rng(571).integers(len(blocks),size=(4000,len(blocks)))
                sums=np.array([v.sum() for v in blocks]); cnt=np.array([len(v) for v in blocks])
                ci=np.quantile(sums[ids].sum(1)/cnt[ids].sum(1),[.025,.975])
            rows.append(dict(state=label,factor=factor,mode=mode,months=len(g),spread=g.spread.mean(),
                             high=g.high.mean(),low=g.low.mean(),low_ci=ci[0],high_ci=ci[1]))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    s=build()
    d=compare(s)
    stats=summary(d)
    d.to_csv(OUT/'同行业配对明细.csv',index=False,encoding='utf-8-sig')
    stats.to_csv(OUT/'市场状态与个股因子.csv',index=False,encoding='utf-8-sig')
    print('pool',len(s),s.code.nunique(),s.industry.nunique(),'size_coverage',s.circ_mv.notna().mean(),
          'months',s.groupby('state').month.nunique().to_dict(),flush=True)
    print(stats.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
