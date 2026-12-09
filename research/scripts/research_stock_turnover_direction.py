"""Industry-matched event test of daily abnormal turnover and relative returns."""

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
from research_weekly_stocks import load, ROOT
from research_context import hac

OUT=ROOT/'research/results/research_stock_turnover_direction_results'


def main():
    d,dates,_=load()
    members=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
    members=members.dropna(subset=['industry']).copy()
    key=['date','industry']
    def attach(name,wide):
        values=wide.rename_axis(index='date',columns='code').stack().rename(name)
        members[name]=values.reindex(pd.MultiIndex.from_frame(members[['date','code']])).to_numpy()
    turn=d['turn']
    attach('ratio',turn/turn.shift().rolling(20,min_periods=20).median().where(lambda x:x>0))
    attach('ret',d['adj_close'].pct_change(fill_method=None))
    members=members.dropna(subset=['ratio','ret']).copy()
    n=members.groupby(key).ret.transform('size')
    members=members[n.ge(8)].copy()
    peers=members.groupby(key)
    members['peer_ratio']=members.ratio/peers.ratio.transform('median').where(lambda x:x>0)
    members['rel']=members.ret-(peers.ret.transform('sum')-members.ret)/(peers.ret.transform('size')-1)
    members['direction']=np.where(members.rel>0,'up',np.where(members.rel<0,'down','flat'))
    members['magnitude']=pd.cut(members.rel.abs(),[0,.01,.025,.05,np.inf],include_lowest=True,labels=False)
    members['high']=members.ratio.ge(1.5)&members.peer_ratio.ge(1.5)
    members['normal']=members.ratio.between(.8,1.2)&members.peer_ratio.between(.8,1.2)
    # Exclude a next-session open at the upper limit from the buyable cohort.
    attach('buy',d['adj_open'].where(d['open'].lt(d['up_limit']-.00001)).shift(-1))
    reports=[]
    audit=[]
    for h in (5,10,20):
        sell=d['adj_close'].where(d['close'].gt(d['down_limit']+.00001)).shift(-h)
        attach('sell',sell)
        valid=members.buy.gt(0)&members.sell.gt(0)
        for (direction,high),g in members[members.high|members.normal].groupby(['direction','high']):
            audit.append((h,direction,high,len(g),int(valid.loc[g.index].sum())))
        g=members.loc[valid & (members.high|members.normal) & members.direction.ne('flat')].copy()
        g['future']=g.sell/g.buy-1
        grouped=g.groupby(key+['direction','magnitude','high'],observed=True).future.agg(['mean','size']).unstack('high')
        paired=grouped.dropna(subset=[('mean',True),('mean',False)]).copy()
        paired['spread']=paired[('mean',True)]-paired[('mean',False)]
        result=paired[['spread']].reset_index()
        result.columns=[c[0] if isinstance(c,tuple) else c for c in result.columns]
        result['horizon']=h
        reports.append(result)
    out=pd.concat(reports,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    out.to_parquet(OUT/'matched_cells.parquet',index=False)
    pd.DataFrame(audit,columns=['horizon','direction','high','events','usable_endpoints']).to_parquet(OUT/'quote_audit.parquet',index=False)
    daily=out.groupby(['date','direction','horizon']).spread.mean().reset_index()
    daily.to_parquet(OUT/'daily_spreads.parquet',index=False)
    print('dates',daily.date.min(),daily.date.max(),'stocks',members.code.nunique())
    for label,frame in [('all',daily),('pre2020',daily[daily.date.dt.year.lt(2020)]),('2020on',daily[daily.date.dt.year.ge(2020)])]:
        for (direction,h),g in frame.groupby(['direction','horizon']):
            print(label,direction,h,len(g),round(100*g.spread.mean(),3),round(hac(g.spread,h),2))
    print(daily.query('horizon==20').groupby([daily.date.dt.year,'direction']).spread.agg(['size','mean']).round(4))


if __name__=='__main__':
    main()
