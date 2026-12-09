"""Targeted audit: rights nonparticipation and post-end merger settlement, no new signals."""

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
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_weekly_stocks import load,simulate,metrics,engine_checks

ROOT=PROJECT_ROOT
PREV=ROOT/'research/results/research_monthly_lowturn_controls_results'
DATA=ROOT/'data/corporate_action_audit_20261104'
OUT=ROOT/'research/results/research_corporate_action_results'
RATIO=.5210

def nonparticipation(d):
    code='002142.SZ';ex=pd.Timestamp('2021-12-02')
    factor=d['adj_close'][code]/d['close'][code]
    before=factor.loc[:ex].dropna().iloc[-2];after=factor.loc[ex];jump=after/before
    result=dict(d)
    for name in ['adj_close','adj_open']:
        result[name]=d[name].copy();result[name].loc[ex:,code]/=jump
        np.testing.assert_allclose(result[name].loc[:'2021-12-01',code],d[name].loc[:'2021-12-01',code],equal_nan=True)
    # Future purchases have the same entry-to-exit returns after rescaling.
    np.testing.assert_allclose(result['adj_close'].loc[ex:,code].pct_change(fill_method=None),d['adj_close'].loc[ex:,code].pct_change(fill_method=None),equal_nan=True)
    # Adjusted units held across this event must now preserve pre-event raw share count.
    old_units=1/(before*38.88)
    corrected=old_units*result['adj_close'].at[ex,code]
    np.testing.assert_allclose(corrected,36.62/38.88,rtol=1e-10)
    return result,dict(code=code,ex_date=str(ex.date()),factor_before=before,factor_after=after,removed_jump=jump,policy='do not subscribe; no external cash; retain original raw shares')

def open_positions(d,t,buy):
    positions={}
    for r in t.itertuples():
        if r.side=='buy':positions[r.code]={'units':r.value/(1+buy)/d['adj_open'].at[r.date,r.code],'entry':r.date}
        elif r.side=='sell':del positions[r.code]
    return positions

def deferred_episodes(t,h,dates):
    rows=[];active={}
    for r in t.itertuples():
        if r.side=='buy':
            due=h[h.entry.eq(r.date)&h.code.eq(r.code)].exit.iloc[0]
            active[r.code]={'entry':r.date,'due':due,'defers':0,'reasons':set()}
        elif r.side=='defer_sell':
            active[r.code]['defers']+=1;active[r.code]['reasons'].add(r.reason)
        elif r.side=='sell':
            a=active.pop(r.code)
            if a['defers']:rows.append([r.code,a['entry'],a['due'],r.date,a['defers'],';'.join(sorted(a['reasons'])),False])
    for code,a in active.items():rows.append([code,a['entry'],a['due'],pd.NaT,a['defers'],';'.join(sorted(a['reasons'])),True])
    return rows

def tail(d,l,t,buy,sell):
    pending=open_positions(d,t,buy)
    assert set(pending).issubset({'601059.SH'})
    last=l.iloc[-1];cash=last.wealth*last.cash_weight;oldvalue=0;shares=0
    if pending:
        code='601059.SH';last_raw=d['close'][code].loc[:last.date].dropna().iloc[-1]
        last_adj=d['adj_close'][code].loc[:last.date].dropna().iloc[-1]
        oldvalue=pending[code]['units']*last_adj;rawshares=oldvalue/last_raw;shares=rawshares*RATIO
        np.testing.assert_allclose(cash+oldvalue,last.wealth)
    daily=pd.read_parquet(DATA/'601995.SH_daily.parquet');daily['date']=pd.to_datetime(daily.trade_date);daily=daily.set_index('date').sort_index()
    limits=pd.read_parquet(DATA/'601995.SH_stk_limit.parquet');limits['date']=pd.to_datetime(limits.trade_date);limits=limits.set_index('date').sort_index()
    rows=[];events=[];previous=last.wealth;active=bool(pending)
    for date,lim in limits.loc[limits.index>last.date].iterrows():
        value=0;stale=0
        if active:
            if date<pd.Timestamp('2026-10-19'):value=oldvalue;stale=1
            else:
                quote=daily.close.loc[:date].dropna().iloc[-1]
                value=shares*quote;stale=int(date not in daily.index)
            if date>=pd.Timestamp('2026-10-29'):
                valid=date in daily.index and daily.at[date,'vol']>0 and daily.at[date,'close']>lim.down_limit+.005
                if valid:
                    value=shares*daily.at[date,'close'];fee=value*sell;cash+=value-fee
                    events.append([date,'601995.SH','sell_converted',value,fee]);active=False;value=0;stale=0
                else:events.append([date,'601995.SH','defer_converted',value,0])
        wealth=cash+value
        rows.append([date,wealth,wealth/previous-1,cash/wealth,int(active),stale]);previous=wealth
    a=pd.DataFrame(rows,columns=['date','wealth','return','cash_weight','positions','stale_positions'])
    return a,events,dict(old_value=oldvalue,converted_shares=shares)

def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,_=load();fixed,rights=nonparticipation(d)
    h=pd.read_parquet(PREV/'planned_holdings.parquet');old=pd.read_csv(PREV/'summary.csv')
    episodes=[];summary=[];ledgers=[];settlements=[];detail=[];original_checks=[]
    for cost,buy,sell in [(20,.0005,.0015),(30,.001,.002)]:
        for name,g in h.groupby('strategy'):
            original,ot=simulate(d,dates,g,buy,sell)
            oldrow=old[old.strategy.eq(name)&old.roundtrip_bps.eq(cost)].iloc[0]
            np.testing.assert_allclose(metrics(original),oldrow[['cagr','annual_vol','max_drawdown','wealth']].to_numpy(dtype=float),rtol=1e-10)
            l,t=simulate(fixed,dates,g,buy,sell)
            for row in deferred_episodes(t,g,dates):episodes.append([name,cost]+row)
            a,events,conversion=tail(fixed,l,t,buy,sell)
            # A later settlement must not rewrite the original test-end NAV.
            full=pd.concat([l,a],ignore_index=True);np.testing.assert_allclose(full.loc[full.date.le(l.date.max()),'wealth'],l.wealth)
            for event in events:settlements.append([name,cost]+event)
            for basis,ledger in [('old_adjusted_model',original),('rights_nonparticipation',l),('settlement_tail',full[full.date.le('2026-10-30')])]:
                summary.append([name,cost,basis,str(ledger.date.iloc[-1].date())]+metrics(ledger))
            detail.append([name,cost,rights['removed_jump'],l.wealth.iloc[-1]-original.wealth.iloc[-1],conversion['old_value'],conversion['converted_shares']])
            if cost==20:
                t.to_parquet(OUT/f'corrected_trades_{name}.parquet',index=False)
                full['strategy']=name;full['roundtrip_bps']=cost;ledgers.append(full)
    pd.DataFrame(episodes,columns=['strategy','roundtrip_bps','code','entry','due','actual_exit','deferred_sessions','reasons','unresolved_at_sep30']).to_csv(OUT/'deferred_episodes.csv',index=False)
    s=pd.DataFrame(summary,columns=['strategy','roundtrip_bps','basis','end','cagr','annual_vol','max_drawdown','wealth']);s.to_csv(OUT/'summary.csv',index=False)
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/'daily_ledger.parquet',index=False)
    se=pd.DataFrame(settlements,columns=['strategy','roundtrip_bps','date','code','event','value','fee']);se.to_csv(OUT/'conversion_settlement.csv',index=False)
    assert se[se.event.eq('sell_converted')].date.eq(pd.Timestamp('2026-10-30')).all()
    assert se[se.event.eq('defer_converted')].date.eq(pd.Timestamp('2026-10-29')).all()
    pd.DataFrame(detail,columns=['strategy','roundtrip_bps','rights_factor_jump','rights_nav_change_sep30','cinda_value_sep30','converted_raw_shares']).to_csv(OUT/'event_effects.csv',index=False)
    manifest=json.loads((DATA/'download_manifest.json').read_text(encoding='utf8'))
    audit={'scope':'seven prior strategies; deferred exits only, not an audit of all corporate actions',
        'rights':rights,'conversion':{'old':'601059.SH','new':'601995.SH','ratio':RATIO,'record_date':'2026-10-16','delist_date':'2026-10-19','tradable_date':'2026-10-29','actual_assumed_sale':'2026-10-30',
          'valuation':'old last quote throughOct16; fromOct19 converted-share claim using current/last CICC close; no sale beforeOct29',
          'policy':'ordinary unrestricted public shares; no dissenting-shareholder cash option; fractional shares retained as research approximation'},
        'sources':manifest,'checks':['old metrics reproduced for every strategy and20/30bp','rights event raw-share conservation','post-event new-purchase return invariance','no future settlement backfill intoSep30','Oct29 lower-limit exit deferred untilOct30'],
        'limitations':['October is settlement-only tail, no new October portfolio; not new out-of-sample alpha','No-share-subscription scenario, not reconstruction of actual investor instructions',
          'Cash dividends, taxes, other rights/corporate actions, lot sizes and impact remain incompletely modeled','Tradable Oct29 date announced Oct27; ratio publicly confirmed before conversion; no use to rerank prior holdings']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
