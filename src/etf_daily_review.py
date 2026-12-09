"""Download end-of-day ETF data and produce review-only monthly targets."""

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

import argparse
import json
import os
import re
import sys
import time
import webbrowser
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_etf_residual import frames
from etf_strategy_weights import RANK_WEIGHTS_5, EQUAL_WEIGHTS
from etf_review_dashboard import COMPARISON_SESSIONS, render_dashboard, status_page
from etf_review_dashboard import STRATEGIES, state_distance, trade_instructions, weekly_check_notice
from etf_review_candidate import (
    candidate_target, e007_weights, e007_gold_exit, gold_history, gold_signal, gold_universe, weekly_exits,
)

ROOT = PROJECT_ROOT
DATA = ROOT / 'data/etf_broad_validation'
OUTPUT = ROOT / 'etf_daily_output'
CACHE = ROOT / 'data/etf_daily_updates'
EXPANSION = DATA / 'coverage_expansion'
PROXIES = ['510300.SH', '510500.SH']
CATEGORIES = set('consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split())
# Preserve the order of filtering and deduplication used in the corrected backtest.
ORIGINAL_EXCLUDE = r'港|海外|纳斯达克|纳指|标普|日经|美国|日本|法国|德国|印度|越南|全球|欧洲|新加坡|亚太|原油|豆粕|商品|期货|上海金'
EXTRA_EXCLUDE = r'QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境'

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)

def atomic_text(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(value,encoding='utf8')
    temp.replace(path)

def review(target, previous, quotes, account, today, meta):
    """Describe target changes separately from changes to actual positions."""
    weights={x['code']:x['target_weight'] for x in target['targets']}
    prior={x['code'] for x in previous['targets']} if previous else None
    changes=None if prior is None else dict(add=sorted(set(weights)-prior),remove=sorted(prior-set(weights)),retain=sorted(prior&set(weights)))
    detail=None
    if account is not None:
        pos={c:n for c,n in account['positions'].items() if n!=0}
        if any(type(n) is not int or n<0 for n in pos.values()):raise ValueError('positions must contain nonnegative integer share counts')
        cash=float(account['cash'])
        if not np.isfinite(cash) or cash<0:raise ValueError('cash must be finite and nonnegative')
        date=pd.Timestamp(account['date'])
        if date>today:raise ValueError('Account snapshot date is in the future')
        codes=sorted(set(weights)|set(pos))
        price=quotes.reindex(codes)
        missing=price.index[~(np.isfinite(price)&price.gt(0))].tolist()
        if missing:
            detail=dict(status='missing_reference_prices',codes=missing)
        else:
            nav=cash+sum(pos.get(c,0)*price[c] for c in codes)
            if nav<=0:raise ValueError('Account has no positive assets')
            items=[]
            for c in codes:
                value=float(pos.get(c,0)*price[c]);want=nav*weights.get(c,0.)
                action='清出' if c not in weights else '新增' if c not in pos else '减持' if value>want+.01 else '增持' if value<want-.01 else '持有'
                items.append(dict(code=c,name=str(meta.at[c,'name']) if c in meta.index else c,action=action,
                                  actual_weight=value/nav,target_weight=weights.get(c,0.),reference_value_difference=want-value))
            detail=dict(status='reference_only',snapshot_date=str(date.date()),same_day=date==today,items=items)
    return changes,detail

def render_review(t):
    lines=['# E007 · 双席择势｜每日复核','',
           f"行情截至 {t['data_date']} · 信号日 {t['signal_date']} · 下次月度调仓 {t.get('next_rebalance_date') or '待交易日历确认'}",'']
    if t.get('data_notice'):
        lines.extend([f"**{t['data_notice']}**",''])
    lines.extend([*state_distance(t), ''])
    if t.get('e007_weekly_check'):
        lines.extend([t['e007_weekly_check'], ''])
    for key, name in STRATEGIES:
        if key == 'e007':
            lines.extend([f'## {name}｜交易复核', '', *trade_instructions(t, key), ''])
        else:
            lines.extend([f'## {name}｜本月对照', ''])
        model=t.get(key)
        if model:
            exited={code for e in model.get('exits', []) if e['date']<=t['data_date'] for code in e['codes']}
            live=[row for row in model['targets'] if row['code'] not in exited]
            lines.extend(f"- {row['code']} {row['name']}，计划权重 {row['target_weight']:.0%}" for row in live)
            cash=1-sum(row['target_weight'] for row in live)
            if cash>1e-6:
                lines.append(f'- 现金 {cash:.0%}')
        elif key != 'e007':
            lines.append(t.get(f'{key}_error', '本期信号暂不可用。'))
        lines.append('')
    lines.append('脚本仅生成交易复核与模拟净值。')
    return '\n'.join(lines)+'\n'


def apply_target_weights(target):
    weights=RANK_WEIGHTS_5 if target['branch']=='persistent_strength' else EQUAL_WEIGHTS
    for row,weight in zip(target['targets'],weights,strict=True):
        row['target_weight']=weight
    target['weight_policy']='rank_tilt_5'

def select(panel, meta, signal, *, include_betas=False, include_representatives=False):
    """Compute only current/past features. Does not require a future exit quote."""
    dates = pd.DatetimeIndex(sorted(panel.loc[panel.date.le(signal),'date'].unique()))[-253:]
    p = panel.loc[panel.date.isin(dates)]
    px = p.pivot(index='date', columns='ts_code', values='adj_close').sort_index().tail(253)
    if len(px) < 253 or px.index[-1] != signal or px.loc[signal, PROXIES].isna().any():
        raise ValueError('Missing signal-date benchmark data or insufficient history')
    r = px.pct_change(fill_method=None)
    m = r[PROXIES[0]]
    factors = pd.DataFrame({'market':m, 'size':r[PROXIES[1]]-m})
    turn = p.pivot(index='date', columns='ts_code', values='turnover_quality_proxy_pct').reindex_like(px)
    amounts = p.pivot(index='date', columns='ts_code', values='amount').reindex_like(px).tail(20)
    amt = amounts.mean().where(amounts.count()==20)
    ff = frames(px,turn)
    text = meta.name.fillna('')+' '+meta.benchmark.fillna('')
    eligible = meta[meta.fund_type.eq('股票型') & ~text.str.contains(ORIGINAL_EXCLUDE)]
    bench = px[PROXIES]
    recent = px.iloc[-1]/px.iloc[-21]-1
    prior = px.iloc[-21]/px.iloc[-41]-1
    mr = bench.iloc[-1]/bench.iloc[-21]-1
    mp = bench.iloc[-21]/bench.iloc[-41]-1
    rows=[]
    for code,row in eligible.iterrows():
        if code not in px or not px.at[signal,code]>0 or px[code].tail(252).count()<240 or not amt[code]>=5000:
            continue
        if not all(np.isfinite(v.at[signal,code]) for v in ff.values()):
            continue
        fit=factors.assign(y=r[code]).tail(252).dropna()
        short=fit.loc[fit.index>=px.index[-60]]
        if len(fit)<200 or len(short)<50:
            continue
        beta=lambda a:np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[['market','size']]]),a.y,rcond=None)[0][1:]
        bm,bs=.5*beta(fit)+.5*beta(short)
        now=recent[code]-bm*mr.iloc[0]-bs*(mr.iloc[1]-mr.iloc[0])
        old=prior[code]-bm*mp.iloc[0]-bs*(mp.iloc[1]-mp.iloc[0])
        adj5=px.iloc[-1][code]/px.iloc[-6][code]-1-bm*(bench.iloc[-1,0]/bench.iloc[-6,0]-1)-bs*(bench.iloc[-1,1]/bench.iloc[-6,1]-bench.iloc[-1,0]/bench.iloc[-6,0])
        if not np.isfinite(now) or not np.isfinite(adj5):
            continue
        rows.append(dict(code=code,name=row['name'],category=row.category_proxy,benchmark=re.sub(r'[\s×*%]|收益率|收益','',str(row.benchmark)),
                         amount20=float(amt[code]),vol20=float(ff['vol20'].at[signal,code]),return20=float(recent[code]),
                         adjusted20=float(now),prior_adjusted20=float(old) if np.isfinite(old) else None))
        if include_betas:
            rows[-1].update(beta_market=float(bm), beta_size=float(bs))
        if include_representatives:
            rows[-1]['prior_return20'] = float(prior[code])
    b=pd.DataFrame(rows)
    if b.empty:raise ValueError('No qualifying ETF')
    b=b.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('benchmark')
    if len(b)<10:raise ValueError('Fewer than 10 qualifying distinct benchmarks')
    extra=text.str.contains(EXTRA_EXCLUDE,case=False,regex=True)
    b=b[b.category.isin(CATEGORIES)&~b.code.isin(meta.index[extra])].drop_duplicates('category').copy()
    if len(b)<5:raise ValueError('Fewer than five qualifying industry representatives')
    breadth=float(b.return20.gt(0).mean())
    b['persistent']=b.adjusted20.gt(b.adjusted20.median())&b.prior_adjusted20.gt(b.prior_adjusted20.median())
    low=b.sort_values(['vol20','code'])
    chosen=(pd.concat([b[b.persistent].sort_values(['adjusted20','vol20','code'],ascending=[False,True,True]),low[~low.persistent]]) if breadth>=.7 else low).head(5).copy()
    chosen['target_weight']=.2
    result = {'signal_date':str(signal.date()),'breadth':breadth,'representatives':len(b),
            'branch':'persistent_strength' if breadth>=.7 else 'low_volatility',
            'targets':json.loads(chosen.to_json(orient='records'))}
    if include_representatives:
        result['research_representatives'] = json.loads(b.to_json(orient='records'))
    return result

def daily_response(api, endpoint, day, cap, *, allow_empty=False, **kwargs):
    """An unpublished share observation is distinct from invalid/truncated data."""
    for attempt in range(3):
        try:
            frame=api.query(endpoint,trade_date=day,**kwargs)
            if frame.empty:
                if allow_empty:
                    columns=kwargs.get('fields','ts_code,trade_date,fd_share').split(',')
                    return pd.DataFrame({c:pd.Series(dtype='float64' if c=='fd_share' else 'object') for c in columns})
                raise ValueError(f'{endpoint}: no records returned for {day}')
            if len(frame)>=cap:
                raise ValueError(f'{endpoint}: response reaches row limit {cap} on {day}')
            if not {'ts_code','trade_date'}.issubset(frame.columns):
                raise ValueError(f'{endpoint}: missing code/date columns on {day}')
            if not frame.trade_date.astype(str).eq(day).all():
                raise ValueError(f'{endpoint}: wrong-date response on {day}')
            if frame.ts_code.duplicated().any():
                raise ValueError(f'{endpoint}: duplicate symbols on {day}')
            return frame
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)


def download(api, date, meta):
    day=date.strftime('%Y%m%d')
    dfile=CACHE/f'{day}_prices.parquet';sfile=CACHE/f'{day}_shares.parquet'
    cached=pd.read_parquet(dfile) if dfile.exists() else None
    shares_cached=pd.read_parquet(sfile) if sfile.exists() else None
    expected=meta.status.eq('L')&pd.to_datetime(meta.list_date,errors='coerce').le(date)
    cached_complete=(cached is not None and set(meta.index[expected]).issubset(cached.ts_code))
    # An empty share cache must be retried on later runs, not treated as permanent coverage.
    if cached_complete and shares_cached is not None and (api is None or not shares_cached.empty):
        return cached,shares_cached
    codes=sorted(meta.index)
    def query(endpoint, cap, **kw):
        return daily_response(api,endpoint,day,cap,**kw)
    raw=query('fund_daily',5000) if not cached_complete else cached
    d=raw[raw.ts_code.isin(codes)].copy()
    expected=meta.status.eq('L')&pd.to_datetime(meta.list_date,errors='coerce').le(date)
    if not set(PROXIES).issubset(d.ts_code) or len(d)<.95*expected.sum():
        raise ValueError(f'{day}: incomplete price coverage ({len(d)}/{expected.sum()})')
    def batched(endpoint,fields,allow_empty=False):
        chunks=[query(endpoint,2000,allow_empty=allow_empty,ts_code=','.join(codes[i:i+180]),fields=fields) for i in range(0,len(codes),180)]
        populated=[part for part in chunks if not part.empty]
        t=pd.concat(populated,ignore_index=True) if populated else chunks[0]
        if t.ts_code.duplicated().any():raise ValueError(f'{endpoint}: duplicate symbols across batches')
        if not set(t.ts_code).issubset(codes):raise ValueError(f'{endpoint}: unexpected symbols in response')
        return t
    if not cached_complete:
        adj=batched('fund_adj','ts_code,trade_date,adj_factor')
        d=d.merge(adj,on=['ts_code','trade_date'],how='left',validate='one_to_one')
    shares=batched('fund_share','ts_code,trade_date,fd_share',allow_empty=True)
    if not shares.empty:
        shares['fd_share']=pd.to_numeric(shares.fd_share,errors='coerce')
        if not shares.fd_share.ge(0).all():raise ValueError(f'fund_share: invalid share amounts on {day}')
    if not (d.adj_factor.gt(0)&d.close.gt(0)).all():raise ValueError(f'{day}: missing adjustment factors or invalid prices')
    d['date']=date;d['adj_close']=d.close*d.adj_factor
    for path,frame in [(sfile,shares),(dfile,d)]:
        tmp=path.with_suffix('.tmp');frame.to_parquet(tmp,index=False);tmp.replace(path)
    atomic_json(CACHE/f'{day}_quality.json',dict(price_date=str(date.date()),price_rows=len(d),
        share_date=str(date.date()) if not shares.empty else None,share_rows=len(shares),
        share_status='not_published' if shares.empty else 'available'))
    return d,shares

def update(api, base, meta, days):
    if not len(days):return base
    prices=[];shares=[]
    for day in days:
        d,s=download(api,day,meta);prices.append(d);shares.append(s)
    print(f'行情已核对：{len(days)} 个交易日，最新 {days[-1].date()}（{len(prices[-1])} 只 ETF）。', flush=True)
    new=pd.concat(prices,ignore_index=True);snew=pd.concat(shares,ignore_index=True)
    calendar=pd.DatetimeIndex(sorted(set(base.date)|set(days)))
    chunks=[]
    for code,g in new.groupby('ts_code'):
        # Parquet caches may use millisecond timestamps; as-of keys must share a unit.
        g=g.copy();g['date']=pd.to_datetime(g.date).astype('datetime64[ns]')
        share_path=DATA/'raw'/f'{code}_fund_share.parquet'
        if not share_path.exists():
            share_path=EXPANSION/'raw'/share_path.name
        old=pd.read_parquet(share_path)
        sources=[frame[['trade_date','fd_share']].astype({'fd_share':'float64'})
                 for frame in (old,snew[snew.ts_code.eq(code)]) if not frame.empty]
        if not sources:
            chunks.append(g.assign(turnover_quality_proxy_pct=np.nan))
            continue
        s=pd.concat(sources,ignore_index=True)
        s=s.assign(record=pd.to_datetime(s.trade_date.astype(str),format='%Y%m%d').astype('datetime64[ns]')).sort_values('record').drop_duplicates('record',keep='last')
        g=pd.merge_asof(g.sort_values('date'),s[['record','fd_share']],left_on='date',right_on='record',allow_exact_matches=False)
        age=calendar.searchsorted(g.date)-calendar.searchsorted(g.record)
        g['turnover_quality_proxy_pct']=(g.vol/g.fd_share.where(g.fd_share.gt(0))).where(g.record.notna()&(age<=5))
        g['turnover_share_age_sessions']=age
        chunks.append(g)
    return pd.concat([base,pd.concat(chunks,ignore_index=True)],ignore_index=True)

def benchmark_close(panel, latest, api=None):
    sessions=pd.DatetimeIndex(panel.loc[panel.date.le(latest),'date'].unique()).sort_values()[-COMPARISON_SESSIONS:]
    cache=CACHE/f'{latest:%Y%m%d}_index_000300.parquet'
    paths=list((ROOT/'data/industry/extension_index').glob('000300.SH_*.parquet'))
    if cache.exists():
        paths.append(cache)
    frames=[pd.read_parquet(path) for path in paths]

    def closes(parts):
        if not parts:
            return pd.Series(index=sessions,dtype=float)
        raw=pd.concat(parts,ignore_index=True)
        raw['date']=pd.to_datetime(raw.trade_date.astype(str),format='%Y%m%d')
        return raw.drop_duplicates('date',keep='last').set_index('date').close.astype(float).reindex(sessions)

    prices=closes(frames)
    if api is None or prices.gt(0).all():
        return prices
    try:
        raw=api.query('index_daily',ts_code='000300.SH',
                      start_date=sessions[0].strftime('%Y%m%d'),end_date=latest.strftime('%Y%m%d'),
                      fields='ts_code,trade_date,close')
        if raw.empty or not raw.ts_code.eq('000300.SH').all() or raw.trade_date.duplicated().any():
            return prices
        prices=closes([*frames,raw])
        if prices.gt(0).all():
            temporary=cache.with_suffix('.tmp')
            raw.to_parquet(temporary,index=False)
            temporary.replace(cache)
    except (ValueError, RuntimeError, OSError):
        # The dashboard labels the benchmark ETF fallback when index data is incomplete.
        pass
    return prices

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--replay',help='Offline historical signal date YYYY-MM-DD')
    mode.add_argument('--as-of',help='Explicit historical data cutoff YYYY-MM-DD; never marked actionable')
    mode.add_argument('--cached',action='store_true',help='Render from verified local quotes and calendar, with historical trade notices')
    ap.add_argument('--account',type=Path,help='Optional JSON snapshot: date, cash, positions (share counts)')
    ap.add_argument('--open',action='store_true',help='Open the completed dashboard in the default browser')
    ap.add_argument('--shadow-dividend',action='store_true',help='Compatibility flag for dividend observation')
    args=ap.parse_args()
    historical = bool(args.as_of or args.cached)
    if args.shadow_dividend and (args.replay or historical):
        ap.error('--shadow-dividend only works with a current-data review')
    observe_dividend = args.shadow_dividend
    if not args.replay and not historical:
        atomic_json(OUTPUT/'latest_status.json',{'mode':'updating','action':'no_order'})
        atomic_text(OUTPUT/'今日复核.md','# ETF 每日复核\n\n数据更新中，暂不操作。\n')
        atomic_text(OUTPUT/'今日复核.html',status_page('数据更新中，暂不操作。'))
    meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    base=pd.read_parquet(DATA/'research_ready.parquet')
    coverage=None
    expanded_meta=meta
    if (EXPANSION/'manifest.json').exists():
        coverage=json.loads((EXPANSION/'manifest.json').read_text(encoding='utf8'))
        extra=pd.read_parquet(EXPANSION/'metadata.parquet').set_index('ts_code')
        added_history=pd.read_parquet(EXPANSION/'research_ready.parquet')
        assert not extra.index.intersection(meta.index).size
        assert set(added_history.ts_code).issubset(extra.index)
        assert added_history.date.max()<=base.date.max()
        expanded_meta=pd.concat([meta,extra])
        base=pd.concat([base,added_history],ignore_index=True)

    def signal_meta(signal):
        # Preserve the universe used for already completed historical month-end decisions.
        return expanded_meta if coverage and signal>pd.Timestamp(coverage['history_through']) else meta
    if args.replay:
        signal=pd.Timestamp(args.replay)
        target=select(base,signal_meta(signal),signal)
        apply_target_weights(target)
        target.update(mode='historical_replay',action='no_order')
        quotes=base.loc[base.date.eq(signal)].set_index('ts_code').close
        target['reference_closes']={r['code']:float(quotes[r['code']]) for r in target['targets']}
        dashboard_path=OUTPUT/f'replay_{signal:%Y%m%d}.html'
        atomic_text(dashboard_path,
                    render_dashboard(target,base,signal))
        print(json.dumps(target,ensure_ascii=False,indent=2))
        if args.open:
            open_dashboard(dashboard_path)
        return
    from datetime import datetime,timezone,timedelta
    now=datetime.now(timezone(timedelta(hours=8)))
    today=pd.Timestamp(now.date())
    cutoff=pd.Timestamp(args.as_of) if args.as_of else today-pd.Timedelta(days=int(now.hour<15))
    if cutoff>today:raise ValueError('Cutoff is in the future')
    CACHE.mkdir(parents=True,exist_ok=True)
    start=min(cutoff-pd.Timedelta(days=65),base.date.max()-pd.Timedelta(days=5))
    end=today+pd.Timedelta(days=40)
    api=None
    if args.cached:
        paths=(ROOT/'data/etf_full_history_2010/trade_calendar.parquet',
               ROOT/'research/results/research_current_gold_defense_results/补充交易日历.parquet')
        cal=pd.concat([pd.read_parquet(path) for path in paths if path.is_file()],ignore_index=True)
        cal=cal.drop_duplicates('cal_date',keep='last')
        cd=pd.to_datetime(cal.cal_date.astype(str),format='%Y%m%d')
        cached_dates=[pd.Timestamp(path.name[:8]) for path in CACHE.glob('????????_prices.parquet')
                      if (CACHE/f'{path.name[:8]}_shares.parquet').is_file()]
        cutoff=min(cutoff,max([base.date.max(),*cached_dates]))
        required=pd.date_range(base.date.max(),cutoff)
        if not required.isin(cd).all():
            raise ValueError('本地交易日历未覆盖全部缓存报价日期。')
    else:
        from tushare.pro.client import DataApi
        token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
        api=DataApi(token,timeout=30)
        cal=api.query('trade_cal',exchange='SSE',start_date=start.strftime('%Y%m%d'),end_date=end.strftime('%Y%m%d'))
        cd=pd.to_datetime(cal.cal_date)
        if not cd.is_unique or len(cd)!=(end-start).days+1 or cd.min()!=start or cd.max()!=end:
            raise ValueError('Trading calendar is incomplete')
    opens=pd.DatetimeIndex(sorted(cd[cal.is_open.astype(int).eq(1)]))
    latest=opens[opens<=cutoff][-1]
    data_notice='使用本地已核验行情，供历史复核。' if args.cached else None
    pending=opens[(opens>base.date.max())&(opens<=latest)]
    if not historical and latest==today and len(pending):
        try:
            download(api,latest,expanded_meta)
        except (ValueError, RuntimeError, OSError):
            latest=opens[opens<today][-1]
            pending=pending[:-1]
            data_notice=f'{today.date()} 已收盘，但未取得完整日线，暂显示 {latest.date()} 的数据。请稍后重跑。'
    panel=update(api,base,expanded_meta,pending)
    if latest not in set(panel.date):raise ValueError('Latest completed session unavailable')
    ends=[d for d,next_day in zip(opens[:-1],opens[1:],strict=True) if d<=latest and next_day.month!=d.month]
    if not ends:raise ValueError('No completed month-end')
    signal=ends[-1];entry=opens[opens>signal][0]
    if signal>base.date.max():
        selection_meta=signal_meta(signal)
        listed=selection_meta.status.eq('L')&pd.to_datetime(selection_meta.list_date,errors='coerce').le(signal)
        quoted=panel.loc[panel.date.eq(signal)&panel.close.gt(0),'ts_code']
        missing=sorted(set(selection_meta.index[listed])-set(quoted))
        if missing:
            raise ValueError(f'Month-end quote gaps require manual verification: {", ".join(missing)}')
    target=select(panel,signal_meta(signal),signal)
    target['entry_date']=str(entry.date())
    archive=OUTPUT/f'signal_{signal:%Y%m%d}.json'
    if not historical:
        if archive.exists():
            old=json.loads(archive.read_text(encoding='utf8'))
            if any(old.get(k)!=v for k,v in target.items()):
                raise ValueError('Recomputed month-end signal differs from locked archive; review required')
        else:
            atomic_json(archive,{**target,'mode':'locked_signal','action':'no_order'})
    # Keep the locked selection archive compatible with existing signals.
    apply_target_weights(target)
    quotes=panel[panel.date.eq(latest)].set_index('ts_code').close
    target['reference_closes']={r['code']:float(quotes[r['code']]) if r['code'] in quotes and pd.notna(quotes[r['code']]) else None for r in target['targets']}
    target.update(mode='review_only',entry_date=str(entry.date()),data_date=str(latest.date()),
                  action='review_for_scheduled_close' if not historical and today==entry and now.hour<15 else
                         'next_scheduled_review' if not historical and today<entry else 'no_order_today',
                  universe_size=len(signal_meta(signal)))
    target['trade_review'] = {
        'date': str((cutoff if historical else today).date()),
        'historical': historical,
        'before_close': not historical and now.hour < 15,
    }
    if coverage:
        target['coverage_expansion']={**coverage,'active_for_signal':signal_meta(signal) is expanded_meta}
    if data_notice:
        target['data_notice']=data_notice
    share_quality=CACHE/f'{latest:%Y%m%d}_quality.json'
    if share_quality.exists():
        quality=json.loads(share_quality.read_text(encoding='utf8'))
        target['share_data_status']=quality
        if quality.get('share_status')=='not_published':
            note='当日ETF份额暂未返回；换手指标仅使用此前5个交易日内的份额，超期留空。'
            target['data_notice']=' '.join(filter(None,[target.get('data_notice'),note]))
    review_day=cutoff if historical else today
    rebalance=[d for preceding,d in zip(opens[:-1],opens[1:],strict=True)
               if d>=review_day and preceding.month!=d.month and (historical or d>today or now.hour<15)]
    if not rebalance and not args.cached:
        raise ValueError('No next rebalance date in published calendar')
    target['next_rebalance_date']=str(rebalance[0].date()) if rebalance else None
    prev=select(panel,signal_meta(ends[-2]),ends[-2]) if len(ends)>=2 else None
    target['prior_active_targets']=prev['targets'] if prev and (review_day<entry or target['action']=='review_for_scheduled_close') else None
    account=json.loads(args.account.read_text(encoding='utf-8-sig')) if args.account else None
    target['assume_empty']=account is None
    target['target_changes'],target['account_review']=review(target,prev,quotes,account,review_day,expanded_meta)
    comparison = None
    gold = None
    target['threshold_observation'] = {'date': str(latest.date())}
    observation = target['threshold_observation']
    try:
        current = target if latest == signal else select(panel, signal_meta(latest), latest)
        observation.update(breadth=current['breadth'], representatives=current['representatives'])
    except (ValueError, KeyError):
        pass  # An unavailable observation never blocks the locked monthly target.
    try:
        gold = gold_universe(ROOT/'data/etf_full_history_2010')
        gold_panel = gold_history(ROOT/'data/etf_full_history_2010', CACHE/'gold', gold, latest, api)
        # Preserve the stock panel and its historical selection archive.
        gold_panel = gold_panel.loc[gold_panel.date.isin(panel.date)]
        comparison = pd.concat([gold_panel, panel], ignore_index=True).drop_duplicates(['date', 'ts_code'], keep='last')
        try:
            code, ret20, ret60 = gold_signal(comparison, gold, latest)
            observation.update(gold_code=code, gold20=ret20, gold60=ret60)
        except (ValueError, IndexError):
            pass
        model = select(panel, signal_meta(signal), signal, include_betas=True)
        apply_target_weights(model)
        candidate = candidate_target(model, comparison, gold)
        calendar = opens.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
        candidate_quotes = comparison.loc[comparison.date.eq(latest)].set_index('ts_code').close
        candidate_meta = pd.concat([expanded_meta, gold]).loc[lambda frame: ~frame.index.duplicated()]
        following = calendar[calendar.to_period('M') > entry.to_period('M')]
        stop = following[0] if len(following) else pd.Timestamp.max
        for key, rule in (('candidate', candidate), ('e007', e007_weights(candidate))):
            view = {k: rule[k] for k in ('branch', 'targets')}
            view['cash_weight'] = 1 - sum(row['target_weight'] for row in rule['targets'])
            exits = {}
            if rule['branch'] == 'industry':
                columns = PROXIES + [row['code'] for row in rule['targets']]
                adjusted = comparison.loc[comparison.ts_code.isin(columns)].pivot(
                    index='date', columns='ts_code', values='adj_close')
                exits = weekly_exits(rule, adjusted, calendar, entry, stop, latest)
            elif key == 'e007' and rule['branch'] == 'gold':
                code = rule['targets'][0]['code']
                close = comparison.loc[comparison.ts_code.eq(code)].set_index('date').adj_close
                event = e007_gold_exit(close, calendar, entry, latest)
                if event:
                    exits[event[1]] = [code]
            view['exits'] = [{'date': str(due.date()), 'codes': codes} for due,codes in sorted(exits.items())]
            target[key] = view
            if account is not None and review_day == entry and target['trade_review']['before_close']:
                _, target[f'{key}_account_review'] = review(
                    rule, None, candidate_quotes, account, review_day, candidate_meta)
        target['e007_weekly_check'] = weekly_check_notice(target, calendar, latest)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        for key, _ in STRATEGIES:
            target.pop(key, None)
            target[f'{key}_error'] = str(exc)
    if observe_dividend:
        target['dividend_shadow'] = {'status': '等待本期红利信号。'}
    def fetch_shadow_day(day):
        stamp = day.strftime('%Y%m%d')
        cache_file = CACHE/'dividend_shadow_quotes'/f'{stamp}.parquet'
        if cache_file.exists():
            return pd.read_parquet(cache_file)
        raw = daily_response(api, 'fund_daily', stamp, 5000)
        factors = daily_response(api, 'fund_adj', stamp, 5000)
        merged = raw.merge(factors[['ts_code', 'adj_factor']], on='ts_code', validate='one_to_one')
        merged = merged[merged.close.gt(0) & merged.adj_factor.gt(0)].copy()
        merged['date'] = day
        merged['adj_close'] = merged.close * merged.adj_factor
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(cache_file.with_suffix('.tmp'), index=False)
        cache_file.with_suffix('.tmp').replace(cache_file)
        return merged

    if observe_dividend and latest == signal and 'candidate' in target:
        from etf_dividend_shadow import capture
        try:
            gold_code, gold20, gold60 = gold_signal(comparison, gold, signal)
            path = capture(
                ROOT, OUTPUT/'dividend_shadow', signal, entry, candidate,
                dict(code=gold_code, ret20=gold20, ret60=gold60), panel.date, fetch_shadow_day,
            )
            print(f'红利接力信号已保存：{path}')
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            target['dividend_shadow']['status'] = f'本期快照未记录。{exc}'
            print(f'红利接力信号未记录：{exc}', file=sys.stderr)
    if observe_dividend:
        from etf_dividend_shadow import read_snapshot

        snapshot_path = OUTPUT/'dividend_shadow'/f'{signal:%Y%m%d}.json'
        if snapshot_path.exists():
            try:
                target['dividend_shadow'] = {'snapshot': read_snapshot(snapshot_path)}
                paper_path = snapshot_path.with_name(f'{snapshot_path.stem}_paper.json')
                if paper_path.exists():
                    target['dividend_shadow']['paper'] = json.loads(paper_path.read_text(encoding='utf8'))
            except (ValueError, OSError, KeyError) as exc:
                target['dividend_shadow']['status'] = f'本期快照不可读。{exc}'
    if observe_dividend:
        from etf_dividend_paper import evaluate_month, load_dividends, load_quotes
        from etf_dividend_shadow import read_snapshot

        full_calendar = opens.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
        archive = OUTPUT/'dividend_shadow'
        for snap_path in sorted(archive.glob('[0-9]'*8 + '.json'))[-2:]:
            try:
                snap = read_snapshot(snap_path)
                if pd.Timestamp(snap['planned_entry'])>latest:
                    continue
                paper_path = snap_path.with_name(f'{snap_path.stem}_paper.json')
                if paper_path.exists():
                    prior_paper = json.loads(paper_path.read_text(encoding='utf8'))
                    if prior_paper['closed'] or prior_paper['date'] == str(latest.date()):
                        continue
                paper_quotes = load_quotes(ROOT, snap, full_calendar, latest, panel, fetch_shadow_day)
                paper = evaluate_month(snap, paper_quotes, full_calendar, latest, load_dividends(ROOT))
                atomic_json(paper_path, paper)
                if snap_path == snapshot_path:
                    target['dividend_shadow']['paper'] = paper
            except (ValueError, OSError, KeyError, RuntimeError, StopIteration) as exc:
                if snap_path == snapshot_path:
                    target['dividend_shadow']['paper_error'] = str(exc)
                print(f'红利接力账本暂缓更新：{exc}', file=sys.stderr)
    rendered=render_review(target)
    dashboard = render_dashboard(target, panel, latest,
                                 comparison_panel=comparison, gold=gold, calendar=opens)
    archive_name = f'check_{latest:%Y%m%d}' if args.as_of else '今日复核'
    atomic_json(OUTPUT/(f'{archive_name}.json' if args.as_of else 'latest_status.json'), target)
    atomic_text(OUTPUT/f'{archive_name}.md',rendered)
    dashboard_path=OUTPUT/f'{archive_name}.html'
    atomic_text(dashboard_path,dashboard)
    print(rendered)
    if args.open:
        open_dashboard(dashboard_path)

def open_dashboard(path):
    path=path.resolve()
    try:
        if sys.platform=='win32':
            # Use Windows' file association so the browser receives the actual HTML file.
            os.startfile(str(path))
            return
        opened=webbrowser.open(path.as_uri())
    except (OSError, webbrowser.Error):
        opened=False
    if not opened:
        print(f'请手动打开看板：{path}',file=sys.stderr)

if __name__=='__main__':
    try:
        with threadpool_limits(limits=1):main()
    except Exception as exc:
        token=os.getenv('TUSHARE_TOKEN')
        tokenfile=ROOT/'token.txt'
        if not token and tokenfile.exists():token=tokenfile.read_text(encoding='utf8').strip()
        msg=str(exc).replace(token,'[REDACTED]') if token else str(exc)
        if not any(x.split('=')[0] in ('--replay','--as-of','--cached') for x in sys.argv[1:]):
            atomic_json(OUTPUT/'latest_status.json',{'mode':'blocked','action':'no_order','reason':msg})
            atomic_text(OUTPUT/'今日复核.md',f'# ETF 每日复核\n\n**暂停操作：{msg}**\n')
            dashboard_path=OUTPUT/'今日复核.html'
            atomic_text(dashboard_path,status_page(f'暂停操作：{msg}'))
            if '--open' in sys.argv[1:]:
                open_dashboard(dashboard_path)
        print(msg,file=sys.stderr);sys.exit(1)
