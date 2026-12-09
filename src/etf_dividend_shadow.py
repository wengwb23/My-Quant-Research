"""Capture S002 red-dividend research signals before the next market open."""
from datetime import datetime, time, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

CHINA = timezone(timedelta(hours=8))
PROXIES = ['510300.SH', '510500.SH']
FIELDS = ['date', 'ts_code', 'adj_close', 'amount']


def shadow_catalog(catalog):
    catalog = catalog.drop_duplicates('ts_code').set_index('ts_code')
    name = catalog.name.fillna('')
    label = catalog.benchmark.fillna('')
    text = name + ' ' + label
    excluded = ('恒生|港股|香港|中概|沪港深|港深|纳斯达克|纳指|标普|美国|美股|日经|日本|德国|'
                '法国|英国|澳洲|东南亚|越南|韩国|印度|巴西|新兴市场|全球|海外|QDII|DAX|MSCI|CAC40')
    domestic = (catalog.fund_type.eq('股票型') & name.str.contains('ETF', case=False)
                & ~name.str.contains('联接|增强|双倍|反向') & ~text.str.contains(excluded, case=False))
    domestic &= text.str.contains('红利|股息')
    result = catalog.loc[domestic].copy()
    result['benchmark_key'] = label[domestic].str.replace(r'\s|收益率|×100%|\(.*?\)', '', regex=True)
    result['benchmark_key'] = result.benchmark_key.where(result.benchmark_key.ne(''), result.index.to_series())
    return result


def select_tracks(pool):
    eligible = pool.loc[pool.eligible].sort_values(['amount20', 'code'], ascending=[False, True])
    representatives = eligible.drop_duplicates('benchmark_key')
    tracks = {}
    for version, base in {
        'V1': representatives,
        'V2': representatives.loc[representatives.ret20.gt(0)],
        'V3': representatives.loc[representatives.ret20.gt(0) & representatives.ret60.gt(0)],
    }.items():
        mild = base.loc[base.vol_ratio.between(1.2, 2.0)]
        tracks[version] = {} if mild.empty else {
            'A': mild.iloc[0].code, 'B': base.iloc[0].code,
        }
    return representatives, tracks


def exposure(prices, code):
    log = np.log(prices.where(prices.gt(0))).diff()
    fit = pd.DataFrame(dict(market=log[PROXIES[0]], size=log[PROXIES[1]]-log[PROXIES[0]], y=log[code]))
    betas = []
    for length, minimum in [(60, 50), (252, 200)]:
        sample = fit.tail(length).dropna()
        if len(sample) < minimum:
            return {'beta_market': None, 'beta_size': None, 'weekly_exit_ready': False}
        matrix = np.column_stack([np.ones(len(sample)), sample[['market', 'size']]])
        betas.append(np.linalg.lstsq(matrix, sample.y, rcond=None)[0][1:])
    market, size = np.mean(betas, axis=0)
    return {'beta_market': float(market), 'beta_size': float(size), 'weekly_exit_ready': True}


def publish_snapshot(path, body):
    """Publish atomically without overwriting an existing signal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
    envelope = {
        'sha256': hashlib.sha256(payload).hexdigest(),
        'snapshot': body,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(envelope, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if os.name == 'nt':
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)
    return True


def read_snapshot(path):
    envelope = json.loads(path.read_text(encoding='utf-8'))
    body = envelope['snapshot']
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
    if hashlib.sha256(payload).hexdigest() != envelope['sha256']:
        raise ValueError('影子快照校验失败')
    return body


def capture(root, output, signal, entry, candidate, gold_returns, sessions, fetch_day):
    now = datetime.now(CHINA)
    destination = output / f'{signal:%Y%m%d}.json'
    if destination.exists():
        read_snapshot(destination)
        return destination
    deadline = datetime.combine(entry.date(), time(9, 30), CHINA)
    earliest = datetime.combine(signal.date(), time(15), CHINA)
    if signal.date() <= datetime(2026, 11, 27).date() or not earliest <= now < deadline:
        raise ValueError('红利影子观察仅记录冻结日之后、下一交易日开盘前的信号')
    branch = {'industry': 'equity', 'cash': 'cash', 'gold': 'gold'}[candidate['branch']]
    snapshot = dict(schema=1, signal_date=str(signal.date()), planned_entry=str(entry.date()),
                    breadth=candidate['breadth'], regime=branch, gold=gold_returns,
                    tracks={key: {'A': 'CASH', 'B': 'CASH'} for key in ['V1', 'V2', 'V3']})
    if branch == 'cash':
        store = root / 'data/etf_full_history_2010'
        update_dir = root / 'data/etf_daily_updates/expanded_cash'
        catalog = shadow_catalog(pd.read_parquet(store / 'catalog.parquet'))
        universe = catalog.index.union(PROXIES)
        sessions = pd.DatetimeIndex(sessions).sort_values().unique()
        sessions = sessions[sessions <= signal][-253:]
        if len(sessions) < 61 or sessions[-1] != signal:
            raise ValueError('影子红利池缺少完整交易日索引')
        history = []
        dates_in_archive = set()
        for code in universe:
            file = store / 'daily' / f'{code}.parquet'
            if file.exists():
                frame = pd.read_parquet(file, columns=FIELDS)
                history.append(frame[frame.date.isin(sessions)])
                if code == PROXIES[0]:
                    dates_in_archive.update(frame.date)
        for day in sessions:
            if day in dates_in_archive:
                continue
            file = update_dir / f'{day:%Y%m%d}.parquet'
            frame = pd.read_parquet(file, columns=FIELDS) if file.exists() else fetch_day(day)
            history.append(frame[frame.ts_code.isin(universe)])
        full = pd.concat(history, ignore_index=True).drop_duplicates(['date', 'ts_code'], keep='last')
        prices = full.pivot(index='date', columns='ts_code', values='adj_close').reindex(index=sessions, columns=universe)
        amount = full.pivot(index='date', columns='ts_code', values='amount').reindex(index=sessions, columns=universe)
        if prices.loc[:, PROXIES].tail(21).isna().any().any():
            raise ValueError('影子红利池宽基行情缺失')
        listed = pd.to_datetime(catalog.list_date.astype('string'), errors='coerce')
        delisted = pd.to_datetime(catalog.delist_date.astype('string'), errors='coerce')
        pool = catalog.loc[listed.le(signal) & (delisted.isna() | delisted.gt(signal)), ['benchmark_key']].copy()
        pool['code'] = pool.index
        pool['adj_close'] = prices.iloc[-1]
        pool['amount5'] = amount.tail(5).mean()
        pool['amount20'] = amount.tail(20).mean()
        pool['amount60'] = amount.tail(60).mean()
        pool['ret20'] = prices.iloc[-1] / prices.iloc[-21] - 1
        pool['ret60'] = prices.iloc[-1] / prices.iloc[-61] - 1
        pool['vol_ratio'] = pool.amount5 / pool.amount60
        pool['complete_prices'] = prices.tail(61).gt(0).all()
        pool['eligible'] = pool.complete_prices & pool.amount20.ge(5000)
        if not pool.eligible.any():
            raise ValueError('影子红利池没有可核验的候选')
        previously_ready = prices.iloc[-62:-1].gt(0).all() & amount.iloc[-21:-1].mean().ge(5000) if len(prices)>=62 else pd.Series(False,index=universe)
        if (previously_ready.reindex(pool.index) & prices.iloc[-1].reindex(pool.index).isna()).any():
            raise ValueError('前一日合格的红利产品缺少信号日行情')
        reps, tracks = select_tracks(pool.reset_index(drop=True))
        pool['representative'] = pool.code.isin(reps.code)
        snapshot['pool'] = json.loads(pool.to_json(orient='records'))
        snapshot['tracks'] = {
            version: {
                track: {
                    'code': picks[track],
                    'vol_ratio': float(pool.at[picks[track], 'vol_ratio']),
                    **exposure(prices, picks[track]),
                } if track in picks else 'CASH'
                for track in ('A', 'B')
            } for version, picks in tracks.items()
        }
    written = datetime.now(CHINA)
    if written >= deadline:
        raise ValueError('完成校验时已超过下一交易日开盘，无法计入前向观察')
    snapshot['recorded_at'] = written.isoformat()
    publish_snapshot(destination, snapshot)
    return destination
