"""Add financial disclosures without changing the frozen ETF-month test cohort."""
import argparse
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_etf_financial_coverage import monthly
from diagnose_etf_earnings_repricing import OUT, ROOT, finance, snapshots
from download_etf_full_history import Client, save


CACHE = ROOT/'data/etf_earnings_cohort_completion'
COLS = ['ts_code','ann_date','end_date','netprofit_yoy']


def cohort(anchor=True):
    dates = pd.read_csv(OUT/'覆盖日历与指数组成.csv',parse_dates=['signal'])
    days = dates.loc[dates.test.eq('high_original'),'signal']
    s = pd.read_csv(OUT/'同比与加速共同样本.csv',parse_dates=['signal','snapshot'])
    return s[s.signal.isin(days).eq(anchor)&s.common_weight.ge(.4)&s.common_names.ge(5)
             &s[['return20','momentum','A']].notna().all(axis=1)].copy()


def comparable(f):
    prior=f[['ts_code','end_date','ann_date','netprofit_yoy']].rename(
        columns={'ann_date':'prior_ann','netprofit_yoy':'prior_yoy'})
    prior['end_date'] += pd.DateOffset(years=1)
    return f.merge(prior,on=['ts_code','end_date'],validate='one_to_one')


def scores(rows, reports, weights):
    output, gaps = [], []
    for day,g in rows.groupby('signal'):
        f = (reports[reports.ann_date.lt(day)].sort_values(['end_date','ann_date'])
             .drop_duplicates('ts_code',keep='last').set_index('ts_code'))
        known=f.loc[f.ann_date.ge(day-pd.Timedelta(days=45)) & f.prior_ann.lt(f.ann_date)]
        known=known.dropna(subset=['netprofit_yoy','prior_yoy'])
        for x in g.itertuples():
            w=weights[x.index][x.snapshot]
            paired=w[w.index.isin(known.index)]
            covered=paired.sum()
            output.append(dict(signal=day,index=x.index,coverage_after=covered,
                               growth_after=paired[known.loc[paired.index,'netprofit_yoy'].gt(0)].sum()/covered))
            if x.common_weight<.6:
                gaps.extend((c, weight) for c,weight in w[~w.index.isin(known.index)].items())
    pr = pd.DataFrame(gaps,columns=['code','weight']).groupby('code').weight.sum()
    return rows.merge(pd.DataFrame(output),on=['signal','index'],validate='one_to_one'),pr


def fetch(targets):
    api=Client()
    for i,code in enumerate(targets,1):
        path=CACHE/f'{code}.parquet'
        if path.exists():
            continue
        try:
            f=api.query('fina_indicator',ts_code=code,start_date='20210101',end_date='20261113')
            if len(f)>=100 or (len(f) and not f.ts_code.eq(code).all()):
                raise ValueError('Unexpected financial response size or code')
            save(f.reindex(columns=COLS),path)
        except (RuntimeError,ValueError) as exc:
            print(f'下载停止 {code} {exc}',flush=True)
            break
        if i%20==0:
            print(f'财报检查 {i}/{len(targets)}',flush=True)


def run(limit):
    CACHE.mkdir(parents=True,exist_ok=True)
    r=cohort()
    w=snapshots()
    base=finance()
    before,priority=scores(r,comparable(base),w)
    assert before.coverage_after.sub(before.common_weight).abs().max()<1e-8
    assert before.growth_after.sub(before.growth).abs().max()<1e-8
    targets=priority.loc[~priority.index.isin(base.ts_code)].sort_values(ascending=False)
    targets.rename('missing_weight_sum').to_csv(OUT/'固定面板补数优先级.csv',encoding='utf-8-sig')
    print(f'固定面板 {len(r)} 个指数月，未入库公司 {len(targets)} 家',flush=True)
    if limit:
        fetch(targets.index[:limit])
    files=sorted(CACHE.glob('*.parquet'))
    updated=finance(files)
    after,_=scores(r,comparable(updated),w)
    panels={'wide_before':(r,'growth'),'wide_after':(after,'growth_after'),
            'initial_low_before':(r[r.common_weight.lt(.6)],'growth'),
            'initial_low_after':(after[after.common_weight.lt(.6)],'growth_after')}
    other=cohort(anchor=False)
    other_baseline=monthly(other,'growth')
    other=other[other.signal.isin(other_baseline.signal)]
    other_after,_=scores(other,comparable(updated),w)
    panels.update(other_before=(other,'growth'),other_after=(other_after,'growth_after'))
    result=pd.concat([monthly(g,field).assign(test=name) for name,(g,field) in panels.items()])
    after.to_csv(OUT/'固定面板补数前后.csv',index=False,encoding='utf-8-sig')
    result.to_csv(OUT/'固定面板收益复验.csv',index=False,encoding='utf-8-sig')
    counts = dict(files=len(files), added_companies=updated.ts_code.nunique()-base.ts_code.nunique(),
                  added_reports=len(updated)-len(base), improved_rows=int(after.coverage_after.gt(after.common_weight+1e-9).sum()))
    print(counts,flush=True)
    print(result.groupby('test').spread.agg(['size','mean']).to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',type=int,default=0)
    with threadpool_limits(limits=1):
        run(parser.parse_args().download)
