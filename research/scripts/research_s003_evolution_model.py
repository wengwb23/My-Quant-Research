"""Walk-forward S003 model comparison: chronological ranking, GP and a separate cash gate."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from etf_dividend_shadow import PROXIES,exposure,shadow_catalog
from etf_review_candidate import weekly_exits
from research_s003_dividend_diversification import build_pair,load_data,performance_files
from etf_personal_backtest import ensure
from research_s003_product_attribution import pool_files
from research_s003_long_timer import sector_index


RESULTS=ROOT/'research/results'
OUT=RESULTS/'research_s003_evolution_model_results'
PRIOR=RESULTS/'research_s003_concentration_budget_results'
REG=RESULTS/'research_s003_product_attribution_results/时点替代品.csv'
INDEX_WEIGHTS=ROOT/'data/etf_index_reference_20261120/s003_dividend_weights'
FEATURES=('ret5','ret20','ret60','relative20','vol20','volume_ratio','liquidity_rank','market20',
          'size20','breadth','positive_red_share','moderate_red_share','red_dispersion','gold20',
          'bank_weight','coal_weight','weight_coverage')
GATE_FEATURES=('market20','size20','breadth','positive_red_share','moderate_red_share',
               'red_dispersion','gold20','red_median20','pool_width')
RULES=('original','all_cash_months','ridge','tree','genetic','random','gate_leader','gate_genetic')
OPS=('add','sub','mul','min','max')
POP=32
GENERATIONS=8
BUDGET=POP*GENERATIONS


def save(data,name):
    path=OUT/name
    staged=path.with_suffix('.tmp')
    pd.DataFrame(data).to_csv(staged,index=False,encoding='utf-8-sig')
    staged.replace(path)


def style_features(catalog, signals):
    keys={}
    mappings={'上证红利指数':'000015.SH','中证红利低波动指数':'H30269.CSI','深证红利指数':'399324.SZ'}
    for c,record in catalog.iterrows():
        for text,index in mappings.items():
            if text in record['benchmark_key']:
                keys[c]=index
                break
    weights=pd.concat([pd.read_parquet(p) for p in sorted(INDEX_WEIGHTS.glob('*.parquet'))])
    weights['date']=pd.to_datetime(weights.trade_date.astype(str),format='%Y%m%d')
    h=pd.read_parquet(ROOT/'data/industry/membership_history.parquet')
    for c in ('in_date','out_date'):
        h[c]=pd.to_datetime(h[c].astype(str),format='mixed',errors='coerce')
    groups={code:g for code,g in weights.groupby('index_code')}
    result={}
    for t in signals:
        cut=t.to_period('M').start_time
        eligible=h[h.in_date.le(t)&(h.out_date.isna()|h.out_date.gt(t))]
        sectors=eligible.sort_values('in_date').drop_duplicates('ts_code',keep='last').set_index('ts_code').l1_name
        for k,g in groups.items():
            stamp=g.loc[g.date.lt(cut),'date'].max()
            a=g[g.date.eq(stamp)]
            if len(a)==0 or (t-stamp).days>70 or not 98<=a.weight.sum()<=102:
                continue
            w=a.set_index('con_code').weight
            tags=sectors.reindex(w.index)
            if w[tags.notna()].sum()/w.sum()<.95:
                continue
            result[t,k]=(w[tags.eq('银行')].sum()/w.sum(),w[tags.eq('煤炭')].sum()/w.sum())
    return keys,result


def build_panel(base,panel,calendar,latest,catalog):
    dates=pd.DatetimeIndex(sorted(base.date.unique()))
    marks=panel.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    amount=panel[panel.ts_code.isin(catalog.index)].pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    starts=pd.DatetimeIndex(dates.to_series().groupby(dates.to_period('M')).first().values)
    entries=[(dates[dates.get_loc(d)-1],d,starts[i+1] if i+1<len(starts) else pd.NaT)
             for i,d in enumerate(starts) if dates.get_loc(d)>60 and d>=pd.Timestamp('2013-10-01')]
    key,style=style_features(catalog,[t for t,_,_ in entries])
    broad=sector_index()
    listed=pd.to_datetime(catalog.list_date,format='%Y%m%d',errors='coerce')
    delisted=pd.to_datetime(catalog.delist_date,format='%Y%m%d',errors='coerce')
    dividend_marks=marks.reindex(columns=catalog.index)
    rows,coverage=[],[]
    for signal,entry,stop in entries:
        at=dates.get_loc(signal)
        history=dividend_marks.iloc[at-60:at+1]
        turn=amount.iloc[at-59:at+1]
        amount20=turn.tail(20).mean()
        active=listed.le(signal)&(delisted.isna()|delisted.gt(signal))
        good=active&history.gt(0).all()&amount20.ge(5000)&turn.notna().sum().ge(55)
        universe=catalog.loc[good,['benchmark_key']].copy()
        universe['amount20']=amount20.reindex(universe.index)
        universe['code']=universe.index
        reps=universe.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('benchmark_key')
        coverage.append(dict(signal=signal,entry=entry,listed=int(active.sum()),eligible=len(universe),indexes=len(reps),stop=stop))
        if reps.empty or not marks.loc[signal,PROXIES].gt(0).all():
            continue
        ids=reps.code.tolist()
        h=history[ids]
        r=lambda n:h.iloc[-1]/h.iloc[-n-1]-1
        r20=r(20)
        vol=np.log(h.tail(21)).diff().std()
        ratio=turn[ids].tail(5).mean()/turn[ids].mean()
        broad_market=marks.iloc[at][PROXIES]/marks.iloc[at-20][PROXIES]-1
        # This continuous state feature deliberately uses fixed sector-index breadth, not archived S002 B.
        b=broad.reindex(dates[:at+1]).ffill().iloc[-1]
        if not np.isfinite(b):
            continue
        meds=dict(market20=broad_market.iloc[0],size20=broad_market.iloc[1]-broad_market.iloc[0],
                  breadth=b,positive_red_share=r20.gt(0).mean(),moderate_red_share=ratio.between(1.2,2).mean(),
                  red_dispersion=float(r20.std(ddof=0)),red_median20=r20.median(),pool_width=np.log1p(len(ids)))
        if '518880.SH' in marks:
            meds['gold20']=marks['518880.SH'].iloc[at]/marks['518880.SH'].iloc[at-20]-1
        else:
            meds['gold20']=np.nan
        for i,c in enumerate(ids):
            bank,coal=style.get((signal,key.get(c)),(np.nan,np.nan))
            y=np.nan
            beta=exposure(marks.loc[:signal].tail(253),c)
            if pd.notna(stop) and marks[c].reindex([entry,stop]).gt(0).all():
                model=dict(code=c,**beta)
                target={'branch':'dividend_research','targets':[model],'research_weekly_exit':beta['weekly_exit_ready']}
                exits=weekly_exits(target,marks[[c,*PROXIES]],calendar,entry,stop,latest)
                exit_day=min([stop,*exits])
                if marks.at[exit_day,c]>0:
                    y=marks.at[exit_day,c]/marks.at[entry,c]-1
            rows.append(dict(signal=signal,entry=entry,stop=stop,code=c,benchmark=reps.iloc[i].benchmark_key,
                             rank=i+1,ret5=r(5)[c],ret20=r20[c],ret60=r(60)[c],
                             relative20=r20[c]-r20.median(),vol20=vol[c],volume_ratio=ratio[c],
                             liquidity_rank=1-i/max(1,len(ids)-1),bank_weight=bank,coal_weight=coal,
                             weight_coverage=int(np.isfinite(bank)),y=y,
                             **meds,**beta))
    frame=pd.DataFrame(rows)
    frame['relative']=frame.y-frame.groupby('signal').y.transform('mean')
    save(coverage,'全时期同月红利池覆盖.csv')
    frame.to_parquet(OUT/'学习面板.parquet',index=False)
    return frame,marks


def depth(term):
    return 0 if isinstance(term,int) else 1+max(depth(term[1]),depth(term[2]))


def size(term):
    return 1 if isinstance(term,int) else 1+size(term[1])+size(term[2])


def formula(term):
    return FEATURES[term] if isinstance(term,int) else f'{term[0]}({formula(term[1])},{formula(term[2])})'


def generate(rng,n):
    if not n or rng.random()<.28:
        return int(rng.integers(len(FEATURES)))
    return str(rng.choice(OPS)),generate(rng,n-1),generate(rng,n-1)


def genetic_child(rng,a,b):
    if rng.random()<.35:
        return generate(rng,2)
    a=a if depth(a)<2 else a[int(rng.integers(1,3))]
    b=b if depth(b)<2 else b[int(rng.integers(1,3))]
    return str(rng.choice(OPS)),a,b


def evaluate(term,X):
    if isinstance(term,int):
        return X[:,term]
    method,a,b=term
    x,y=evaluate(a,X),evaluate(b,X)
    return {'add':np.add,'sub':np.subtract,'mul':np.multiply,
            'min':np.minimum,'max':np.maximum}[method](x,y)


def search(train,X,rng, genetic):
    month=train.groupby('signal',sort=True).indices
    idx=np.concatenate(list(month.values()))
    offsets=np.r_[0,np.cumsum([len(v) for v in month.values()])[:-1]]
    group_sizes=np.diff(np.r_[offsets,len(idx)])
    row_numbers=np.arange(len(idx))
    labels=train.relative.to_numpy()[idx]
    years=pd.DatetimeIndex(list(month)).year
    year_starts=np.flatnonzero(np.r_[True,np.diff(years)!=0])
    year_counts=np.diff(np.r_[year_starts,len(years)])
    X=X[idx,:]
    def score(rule):
        predictions=evaluate(rule,X)
        maximum=np.repeat(np.maximum.reduceat(predictions,offsets),group_sizes)
        chosen=np.minimum.reduceat(np.where(predictions==maximum,row_numbers,len(idx)),offsets)
        annual=np.add.reduceat(labels[chosen],year_starts)/year_counts
        return annual.mean()-.25*annual.std()-.0001*size(rule)
    population=[generate(rng,2) for _ in range(POP)]
    winner,win=None,-np.inf
    log=[]
    for generation in range(GENERATIONS):
        ordered=sorted(((score(rule),i,rule) for i,rule in enumerate(population)),key=lambda r:(-r[0],r[1]))
        if ordered[0][0]>win:
            win,_,winner=ordered[0]
        log.append(dict(generation=generation+1,best_so_far=win,formula=formula(winner)))
        parents=[r[2] for r in ordered[:8]]
        population=([genetic_child(rng,parents[int(rng.integers(8))],parents[int(rng.integers(8))]) for _ in range(POP)]
                    if genetic else [generate(rng,2) for _ in range(POP)])
    return winner,win,log


def models(frame,latest):
    entries=[]
    predictions=[]
    diagnostics=[]
    traces=[]
    for year in range(2020,latest.year+1):
        cut=pd.Timestamp(year,1,1)
        train0=frame[frame.stop.lt(cut)&frame.y.notna()].copy()
        news=frame[frame.entry.dt.year.eq(year)].copy()
        # Singleton cohort has no informative within-month outcome for ranking.
        train=train0.groupby('signal').filter(lambda g:len(g)>1).sort_values(['signal','rank']).reset_index(drop=True)
        group=train.groupby('signal').size()
        assert group.size>=18 and train.stop.max()<cut
        x_train,x_test=train[list(FEATURES)],news[list(FEATURES)]
        med=x_train.median().fillna(0)
        spread=(x_train.quantile(.75)-x_train.quantile(.25)).replace(0,np.nan).fillna(1)
        train_x=((x_train.fillna(med)-med)/spread).clip(-3,3).to_numpy()
        test_x=((x_test.fillna(med)-med)/spread).clip(-3,3).to_numpy()
        w=1/train.signal.map(group).to_numpy()
        ridge=Ridge(alpha=4).fit(train_x,train.relative,sample_weight=w)
        tree=HistGradientBoostingRegressor(max_leaf_nodes=5,min_samples_leaf=24,l2_regularization=4,
                                          max_iter=60,learning_rate=.08,early_stopping=False).fit(
                                              train_x,train.relative,sample_weight=w)
        fitted={'ridge':ridge.predict(test_x),'tree':tree.predict(test_x)}
        for method in ('genetic','random'):
            rng=np.random.default_rng(3000+year)
            winner,value,path=search(train,train_x,rng,genetic=method=='genetic')
            fitted[method]=evaluate(winner,test_x)
            diagnostics.append(dict(year=year,model=method,search_evaluations=BUDGET,
                                    formula=formula(winner),training_value=value))
            traces.extend(dict(year=year,model=method,**r) for r in path)
        leaders=train0[train0['rank'].eq(1)]
        gate_model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=8))
        gate_model.fit(leaders[list(GATE_FEATURES)],leaders.y)
        news['gate_prediction']=gate_model.predict(news[list(GATE_FEATURES)])
        for name,values in fitted.items():
            news[name]=values
        news['gate']=news.gate_prediction>.003
        predictions.append(news)
        entries.append(dict(test_year=year,train_months=group.size,train_rows=len(train),last_training_exit=train.stop.max(),
                            gate_train_months=len(leaders),test_months=news.signal.nunique()))
    save(entries,'逐年训练与隔离.csv')
    save(diagnostics,'搜索规则与训练成绩.csv')
    save(traces,'搜索轨迹.csv')
    return pd.concat(predictions,ignore_index=True)


def select_rows(predicted,audit):
    labels=list(('all_cash_months','ridge','tree','genetic','random','gate_leader','gate_genetic'))
    rows=[]
    for d,group in predicted.groupby('signal'):
        if d not in audit.index:
            continue
        a=audit.loc[d]
        leader=group[group.code.eq(a.leader)]
        if leader.empty:
            # Keep the original archived liquidity leader for fallback, if the expanded panel excludes it.
            leader=group[group['rank'].eq(1)]
        for tag in labels:
            ranked=leader if tag in ('all_cash_months','gate_leader') else group.sort_values(
                ['genetic' if tag=='gate_genetic' else tag,'rank'],ascending=[False,True]).head(1)
            r=ranked.iloc[0]
            invest=bool(r.gate) if tag.startswith('gate_') else True
            rows.append(dict(signal=d,entry=r.entry,stop=r.stop,model=tag,code=r.code if invest else 'CASH',
                             leader=a.leader,original_trigger=bool(a.original),pool=len(group),
                             gross_y=r.y if invest else 0.,gate_prediction=r.gate_prediction,
                             beta_market=r.beta_market,beta_size=r.beta_size,weekly_exit_ready=r.weekly_exit_ready))
    return pd.DataFrame(rows)


def seed_audit(frame, archive):
    rows=[]
    for year in sorted(y for y in frame.entry.dt.year.unique() if y>=2020):
        cutoff=pd.Timestamp(year,1,1)
        learned=frame[frame.stop.lt(cutoff)&frame.y.notna()]
        train=learned.groupby('signal').filter(lambda g:len(g)>1).sort_values(['signal','rank'])
        test=frame[frame.entry.dt.year.eq(year)&frame.signal.isin(archive.index)].copy()
        values=train[list(FEATURES)]
        median=values.median().fillna(0)
        spread=(values.quantile(.75)-values.quantile(.25)).replace(0,np.nan).fillna(1)
        sample=((values.fillna(median)-median)/spread).clip(-3,3).to_numpy()
        unseen=((test[list(FEATURES)].fillna(median)-median)/spread).clip(-3,3).to_numpy()
        for seed_start in (3000,6000,9000,12000,15000):
            for arm in ('genetic','random'):
                rule,_,_=search(train,sample,np.random.default_rng(seed_start+year),genetic=arm=='genetic')
                test['score']=evaluate(rule,unseen)
                top=test.sort_values(['signal','score','rank'],ascending=[True,False,True]).drop_duplicates('signal')
                rows.extend(dict(seed_start=seed_start,year=year,signal=r.signal,arm=arm,
                                 code=r.code,gross=r.y) for r in top.itertuples())
    save(pd.DataFrame(rows).sort_values(['seed_start','year','arm','signal']),'五组种子同预算毛收益.csv')


def run():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest=load_data()
    expanded,original,_,_,coverage=build_pair(store,base,latest)
    catalog=shadow_catalog(pd.read_parquet(store/'catalog.parquet'))
    quotes=pd.concat([*pool_files(set(catalog.index)),expanded],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    quotes=quotes[quotes.date.isin(base.date)]
    calendar=calendar.union(pd.DatetimeIndex(base.date.unique())).sort_values()
    frame,marks=build_panel(base,quotes,calendar,latest,catalog)
    modelled=models(frame,latest)
    modelled.to_parquet(OUT/'逐年历史外推预测.parquet',index=False)
    archive=pd.read_csv(REG,parse_dates=['signal']).set_index('signal')
    seed_audit(frame,archive)
    chosen=select_rows(modelled,archive)
    save(chosen,'原现金月各模型决策.csv')
    choices={key:q.set_index('signal').to_dict('index') for key,q in chosen.groupby('model')}
    policy_cache={}
    def transform(raw,p,g,*,rule):
        key=raw['signal_date']
        if key not in policy_cache:
            policy_cache[key]=original(raw,p,g)
        model=policy_cache[key]
        if rule=='original' or model['branch'] not in ('cash','dividend_research'):
            return model
        r=choices[rule].get(pd.Timestamp(key))
        if r is None:
            return model
        if r['code']=='CASH':
            return {**model,'branch':'cash','targets':[],'research_weekly_exit':False}
        is_ready=bool(r['weekly_exit_ready'])
        item=dict(code=r['code'],target_weight=1.,beta_market=r['beta_market'],
                  beta_size=r['beta_size'],weekly_exit_ready=is_ready)
        return {**model,'branch':'dividend_research','targets':[item],'research_weekly_exit':is_ready}
    print('Panel and models ready:',len(frame),frame.signal.nunique(),chosen.signal.nunique(),flush=True)
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{k}年':latest-pd.DateOffset(years=k) for k in (5,3,1)},'2026六月起':pd.Timestamp('2026-06-01')}
    previous=pd.read_csv(PRIOR/'账户指标.csv')
    results,curves,signals,balances=[],{}, {},[]
    for window,start in windows.items():
        for rule in RULES:
            for bps in ((0,15) if window in ('2020起','2026六月起') else (0,)):
                for cap in (10000,100000):
                    e=previous[(previous.window.eq(window)) & previous.strategy.eq('original') &
                               previous.capital.eq(cap) & previous.bps.eq(bps) &
                               previous.end.eq(str(latest.date())) & previous.requested_start.eq(str(start.date()))]
                    if rule=='original' and len(e)==1:
                        path=ROOT/e.iloc[0].source
                        metrics=json.loads((path/'summary.json').read_text(encoding='utf-8'))
                    else:
                        path=OUT/'ledgers'/f'{window}_{rule}_{cap}_{bps}'
                        metrics=ensure(quotes,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                       signals=signals,research_output=path,target_transform=partial(transform,rule=rule),
                                       slippage_bps=bps)
                    row,nav=performance_files(window,start,cap,rule,1,metrics,path)
                    results.append(dict(row,bps=bps,source=str(path.relative_to(ROOT))))
                    if window in ('2020起','2026六月起') and bps==0:
                        curves[window,rule,cap]=nav.value
                    if window=='2026六月起' and bps==0:
                        balances.extend(dict(rule=rule,capital=cap,month=str(month),balance=v)
                                        for month,v in nav.value.groupby(nav.index.to_period('M')).last().items())
            save(results,'双本金账户与成本.csv')
            print(window,rule,flush=True)
    attrs=[]
    for (window,rule,cap),path in curves.items():
        if rule=='original':
            continue
        a=path.groupby(path.index.to_period('M')).last()
        ref=curves[window,'original',cap]
        b=ref.groupby(ref.index.to_period('M')).last()
        excess=np.log(a/a.shift(fill_value=cap)/(b/b.shift(fill_value=cap))).iloc[:-1]
        m=excess.idxmax()
        attrs.append(dict(window=window,model=rule,capital=cap,best=str(m),
                          cumulative_relative=np.expm1(excess.sum()),ex_best=np.expm1(excess.drop(m).sum())))
    save(attrs,'去最大月敏感性.csv')
    save(balances,'六月起资金.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(last=str(latest.date()),catalog=1870,red_products=len(catalog),
                                                     red_indexes=int(catalog.benchmark_key.nunique()),
                                                     max_depth=2,budget=BUDGET,annual_holdout=True,
                                                     labels='gross own weekly exit or next rebalance',
                                                     month_gates='Ridge over broad monthly data, threshold 0.003',
                                                     forward_paper=False),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        if '--seed-audit' in sys.argv:
            archive=pd.read_csv(REG,parse_dates=['signal']).set_index('signal')
            seed_audit(pd.read_parquet(OUT/'学习面板.parquet'),archive)
        else:
            run()
