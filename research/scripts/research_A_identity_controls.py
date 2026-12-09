"""Industry/index fixed effects, risk controls and purged annual forward ranking diagnostics."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_nw_groupsum
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_A_disagreement_results';OUT=ROOT/'research/results/research_A_identity_controls_results';STORE=ROOT/'data/etf_full_history_2010'
RISKS=['beta_market','beta_size','log_vol20','log_amount20'];MODELS={'风险身份基准':[],'加入A':['A20'],'加入H_D_转向':['H','D','change_D']};OUTCOMES={'R_20':20,'U_20':20,'U_40':40}

def prepare():
    f=pd.read_parquet(SOURCE/'labelled_observations.parquet');f=f[f.convention.eq('相对分位_旧模型冻结')&f.quoted_40.notna()].copy().sort_values(['pool','entry','code'])
    f['change_D']=f.D-f.D_old_frozen;f['log_vol20']=np.log(f.vol20);f['log_amount20']=np.log(f.amount20)
    for c in RISKS+['A20','H','D','change_D']:
        group=f.groupby(['pool','entry'])[c];mu=group.transform('mean');sigma=group.transform('std');f['z_'+c]=(f[c]-mu)/sigma.where(sigma.gt(1e-12));f['z_'+c]=f['z_'+c].fillna(0.)
    for c in RISKS+['A20','H','D','change_D']:
        f['z_'+c+'_high']=f['z_'+c]*f.breadth.ge(.7);f['z_'+c+'_low']=f['z_'+c]*f.breadth.lt(.7)
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();positions=pd.Series(np.arange(len(days)),index=days)
    for outcome,h in OUTCOMES.items():f['known_date_'+outcome]=[days[int(positions.at[e])+h] for e in f.entry]
    return f

def cols(model,controlled=True):
    return ['z_'+c+'_'+state for c in ((RISKS if controlled else [])+MODELS[model]) for state in ['low','high']]

def design(g,model,identity,controlled=True):
    # Full time and identity dummies have one harmless intercept redundancy.
    month=pd.get_dummies(g.entry,prefix='month',dtype=float);parts=[month];cats=[]
    if identity is not None:
        cat=pd.get_dummies(g[identity],prefix='identity',dtype=float);parts.append(cat);cats=sorted(g[identity].unique())
    core=cols(model,controlled);parts.append(g[core].reset_index(drop=True));X=pd.concat([p.reset_index(drop=True) for p in parts],axis=1)
    return X,cats,core,len(month.columns)

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(end='2026-11-13 frozen cutoff',signal_dates='2020Jan through2026Sep, same81fully40daymature dates',no_new_OOS=True,no_live_change=True,new_cash_backtests=False,identities=dict(primary='category industry/theme proxy',sensitivity='canonical_index text/code reference'),models=MODELS,controls=RISKS,standardisation='cross-sectional within each pool and signal date, only known current features',regimes='original shared dynamic breadth>=.7; risk and signal slopes both allowed to differ by regime',descriptive='Monthly equal-weight WLS, monthFE; add identityFE and risk controls;6month DriscollKraay-style time-aggregated score covariance, no small-sample correction, approximate normal intervals',forecast='Freeze model once peryear2022..2026; train only earlier entries with label endpoint<=first test signal;2020/2021 nominal warmup, actual available labels reported;no hyperparameter search',prediction='Future common month effect unknown and omitted; rank prediction and MSE evaluated on within-month demeaned outcomes and predictions, not absolute prices',unseen_identity='training estimated identity coefficients centred by training-month-balanced frequency; unseen identity coefficient0, all other known features used',metrics='Monthly Spearman IC and cross-sectional relative prediction MSE;not portfolio returns',basis_warning='A never included with H and D simultaneously; no exact A=H+D multicollinearity',input_sha256=hashlib.sha256((SOURCE/'labelled_observations.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8');f=prepare();f.to_parquet(OUT/'inputs.parquet',index=False)
    coefficient=[];fitrows=[];pred=[];training=[];allmonths=[];yearcoef=[]
    with threadpool_limits(limits=1):
        for pool,g in f.groupby('pool'):
            g=g.reset_index(drop=True)
            for outcome in OUTCOMES:
                z=g[g[outcome].notna()].copy().reset_index(drop=True)
                for stage,identity,controlled in [('只控月份',None,False),('行业及风险','category',True),('指数及风险','canonical_index',True)]:
                    for model in ['加入A','加入H_D_转向']:
                        X,categories,core,_=design(z,model,identity,controlled);weights=1/z.groupby('entry').code.transform('size');fit=sm.WLS(z[outcome].to_numpy(),X.to_numpy(),weights=weights.to_numpy()).fit();time=pd.factorize(z.entry,sort=True)[0];cov=cov_nw_groupsum(fit,nlags=6,time=time,use_correction=False);se=np.sqrt(np.maximum(np.diag(cov),0.))
                        rank=int(np.linalg.matrix_rank(X));fitrows.append(dict(pool=pool,outcome=outcome,stage=stage,model=model,observations=len(z),months=z.entry.nunique(),columns=X.shape[1],rank=rank,expected_intercept_redundancy=int(identity is not None),R2=fit.rsquared))
                        for c in core:
                            j=X.columns.get_loc(c);b=fit.params[j];s=se[j];coefficient.append(dict(pool=pool,outcome=outcome,stage=stage,model=model,predictor=c,beta=b,se=s,ci025=b-1.96*s,ci975=b+1.96*s,observations=len(z),months=z.entry.nunique(),multiple_testing_adjusted=False))
                for identity in ['category','canonical_index']:
                    for year in range(2022,2027):
                        test=z[z.entry.dt.year.eq(year)].copy();assert not test.empty
                        cutoff=test.signal.min();train=z[z.entry.lt(test.entry.min())&z['known_date_'+outcome].le(cutoff)].copy().reset_index(drop=True);assert train['known_date_'+outcome].max()<=cutoff
                        test=test.reset_index(drop=True);weights=1/train.groupby('entry').code.transform('size')
                        for model in MODELS:
                            X,categories,core,nmonth=design(train,model,identity,True);w=np.sqrt(weights.to_numpy());coef=np.linalg.lstsq(X.to_numpy()*w[:,None],train[outcome].to_numpy()*w,rcond=None)[0]
                            # pandas dummy columns follow sorted categories; preserve actual order, not assumptions.
                            dummy_names=X.columns[nmonth:nmonth+len(categories)];mapping={name.removeprefix('identity_'):float(coef[nmonth+j]) for j,name in enumerate(dummy_names)}
                            counts=train.assign(w=weights).groupby(identity).w.sum();center=sum(mapping[str(c)]*counts[c] for c in counts.index)/counts.sum();mapping={c:v-center for c,v in mapping.items()}
                            prediction=test[identity].astype(str).map(mapping).fillna(0.).to_numpy()+test[core].to_numpy()@coef[-len(core):]
                            for j,c in enumerate(core):yearcoef.append(dict(pool=pool,outcome=outcome,identity=identity,model=model,test_year=year,predictor=c,coefficient=float(coef[-len(core)+j])))
                            cold=~test[identity].astype(str).isin(mapping)
                            within_y=train[outcome]-train.groupby('entry')[outcome].transform('mean');train_error=train[outcome]-(X.to_numpy()@coef)
                            training.append(dict(pool=pool,outcome=outcome,identity=identity,model=model,test_year=year,first_test_signal=cutoff,training_end_entry=train.entry.max(),latest_label_known=train['known_date_'+outcome].max(),training_months=train.entry.nunique(),training_rows=len(train),test_months=test.entry.nunique(),test_rows=len(test),unseen_identity_rows=int(cold.sum()),new_identity_keys=int(test.loc[cold,identity].nunique()),training_R2=1-np.average(train_error**2,weights=weights)/np.average((train[outcome]-np.average(train[outcome],weights=weights))**2,weights=weights),training_within_month_R2=1-np.average(train_error**2,weights=weights)/np.average(within_y**2,weights=weights)))
                            out=test[['entry','signal','code','category','breadth',outcome]].copy();out['prediction']=prediction;out['unseen_identity']=cold.to_numpy();out['pool']=pool;out['outcome']=outcome;out['identity']=identity;out['model']=model;out['actual']=out[outcome];out=out.drop(columns=outcome);pred.append(out)
                            for entry,q in out.groupby('entry'):
                                yy=q.actual-q.actual.mean();pp=q.prediction-q.prediction.mean();allmonths.append(dict(pool=pool,outcome=outcome,identity=identity,model=model,entry=entry,state='高广度' if q.breadth.iloc[0]>=.7 else '低广度',n=len(q),IC=q.prediction.rank().corr(q.actual.rank()),MSE=float(np.mean((yy-pp)**2)),zero_relative_MSE=float(np.mean(yy**2)),cold_start_fraction=q.unseen_identity.mean()))
                print('IDENTITY_MODEL',pool,outcome,flush=True)
    pd.DataFrame(coefficient).to_csv(OUT/'descriptive_coefficients.csv',index=False);pd.DataFrame(fitrows).to_csv(OUT/'descriptive_fit_audit.csv',index=False);pd.concat(pred,ignore_index=True).to_parquet(OUT/'annual_forward_predictions.parquet',index=False);pd.DataFrame(training).to_csv(OUT/'training_cutoff_audit.csv',index=False);pd.DataFrame(allmonths).to_csv(OUT/'forward_monthly_diagnostics.csv',index=False);pd.DataFrame(yearcoef).to_csv(OUT/'annual_fit_coefficients.csv',index=False)
    # Coverage and leakage checks are independent of whether forecasts improve.
    audit=pd.DataFrame(training);assert (pd.to_datetime(audit.latest_label_known)<=pd.to_datetime(audit.first_test_signal)).all();assert (pd.to_datetime(audit.training_end_entry)<pd.to_datetime(audit.first_test_signal)).all()
    (OUT/'checks.json').write_text(json.dumps(dict(no_label_endpoint_after_training_cutoff=True,no_current_test_year_model_refit=True,no_global_future_standardisation=True,unseen_identity_neutral_fallback=True,no_A_H_D_joint_exact_identity=True,no_new_cash_backtest=True,no_live_change=True,no_new_OOS=True,forecast_months=int(pd.DataFrame(allmonths).entry.nunique())),indent=2),encoding='utf-8')
    print('FORECAST_MONTHS',pd.DataFrame(allmonths).entry.nunique(),'MODELS',len(training),'DESCRIPTION_FITS',len(fitrows))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
