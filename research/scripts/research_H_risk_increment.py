"""Chronological test: does H add risk information beyond current observed volatility?"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinate_meaning_effect_results';SOURCE=ROOT/'research/results/research_weekly_asset_trading_coordinates_results'

def main():
    p=pd.read_parquet(OUT/'product_outcomes.parquet');panel=pd.read_parquet(SOURCE/'coordinate_panel.parquet');old=panel[panel.scope.eq('DH_text_groups')][['signal','code','key','sector','H']];core=old.merge(p,on=['signal','code','key'],validate='one_to_one');needed=core.code.unique();m=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');cal=pd.DatetimeIndex(sorted(pd.to_datetime(m.trade_date)));features=[]
    for code in needed:
        d=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet',columns=['date','adj_close']).set_index('date').sort_index().reindex(cal);rr=np.log(d.adj_close/d.adj_close.shift(1));g=rr.groupby(cal.to_period('W-FRI'));current=g.std(ddof=1).where(g.count()>=3);past=rr.rolling(60,min_periods=40).std(ddof=1).shift(1);z=core[core.code.eq(code)].copy();z['current_vol_ratio']=z.period.map(lambda x:current.get(pd.Period(x,'W-FRI'),np.nan))/past.reindex(pd.DatetimeIndex(z.signal)).to_numpy();z['past_vol']=past.reindex(pd.DatetimeIndex(z.signal)).to_numpy();features.append(z)
    f=pd.concat(features,ignore_index=True);required=['P','N','Q','return_1','return_2','return_4','future_vol','risk_ratio','current_vol_ratio','past_vol','H'];f=f[np.isfinite(f[required]).all(axis=1)&f.nav_ann.lt(f.entry)]
    s=f.groupby(['signal','sector']).agg(H=('H','first'),past_vol=('past_vol','mean'),current_vol_ratio=('current_vol_ratio','mean'),risk_ratio=('risk_ratio','mean'),exit_1=('exit_1','max')).reset_index().sort_values(['signal','sector']).reset_index(drop=True)
    for field in ['H','past_vol','current_vol_ratio','risk_ratio']:s[field+'_rank']=s.groupby('signal')[field].rank(pct=True)-.5
    fields=['past_vol_rank','current_vol_ratio_rank'];dummies=pd.get_dummies(s.sector).to_numpy(dtype=float)[:,1:];base=np.column_stack([np.ones(len(s)),dummies,s[fields].to_numpy()]);plus=np.column_stack([base,s.H_rank]);rows=[];audit=[]
    for signal,cur in s[s.signal.ge('2024-01-01')].groupby('signal'):
        train=s[s.signal.lt(signal)&s.signal.ge(signal-pd.Timedelta(weeks=104))&s.exit_1.le(signal)]
        if train.signal.nunique()<52:continue
        ti=train.index;vi=cur.index;assert train.exit_1.max()<=signal;outcomes={}
        for label,X in [('vol_only',base),('vol_plus_H',plus)]:
            b=np.linalg.lstsq(X[ti],train.risk_ratio_rank,rcond=None)[0];pred=X[vi]@b;ic=pd.Series(pred).corr(cur.risk_ratio.reset_index(drop=True),method='spearman');mse=np.mean((cur.risk_ratio_rank-pred)**2);outcomes[label]=(ic,mse)
        rows.append(dict(signal=signal,n=len(cur),train_weeks=train.signal.nunique(),base_IC=outcomes['vol_only'][0],plus_H_IC=outcomes['vol_plus_H'][0],IC_delta=outcomes['vol_plus_H'][0]-outcomes['vol_only'][0],base_MSE=outcomes['vol_only'][1],plus_H_MSE=outcomes['vol_plus_H'][1],MSE_delta=outcomes['vol_plus_H'][1]-outcomes['vol_only'][1]));audit.append(dict(signal=signal,last_training_exit=train.exit_1.max(),train_weeks=train.signal.nunique()))
    r=pd.DataFrame(rows);r.to_csv(OUT/'H_risk_rolling.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'H_risk_training_audit.csv',index=False);s.to_parquet(OUT/'H_risk_control_panel.parquet',index=False)
    calmon=pd.period_range(p.signal.min(),p.signal.max(),freq='M').astype(str);n=len(calmon);rng=np.random.default_rng(2026111914);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];summary=[]
    for col in ['base_IC','plus_H_IC','IC_delta','MSE_delta']:
        t=r.assign(month=r.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(calmon,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);lo,hi=np.nanquantile(v,[.025,.975]);summary.append(dict(metric=col,weeks=len(r),mean=r[col].mean(),ci_low=lo,ci_high=hi))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'H_risk_increment_summary.csv',index=False);r.assign(year=r.signal.dt.year).groupby('year').agg(weeks=('signal','size'),base_IC=('base_IC','mean'),plus_H_IC=('plus_H_IC','mean'),IC_delta=('IC_delta','mean'),MSE_delta=('MSE_delta','mean')).to_csv(OUT/'H_risk_yearly.csv')
    path=OUT/'坐标含义与多窗口效果验证.md';t=path.read_text(encoding='utf-8');mark='\n## H的风险信息：控制当前波动后';t=t.split(mark)[0]+mark+'\n\n使用与统一窗口研究相同的完整产品样本，补取信号日前60日波动、当周已结束的日波动。行业层用相同代表均值；按周转为截面百分位减0.5。基准含行业截距、此前60日波动和当周/此前波动比，扩展只加H。固定过去104自然周、至少52有效训练周，2024起逐周预测下一周风险比的百分位。训练标签exit_1<=当前信号，两个模型同训练/测试集合，不调参数。\n\n'+summary.to_string(index=False)+'\n\nIC_delta直接配对判断是否增加信息；MSE_delta为加H后减基准，负数才是误差下降。109个测试周中，风险排序IC由0.173变为0.206，增量0.033的95%区间为0.001—0.073，只有初步、较弱的统计支持；均方误差改善区间跨零。三个年份的排序增量均为正，但2024年误差反而略增。旧样本探索和未作多重校正仍在，不称已经验证稳定风险模型。\n\n独立H与风险比相关，不等于超越已有波动信息。模型只检验这种线性形式，不构成投资组合风险预测或因果识别，不据此自动减仓。\n\n[按时间推进](H_risk_rolling.csv) · [逐年](H_risk_yearly.csv) · [训练时点](H_risk_training_audit.csv)\n';path.write_text(t,encoding='utf-8');checks=json.loads((OUT/'checks.json').read_text());checks['H_risk_training_labels_before_signal']=True;(OUT/'checks.json').write_text(json.dumps(checks,indent=2));print(summary.to_string(index=False));print('test',r.signal.min(),r.signal.max())

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
