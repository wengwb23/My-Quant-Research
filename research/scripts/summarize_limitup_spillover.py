"""Distribution and timing diagnostics for fixed non-limit peer cohorts."""
from pathlib import Path
import sys,json,hashlib
from collections import deque
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
OUT=ROOT/'research/results/research_limitup_spillover_results';STORE=ROOT/'data/limitup_flow'

def replay(panel,dates):
    records={int(i):dict(row=int(i),median1=np.nan,median5=np.nan,up_fraction1=np.nan,up_fraction5=np.nan,gap=np.nan,full_day1=np.nan) for i in panel.index}
    byday={day:g for day,g in panel.groupby('date')};pending=[]
    for t,day in enumerate(dates):
        q=pd.read_parquet(STORE/'daily'/f'{day:%Y%m%d}.parquet',columns=['ts_code','open','close','pre_close']).set_index('ts_code')
        keep=[]
        for state in pending:
            state['age']+=1;age=state['age'];prices=q.reindex(state['codes']);r=state['record']
            ratio=prices.close/prices.open if age==1 else prices.close/prices.pre_close
            ratio=ratio.where(np.isfinite(ratio)&ratio.gt(0));state['growth']*=ratio.to_numpy(dtype=float)
            if age==1:
                valid=prices[['open','close','pre_close']].notna().all(axis=1)&prices[['open','close','pre_close']].gt(0).all(axis=1)
                r['gap']=(prices.loc[valid,'open']/prices.loc[valid,'pre_close']-1).mean()
                r['full_day1']=(prices.loc[valid,'close']/prices.loc[valid,'pre_close']-1).mean()
            if age in [1,5]:
                a=state['growth']-1;a=a[np.isfinite(a)]
                r[f'median{age}']=float(np.median(a)) if len(a) else np.nan
                r[f'up_fraction{age}']=float((a>0).mean()) if len(a) else np.nan
                # Independently replay the main pipeline's mean and coverage.
                expected=panel.at[r['row'],f'peer_next{age}'];mean=float(a.mean()) if len(a) else np.nan
                assert np.isclose(expected,mean,atol=1e-12,equal_nan=True)
                assert np.isclose(panel.at[r['row'],f'coverage{age}'],len(a)/len(state['codes']))
            if age<5:keep.append(state)
        pending=keep
        if day in byday:
            for i,row in byday[day].iterrows():
                codes=row.peer_codes.split(',');pending.append(dict(codes=codes,growth=np.ones(len(codes)),age=0,record=records[int(i)]))
        if t%250==0:print('REPLAY',t+1,len(dates),flush=True)
    return pd.DataFrame(records.values()).set_index('row')

def main():
    original=pd.read_parquet(OUT/'sector_peer_panel.parquet')
    # Primary sector evidence only; earlier industry taxonomy and other limit bands stay in main report.
    panel=original[original.date.dt.year.ge(2022)&original.band.eq('10%')].copy()
    manifest=json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))
    dates=pd.DatetimeIndex(pd.to_datetime([d for d in manifest['dates'] if d>='20220101']))
    path=OUT/'peer_distribution.parquet'
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(panel[['date','peer_codes','peer_next1','peer_next5']],index=True).to_numpy().tobytes()+Path(__file__).read_bytes()).hexdigest()
    cacheinfo=OUT/'distribution_cache.json'
    if path.exists() and cacheinfo.exists() and json.loads(cacheinfo.read_text())['fingerprint']==fingerprint:
        extra=pd.read_parquet(path);assert extra.index.equals(panel.index)
    else:
        extra=replay(panel,dates);extra.to_parquet(path);cacheinfo.write_text(json.dumps(dict(fingerprint=fingerprint)))
    panel=panel.join(extra)
    calendar=pd.period_range(dates[0],dates[-1],freq='M');n=len(calendar);rng=np.random.default_rng(2026111403)
    ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def interval(v):
        a=pd.DataFrame({'month':pd.DatetimeIndex(v.index).to_period('M'),'v':v.to_numpy()}).groupby('month').v.agg(['sum','count']).reindex(calendar,fill_value=0)
        den=a['count'].to_numpy()[ix].sum(1);b=a['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
        return np.quantile(b[den>0],[.025,.975]) if len(v)>1 else [np.nan,np.nan]
    metrics=['peer_today','gap','full_day1','peer_next1','peer_next5','median5','up_fraction5'];rows=[];ic=[];daily=[]
    for scope,s in [('all',panel),('market20_up',panel[panel.market20.ge(0)]),('market20_down',panel[panel.market20.lt(0)])]+[(str(y),g) for y,g in panel.groupby(panel.date.dt.year)]:
        for metric in metrics:
            pairs={d:(g.loc[g.heat.eq('hot'),metric].mean(),g.loc[g.heat.eq('cold'),metric].mean()) for d,g in s.groupby('date') if g.heat.eq('hot').any() and g.heat.eq('cold').any()}
            table=pd.DataFrame.from_dict(pairs,orient='index',columns=['hot','cold']).dropna();v=table.hot-table.cold;lo,hi=interval(v)
            rows.append(dict(scope=scope,metric=metric,days=len(v),hot_mean=table.hot.mean(),cold_mean=table.cold.mean(),spread=v.mean(),ci_low=lo,ci_high=hi))
            if scope=='all':
                for day,value in v.items():daily.append(dict(date=day,metric=metric,spread=value))
    for metric in ['peer_next5','median5','up_fraction5']:
        values={}
        for day,g in panel.dropna(subset=[metric]).groupby('date'):
            if len(g)>=5 and g.density.nunique()>1 and g[metric].nunique()>1:values[day]=g.density.corr(g[metric],method='spearman')
        v=pd.Series(values,dtype=float).dropna();lo,hi=interval(v);ic.append(dict(metric=metric,days=len(v),mean_rank_ic=v.mean(),ci_low=lo,ci_high=hi))
    result=pd.DataFrame(rows);result.to_csv(OUT/'timing_and_distribution.csv',index=False);pd.DataFrame(ic).to_csv(OUT/'rank_ic.csv',index=False)
    checks=dict(independent_price_replay_matches=True,distribution_replay_rows=len(panel),primary_band='10%',primary_start='2022',fixed_original_cohorts=True)
    (OUT/'distribution_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    lines=['# 行业涨停后的扩散：价格时序与参与面','','主检验见行业涨停与未涨停同业扩散.md。本补充在原始同业名单上独立重放价格，均值及可观测覆盖与主程序逐行核对。只使用2022—2026年近似10%限幅组，属于同一历史研究的补充，不是独立样本外验证。',
    '同日指信号日未收盘涨停同业的当日价格变化；跳空为下一交易日开盘相对官方昨收；次日日内从开盘到收盘；五日从下一开盘到第五个交易日收盘。中位数和上涨占比用于检查是否只是少数股票抬高平均值。原名单缺报价不补入新股票，缺失偏差仍可能存在。',
    '不同窗口完整报价集合可能不同，组合均值也不能把百分比简单相加；这些不是一条可成交收益曲线。日线不能确定同一天是涨停股先涨还是同业先涨，跳空发生后也不能在前一收盘价买入。','',
    '## 热行业减冷行业：时序分解','','热/冷均值及差值均只在同一天两组都有可观测目标时计算，避免用不同市场日期拼接。上涨占比行的均值为比例，其余行为价格变化；价差为正也不等于热组本身上涨。','','| 范围 | 指标 | 配对日数 | 热/冷组均值 | 差值 | 95%区间 |','|---|---|---:|---|---:|---|']
    labels={'peer_today':'同日未涨停同业均值','gap':'次日跳空','full_day1':'次日全日（昨收基准）','peer_next1':'次日日内','peer_next5':'次日开盘后五日均值','median5':'次日开盘后五日中位数','up_fraction5':'五日上涨股票占比'}
    for r in result[result.scope.isin(['all','market20_up','market20_down'])].itertuples():lines.append(f'| {r.scope} | {labels[r.metric]} | {r.days} | {r.hot_mean:.3%}/{r.cold_mean:.3%} | {r.spread*100:+.3f}个百分点 | [{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}] |')
    lines+=['','## 不依赖冷热分组的连续关系','','每日在有足够行业、密度不全相同的截面计算Spearman排名相关，再按日期等权；5000次6个月分块区间。相关性不是选股命中率，也不是策略收益。','','| 五日目标 | 有效日 | 平均排名相关 | 95%区间 |','|---|---:|---:|---|']
    for r in ic:lines.append(f'| {labels[r["metric"]]} | {r["days"]} | {r["mean_rank_ic"]:+.4f} | [{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}] |')
    lines+=['','逐年价格与参与面结果保存在timing_and_distribution.csv。冷热分组受并列影响，少量涨停的日期可能没有可比较的冷组，不能将配对结果外推到所有冷清市场。连续相关覆盖更多日期，但完全没有密度差异的日期同样没有截面识别信息。',
    '没有真实资金身份、逐笔订单或意图标签，不能把后续反转叫作已证实出货，也不能把后续扩散叫作已证实机构建仓。当前策略和每日看板不变。']
    (OUT/'行业涨停扩散_时序与参与面.md').write_text('\n'.join(lines),encoding='utf-8')
    print(result.query("scope=='all'").round(5).to_string(index=False));print(pd.DataFrame(ic).round(5).to_string(index=False))
    plot(result)

def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,ax=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    metrics=['peer_today','gap','peer_next1','peer_next5'];s=result[result.scope.eq('all')].set_index('metric').reindex(metrics);x=np.arange(len(s))
    ax[0].vlines(x,s.ci_low*100,s.ci_high*100);ax[0].plot(x,s.spread*100,'o');ax[0].axhline(0,color='grey');ax[0].set_xticks(x,['同日同业','次日跳空','次日日内','开盘后五日']);ax[0].set_ylabel('热行业减冷行业／百分点');ax[0].set_title('扩散可能发生在哪一段？（并非可交易收益）')
    s=result[result.scope.str.fullmatch(r'\d{4}')&result.metric.eq('peer_next5')].sort_values('scope');x=np.arange(len(s));ax[1].vlines(x,s.ci_low*100,s.ci_high*100);ax[1].plot(x,s.spread*100,'o');ax[1].axhline(0,color='grey');ax[1].set_xticks(x,s.scope);ax[1].set_ylabel('五日价格差／百分点');ax[1].set_title('逐年一致性：次日开盘之后')
    fig.suptitle('涨停与非涨停同业｜固定原始名单，2022—2026，近似10%限幅组')
    fig.savefig(OUT/'spillover_timing.png',dpi=140);plt.close(fig)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
