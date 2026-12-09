"""Low-breadth downside resilience: broad-pool, observable-state information audit.

Run with python run.py research_low_breadth_resilience.py.
No live-rule edits and no conversion of overlapping labels into account returns.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from research_weak_theme_continuation import block_interval
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/research_low_breadth_resilience_results'
SOURCE = ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet'
STORE = ROOT/'data/etf_full_history_2010'
BASE = ['past5','past20','past60','vol20','activity','beta_m','beta_s','A20',
        'market_past20','market_past60','broad_breadth20']


def build_features(p):
    cache = OUT/'features.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    market = {}
    for code in ['510300.SH','510500.SH']:
        d = pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').sort_index()
        market[code] = d.adj_close
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(
        ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
    px = pd.DataFrame(market).reindex(calendar)
    rr = px.pct_change(fill_method=None)
    m = rr['510300.SH'].to_numpy()
    s = (rr['510500.SH']-rr['510300.SH']).to_numpy()
    design = np.column_stack([np.ones(len(m)),m,s])
    records = []
    for j,(code,g) in enumerate(p.groupby('code')):
        path = STORE/f'daily/{code}.parquet'
        if not path.exists():
            records.extend(dict(signal=r.signal,code=code,status='missing_quote_file') for r in g.itertuples())
            continue
        price = pd.read_parquet(path).set_index('date').sort_index().adj_close.reindex(calendar)
        returns = price.pct_change(fill_method=None).to_numpy()
        for r in g.itertuples():
            row = dict(signal=r.signal,code=code,status='insufficient_prior_history')
            records.append(row)
            i = calendar.get_loc(r.signal)
            if i<251:
                continue
            x=design[i-251:i+1];y=returns[i-251:i+1]
            valid=np.isfinite(x).all(axis=1)&np.isfinite(y)
            short=valid[-60:]
            if valid.sum()<200 or short.sum()<50:
                continue
            x60=x[-60:][short];y60=y[-60:][short]
            down=x60[:,1]<0
            if min(down.sum(),(~down).sum())<10:
                row['status']='insufficient_up_or_down_days';continue
            b252=np.linalg.lstsq(x[valid],y[valid],rcond=None)[0]
            b60=np.linalg.lstsq(x60,y60,rcond=None)[0]
            beta=(b252[1:]+b60[1:])/2
            residual=y60-x60[:,1:]@beta
            stress=float(residual[down].mean()-residual[~down].mean())
            raw_stress=float(y60[down].mean()-y60[~down].mean())
            explained=float((x60[down,1:].mean(axis=0)-x60[~down,1:].mean(axis=0))@beta)
            assert np.isclose(raw_stress,stress+explained,atol=1e-12)
            current=px.iloc[i]/px.iloc[i-20]-1
            a20=r.past20-beta[0]*current.iloc[0]-beta[1]*(current.iloc[1]-current.iloc[0])
            row.update(status='eligible',beta_m=float(beta[0]),beta_s=float(beta[1]),A20=float(a20),
                       stress_contrast=stress,raw_down_mean=float(y60[down].mean()),
                       residual_down_mean=float(residual[down].mean()),raw_stress_contrast=raw_stress,
                       explained_contrast=explained,down_days=int(down.sum()),up_days=int((~down).sum()),
                       market_past60=float(px.iloc[i,0]/px.iloc[i-60,0]-1))
        if j%100==0:
            print('FEATURE',j,flush=True)
    f=pd.DataFrame(records)
    f.to_parquet(cache,index=False)
    return f


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(hypothesis='Past down-market resilience contains incremental industry-selection information beyond unconditional A, beta, momentum and volatility.',
        stress='mean(r_i-beta_m*m-beta_s*s | m<0) minus mean(same residual | m>=0), last60sessions, slopes average252/60 interceptOLS',
        universe='All available broad domestic stock ETF index-text representatives; AH excluded. Original weekly breadth only identifies low-breadth evaluation dates.',
        low='Original frozen industry breadth B20<0.7; market20sign reported separately; no optimized breadth or stress threshold.',
        training='All market states, annual expanding model, training exit4 strictly before test Jan1, equal total weight per signal date, weighted scaling and Ridge alpha1.',
        candidates='Same five slots: lowvol20, A20, raw-down-mean, stress-contrast, base model, model+stress. All choices before future-label checks, no replacements.',
        labels='Existing next natural week open to fourth natural week close, adjusted; all portfolios common complete dates for comparisons.',
        diagnostic_only=True,no_new_OOS=True,no_live_change=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    p=pd.read_parquet(SOURCE)
    original_rows=len(p);excluded_AH=int(p.key.str.contains('AH',case=False).sum())
    p=p[~p.key.str.contains('AH',case=False)].copy()
    mixed=p.key.isin(['富时中国国企开放共赢指数','粤港澳大湾区创新100指数']);mixed_rows=int(mixed.sum());p=p[~mixed].copy()
    f=build_features(p).merge(p[['signal','code']],on=['signal','code'],validate='one_to_one')
    f.groupby('status').size().rename('rows').to_csv(OUT/'feature_exclusions.csv')
    q=p.merge(f,on=['signal','code'],validate='one_to_one')
    breadth=pd.read_parquet(ROOT/'research/results/research_A_signal_horizon_results/weekly_shared_representatives.parquet')
    breadth=breadth.groupby('signal').breadth.agg(['first','nunique']);assert breadth['nunique'].eq(1).all()
    q['original_breadth']=q.signal.map(breadth['first'])
    q['low_breadth']=q.original_breadth.lt(.7)&q.original_breadth.notna()
    broad=p.groupby('signal').past20.apply(lambda v:v.gt(0).sum()/v.notna().sum())
    q['broad_breadth20']=q.signal.map(broad)
    q['feature_valid']=q.status.eq('eligible')&np.isfinite(q[BASE+['stress_contrast','raw_down_mean']]).all(axis=1)
    q.groupby('signal').agg(asof_index_groups=('key','nunique'),valid_rows=('feature_valid','sum'),original_breadth=('original_breadth','first'),missing_labels4=('return_4',lambda v:v.isna().sum())).to_csv(OUT/'period_coverage.csv')
    q=q[q.feature_valid].copy()
    q.to_parquet(OUT/'analysis_panel.parquet',index=False)
    predictions=[];folds=[]
    with threadpool_limits(limits=1):
        for year in range(2020,2027):
            cut=pd.Timestamp(year,1,1)
            train=q[q.exit_4.lt(cut)&q.return_4.notna()&q.signal.lt(cut)]
            test=q[q.signal.dt.year.eq(year)].copy()
            if train.signal.nunique()<100 or len(train)<500 or test.empty:
                continue
            w=1/train.groupby('signal').signal.transform('size');w=w/w.mean()
            for name,cols in [('base',BASE),('plus_stress',BASE+['stress_contrast'])]:
                scaler=StandardScaler().fit(train[cols],sample_weight=w)
                model=Ridge(alpha=1).fit(scaler.transform(train[cols]),train.return_4,sample_weight=w)
                test[name]=model.predict(scaler.transform(test[cols]))
            predictions.append(test)
            folds.append(dict(year=year,training_rows=len(train),training_dates=train.signal.nunique(),last_training_exit=str(train.exit_4.max().date()),test_rows=len(test),test_dates=test.signal.nunique()))
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_parquet(OUT/'forward_predictions.parquet',index=False)
    pd.DataFrame(folds).to_csv(OUT/'folds.csv',index=False)
    events=[];selected=[];excluded=[];ics=[];census=[]
    for signal,g in pred[pred.low_breadth].groupby('signal'):
        if len(g)<10:
            excluded.append(dict(signal=signal,reason='less_than10_asof_valid_groups'));continue
        observed=g[g.return_4.notna()]
        census.append(dict(signal=signal,index_groups=len(g),known=len(observed),missing=len(g)-len(observed),
                           future_up_fraction=observed.return_4.gt(0).mean(),future_mean=observed.return_4.mean(),
                           raw_down_positive_fraction=g.raw_down_mean.gt(0).mean(),
                           stress_vs_beta_correlation=g.stress_contrast.corr(g.beta_m)))
        # Same-date controls, no outcome used to obtain the residualized factor.
        xc=g[['past5','past20','past60','vol20','beta_m','beta_s','A20']].to_numpy()
        xc=np.column_stack([np.ones(len(g)),(xc-xc.mean(0))/np.maximum(xc.std(0),1e-12)])
        residual=g.stress_contrast.to_numpy()-xc@np.linalg.lstsq(xc,g.stress_contrast,rcond=None)[0]
        g=g.copy();g['controlled_stress']=residual
        for name in ['stress_contrast','controlled_stress','raw_down_mean','A20','base','plus_stress']:
            z=g[[name,'return_4']].dropna()
            ics.append(dict(signal=signal,factor=name,IC=z[name].corr(z.return_4,method='spearman'),groups=len(z)))
        choices={name:g.sort_values([col,'liquidity','code'],ascending=[ascending,False,True]).head(5)
                 for name,col,ascending in [('lowvol','vol20',True),('A20','A20',False),('raw_down','raw_down_mean',False),('stress','stress_contrast',False),('base','base',False),('plus_stress','plus_stress',False)]}
        valid=all(len(z)==5 and z.return_4.notna().all() for z in choices.values())
        for name,z in choices.items():
            selected.extend(dict(signal=signal,rule=name,code=r.code,key=r.key,weight=.2,return4=r.return_4) for r in z.itertuples())
        if not valid:
            excluded.append(dict(signal=signal,reason='chosen_label_missing_for_at_least_one_rule'));continue
        row=dict(signal=signal,entry=g.entry.iloc[0],exit4=g.exit_4.iloc[0],year=signal.year,
                 breadth=g.original_breadth.iloc[0],market_past20=g.market_past20.iloc[0],groups=len(g))
        row.update({name:float(z.return_4.mean()) for name,z in choices.items()})
        row['same_pool']=observed.return_4.mean()
        row['increment']=row['plus_stress']-row['base']
        row['stress_vs_lowvol']=row['stress']-row['lowvol']
        events.append(row)
    events=pd.DataFrame(events);ic=pd.DataFrame(ics);census=pd.DataFrame(census)
    events.to_csv(OUT/'date_results.csv',index=False)
    ic.to_csv(OUT/'date_IC.csv',index=False);census.to_csv(OUT/'opportunity_census.csv',index=False)
    pd.DataFrame(selected).to_csv(OUT/'exante_selections.csv',index=False)
    pd.DataFrame(excluded).to_csv(OUT/'excluded_dates.csv',index=False)
    summary=[]
    for col in ['lowvol','A20','raw_down','stress','base','plus_stress','same_pool','increment','stress_vs_lowvol']:
        lo,hi=block_interval(events,col)
        summary.append(dict(rule=col,dates=len(events),mean=events[col].mean(),low=lo,high=hi,positive_fraction=events[col].gt(0).mean()))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'summary.csv',index=False)
    annual=events.groupby('year')[['lowvol','A20','raw_down','stress','base','plus_stress','same_pool','increment']].mean()
    annual.to_csv(OUT/'yearly.csv')
    ci=[]
    for name,g in ic.groupby('factor'):
        lo,hi=block_interval(g,'IC');ci.append(dict(factor=name,dates=len(g),IC=g.IC.mean(),low=lo,high=hi))
    ci=pd.DataFrame(ci);ci.to_csv(OUT/'IC_summary.csv',index=False)
    icdiff=ic.pivot(index='signal',columns='factor',values='IC').reset_index();icdiff['delta']=icdiff.plus_stress-icdiff.base
    low,high=block_interval(icdiff,'delta')
    incremental=dict(mean_IC_increment=icdiff.delta.mean(),low=low,high=high)
    # Observable market state, never conditioning selection on a future market outcome.
    events.assign(state=np.where(events.market_past20.lt(0),'大盘20日下跌','大盘20日不跌')).groupby('state')[['lowvol','stress','base','plus_stress','increment']].agg(['mean','count']).to_csv(OUT/'market_sign_states.csv')
    coverage=dict(catalog_products=len(pd.read_parquet(STORE/'catalog.parquet')),source_panel_rows=original_rows,AH_rows_excluded=excluded_AH,known_mixed_market_rows_excluded=mixed_rows,
                  source_representative_ETF=p.code.nunique(),source_index_name_groups=p.key.nunique(),valid_feature_ETF=q.code.nunique(),valid_feature_indexes=q.key.nunique(),
                  forward_ETF=pred.code.nunique(),forward_indexes=pred.key.nunique(),low_B_ETF=pred[pred.low_breadth].code.nunique(),low_B_indexes=pred[pred.low_breadth].key.nunique(),
                  common_low_B_dates=len(events),first_signal=str(events.signal.min().date()),last_signal=str(events.signal.max().date()),
                  last_label_exit=str(events.exit4.max().date()),feature_first=str(q.signal.min().date()),feature_last=str(q.signal.max().date()),
                  first_test=str(pred.signal.min().date()),last_test=str(pred.signal.max().date()),excluded_low_B_dates=len(excluded),
                  low_B_asof_pool_min=int(census.index_groups.min()),low_B_asof_pool_median=float(census.index_groups.median()),low_B_asof_pool_max=int(census.index_groups.max()),
                  original_B_signal_dates=len(breadth),broad_signal_dates=p.signal.nunique(),common_original_B_dates=p[p.signal.isin(breadth.index)].signal.nunique(),
                  source_quote_end=str(pd.read_parquet(STORE/'daily/510300.SH.parquet').date.max().date()),
                  industry_classification='not required for broad main pool; static index-text groups not independent industries',
                  no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    (OUT/'checks.json').write_text(json.dumps(dict(selection_precedes_future_label_checks=True,no_missing_label_substitutes=True,
        residual_contrast_decomposition_reconciles=True,train_label_exit_before_test_year=True,known_original_breadth_only=True,
        missing_B_not_treated_as_low=True,weighted_scaling_and_regression=True,IC_increment=incremental),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    (annual[['lowvol','stress','base','plus_stress']]*100).rename(columns={'lowvol':'低波五只','stress':'逆势韧性五只','base':'控制模型','plus_stress':'加入韧性'}).plot.bar(ax=axs[0])
    axs[0].axhline(0,color='gray',lw=.8);axs[0].set_title('低广度后四周毛收益均值｜非年度账户收益');axs[0].set_ylabel('%');axs[0].set_xlabel('')
    v=ci.set_index('factor').loc[['raw_down_mean','stress_contrast','controlled_stress','A20','base','plus_stress']]
    axs[1].errorbar(v.IC,range(len(v)),xerr=np.maximum(0,np.vstack([v.IC-v.low,v.high-v.IC])),fmt='o',capsize=3)
    axs[1].set_yticks(range(len(v)),['原始下跌日收益','扣市场后韧性差','再控制趋势等','A20','控制模型','控制模型＋韧性']);axs[1].axvline(0,color='gray',lw=.8);axs[1].set_title('与随后四周收益的排名相关及半年块区间')
    fig.savefig(OUT/'resilience_results.png',dpi=160);plt.close(fig)
    write_report(summary,annual,ci,coverage,incremental,census,events)
    print(summary.to_string(index=False));print(ci.to_string(index=False));print(annual.to_string());print(json.dumps(coverage,ensure_ascii=False))


def write_report(summary,annual,ci,coverage,incremental,census,events):
    def table(x):
        return x.to_markdown(index=False,floatfmt='.5f')
    text=['# 低广度的新维度：逆势韧性是否有独立信息','',
          '本轮只研究原策略低广度状态，不修改S001或看板。先把“市场下跌时少跟跌”和“额外逆势表现”拆开；事前模型与选取后四周毛收益是信息诊断，不是连续净账户。','',
          '## 因子的数学含义','',
          '日简单复权收益r(i,d)=P_adj(i,d)/P_adj(i,d-1)-1，市场因子m(d)=r(510300,d)，风格代理s(d)=r(510500,d)-r(510300,d)。截至信号t的252日和60日分别带截距OLS，斜率均值记βm、βs；至少200/50有效日。沿用A的估计尺度，避免本轮同时优化回看期。',
          '定义e(i,d)=r(i,d)-βm*m(d)-βs*s(d)。在过去60日中按m(d)<0分下跌日D，其他为U，两个集合至少10个有效日。定义C(i,t)=mean_D(e)-mean_U(e)。这里斜率在t估计，用于描述t之前的收益结构，不把这些历史残差当逐日事前预测。',
          'C衡量扣除两类代理后，相对非下跌日的额外下跌日表现。截距在相减时抵消。原始差mean_D(r)-mean_U(r)=βm*(mean_D(m)-mean_U(m))+βs*(mean_D(s)-mean_U(s))+C，代码逐条验证恒等式。另保留原始下跌日均收益，区别“实际逆势上涨”与“只是比模型预期少跌”。',
          '**C大不等于下跌日收益为正，也可能是上涨日表现特别差。** 两因子遗漏的行业/估值/流动性暴露仍可能进入C；它不是资金净流入或主力支持的证据。C=0在指定线性模型下是没有条件均值差的参照，不是推导出的买入临界点。','',
          '## 共同样本的后续收益','',table(summary),'',
          'mean/low/high均为小数比例；如0.01表示1%。lowvol/A20/raw_down/stress分别选最低波动、最高A、最高原始下跌日均收益、最高C的五只。base与plus_stress是年度向前模型所选五只。increment=加入C减控制模型，stress_vs_lowvol=C排序减低波。同一期先选五只，再查未来标签，任一组合所选五只缺标签则全部候选该期不比较，不补选。','',
          '## 逐年事件均值','',table(annual.reset_index()),'',
          '每行是该年低广度信号后四周毛收益的均值，不是该年的账户收益；窗口重叠，不能连乘成年化净值。2026等年份标签未满年。','',
          '## 独立信息检验','',table(ci),'','```json',json.dumps(incremental,indent=2),'```','',
          'controlled_stress先在同一期对过去5/20/60收益、波动、两类Beta和A20横截面投影取残差，再与未来收益算排名相关；没有用未来收益求该投影。它控制已列出的线性混杂，不是彻底风格中性。',
          '预测控制模型为加权标准化后岭回归alpha=1，特征是5/20/60日涨幅、20日波动、活跃度、两Beta、A20、市场20/60收益和广池上涨比例；增强模型只加C。2020—2026逐年训练，训练四周标签必须在测试年元旦前结束；所有状态用于训练，只在原策略B<70%的已知周评价，每周训练总权重相同。参数是固定容量控制，不是市场理论最优值。',
          '半年块2000次区间保留重叠时段，不把ETF数量当独立市场周期；没有校正全部历史多重尝试。样本是已反复探索的旧历史。','',
          '## 机会存在与机会可识别分别统计','',
          f'低广度、特征可用观察周中，随后四周上涨指数组比例平均{census.future_up_fraction.mean():.2%}；过去下跌日实际均收益为正的指数组比例平均{census.raw_down_positive_fraction.mean():.2%}。这些均值分母不同：前者只用已知未来标签，后者用当时特征，不能据此声称准确命中。未来上涨比例绝不作交易输入。','',
          '## 覆盖和时点','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
          '主池使用本地较广境内股票ETF的全部既有指数名称代表，不要求有股票成分，避免缩成百余成分受限池。按原源池当时流动性选代表、名称去重；AH名称及已核实含港股的富时中国国企开放共赢、粤港澳大湾区创新100指数排除；主检验限定A股，跨市场另列账户敏感性。原源池是已建立的相关境内股票ETF子集，并非1870目录所有资产混用；目录中新基金、债券、海外与未进入源面板的品种不强行加入，具体源池资格沿用原归档。退市和更名/改跟踪指数公告时点不完整，不能声称完美无幸存者偏差。',
          '原行业广度只用于确定评价状态；广池指数广度是另一个连续控制变量，不拿后者冒充原B。原B缺失日期未知，不当低广度；本轮2010完整账户数据不支持，近五/三/一年账户也未构造，因为尚处因子信息筛选，没有虚构Alpha/Beta/夏普/回撤/换手。βm/βs是ETF风险暴露，不是策略账户Beta。',
          '逐期源池和特征可用数见period_coverage.csv；252/60预热、两基准历史不足和下跌/非下跌日不足排除见feature_exclusions.csv，未来标签缺失另见excluded_dates.csv。静态名称组不等于独立行业，增加主题数也不等于新增周期。','',
          '## 执行边界','',
          '四周标签按原样本下一周首交易日开盘入、第四自然周末收盘出，使用复权价描述；没有模拟盘口/涨跌停、现金/分红/整手账本。五只各约2000元、一轮全部买卖的最低佣金合计50元，约占一万元0.5%，尚未计滑点；这是成本量级提示，不是准确扣费收益。只有信息增量可靠，才值得构造统一万五最低5元、ETF印花税零的正式现金策略。',
          '后续决策依据应是加入C对同池同日期、跨年份的增量，而非某一原始均值最高。若信息无增量，停止把这条因子加进规则；若仅相对收益提高而绝对收益仍负，也不能据此弱市满仓。','',
          '![逆势韧性检验](resilience_results.png)','',
          '[共同日期收益](date_results.csv) · [逐年](yearly.csv) · [事前选择](exante_selections.csv) · [逐期覆盖](period_coverage.csv) · [训练隔离](folds.csv) · [原始IC](date_IC.csv)']
    (OUT/'低广度逆势韧性与独立信息检验.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
