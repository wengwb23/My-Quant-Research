"""Within current-up/down high-turnover contexts, test extra close-location association."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_limitup_acceptance import OUT
from research_limitup_spillover import two_way_within

def main():
    z=pd.read_parquet(OUT/'acceptance_panel.parquet')
    rank=z.groupby('date').v.rank(pct=True,method='average');z=z[rank.ge(2/3)].copy()
    z['v_x_c']=z.v*(z.c-.5);z['return_squared']=z.peer_today**2
    basic=['v','c','v_x_c'];controls=['peer_today','return_squared','peer_prior20','peer_vol20','peer_logcap','peer_large','density','peer_up0','day_range']
    rows=[]
    for context,s in [('high_turn_up',z[z.peer_today.gt(0)]),('high_turn_down',z[z.peer_today.lt(0)])]:
        s=s.dropna(subset=['peer_next5']+basic+controls).copy();w,iterations=two_way_within(s,['peer_next5']+basic+controls)
        clusters=np.column_stack([pd.factorize(s.date)[0],pd.factorize(s.sector)[0]])
        for model,cols in [('within_context',basic),('current_price_history_controls',basic+controls)]:
            fit=sm.OLS(w.peer_next5,w[cols]).fit(cov_type='cluster',cov_kwds={'groups':clusters})
            for term in basic:
                lo,hi=fit.conf_int().loc[term];rows.append(dict(context=context,model=model,term=term,coef=fit.params[term],ci_low=lo,ci_high=hi,rows=len(s),dates=s.date.nunique(),sectors=s.sector.nunique()))
            # Conditional linear-model contrast, NOT an intervention or a portfolio return.
            median_v=float(s.v.median());a=pd.Series(0.,index=fit.params.index);a['c']=.1;a['v_x_c']=.1*median_v
            effect=float(a@fit.params);se=float(np.sqrt(max(0,a@fit.cov_params()@a)))
            rows.append(dict(context=context,model=model,term='C_plus0.1_at_sample_medianV',coef=effect,ci_low=effect-1.96*se,ci_high=effect+1.96*se,rows=len(s),dates=s.date.nunique(),sectors=s.sector.nunique()))
    result=pd.DataFrame(rows);result.to_csv(OUT/'context_controls.csv',index=False)
    lines=['# 高换手上涨与下跌：分别控制当前价格','','主报告中两组可能处于不同的当日强弱状态。本补充保留预设分组，在高换手上涨、高换手下跌两类内部各做日期/行业固定效应回归，按日期/行业双向聚类。',
    '同一完整样本上比较V、C及V×(C−0.5)的基础模型，与加入当日收益及其平方、过去20日收益/波动、滞后流通市值、大单代理、涨停密度、同业上涨比例和日内振幅的模型。控制当日收益只检验额外关联，不能估计收盘位置的因果效应。',
    'C_plus0.1_at_sample_medianV表示在该组样本V中位数处，模型中C增加0.1的线性对比；它同时组合C与交互项系数，用完整协方差矩阵计算区间。不是未来收益承诺，也不是策略净收益。','','| 情况 | 模型 | 变量/对比 | 系数/收益对比 | 95%区间 | 行业日 |','|---|---|---|---:|---|---:|']
    for r in result.itertuples():lines.append(f'| {r.context} | {r.model} | {r.term} | {r.coef:.6f} | [{r.ci_low:.6f}, {r.ci_high:.6f}] | {r.rows} |')
    lines+=['','数据与行业版本限制同主报告；全部是已探索历史，尚无多重检验校正或真正样本外。价格位置与当前收益有机械关联，控制项选择依赖研究问题；即使出现明确回归系数，也不能宣称已识别资金承接、主力意图或可执行Alpha。原策略不变。']
    (OUT/'分行情控制当前涨幅.md').write_text('\n'.join(lines),encoding='utf-8')
    print(result.round(6).to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
