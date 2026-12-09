"""Audit known-offset invariance: changing a target is not automatically new information."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_turnover_surprise import BASE,OUT as PREV,FEATURES
OUT=ROOT/'research/results/research_turnover_identification_audit_results'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=pd.read_parquet(BASE/'confirmation_panel.parquet');pred=pd.read_parquet(PREV/'forecast_panel.parquet');audit=pd.read_csv(PREV/'training_audit.csv');records=[];errors=[]
    for r in audit.itertuples():
        asof=pd.Period(r.month).start_time
        z=source[source.horizon.eq(r.horizon)].dropna(subset=FEATURES)
        train=z[z.origin_date.ge(pd.Timestamp(r.train_start))&z.confirm_date.lt(asof)&z.confirm_turn.notna()]
        test=pred[pred.horizon.eq(r.horizon)&pred.lookback.eq(r.lookback)&pred.train_asof.eq(asof)].copy()
        sectors=sorted(train.sector.unique())[1:]
        def matrix(g):return np.column_stack([np.ones(len(g)),g[FEATURES].to_numpy(),pd.get_dummies(g.sector,dtype=float).reindex(columns=sectors,fill_value=0).to_numpy()])
        y=train.confirm_turn+train.v
        coef=np.linalg.lstsq(matrix(train),y.to_numpy(),rcond=None)[0]
        fitted=matrix(test)@coef
        error=float(np.max(np.abs(fitted-(test.forecast+test.v))))
        assert error<1e-8;errors.append(error)
        mean=y.groupby(train.sector).mean()
        test['offset_baseline']=test.sector.map(mean).fillna(y.mean())-test.v
        records.append(test[['horizon','lookback','confirm_date','confirm_turn','forecast','offset_baseline']])
    p=pd.concat(records,ignore_index=True).dropna(subset=['confirm_turn']);rows=[]
    for (h,w),g in p.groupby(['horizon','lookback']):
        for scope,s in [('all',g)]+[(str(y),v) for y,v in g.groupby(g.confirm_date.dt.year)]:
            a=(s.confirm_turn-s.forecast)**2;b=(s.confirm_turn-s.offset_baseline)**2
            rows.append(dict(horizon=h,lookback=w,scope=scope,rows=len(s),full_rmse=np.sqrt(a.mean()),offset_baseline_rmse=np.sqrt(b.mean()),r2_vs_offset_baseline=1-a.sum()/b.sum()))
    result=pd.DataFrame(rows);result.to_csv(OUT/'offset_baseline.csv',index=False)
    checks=dict(monthly_models=len(errors),maximum_prediction_identity_error=max(errors),target_offset_prediction_identity_verified=True,raw_future_turnover_level_reconstructed=False)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    lines=['# 换目标是否真的改变了研究？','','研究日期2026-11-14，数据截至2026-11-12。独立复算全部208个月度模型，训练日期及样本沿用上一轮。','',
    '令旧目标为K、已知特征为V。把目标改为Z=K+V，如果模型仍使用包含V的同一组特征，无惩罚OLS必然满足预测Z=预测K+V，因而两种写法的残差完全相同。','',
    r'$$\widehat Z=X\widehat\beta_K+V,\qquad Z-\widehat Z=K-\widehat K.$$','',
    '这是设计矩阵包含V时的线性代数恒等式。将基准也作相同变换，误差和相对预测成绩都不变。若换目标后R²改变，必须首先检查基准是否也改变，不能直接宣布剥除了机械关系。',
    '本轮构造的是代数目标Z，不冒称已重建未来换手水平：原行业V与K可能在不同有效股票子集上平均。真正的水平研究必须在同一股票集合上重建原始换手、历史基准和未来换手，并提出不同、可检验的经济限制。','',
    '补充一个可执行预测时点上的简单基准：用过去训练期各行业的平均Z，减去当前V，预测K。该基准将V的系数固定为−1；它与旧行业均值基准不同，比较用于检查基准敏感性，不是优化收益。','','| 等待 | 训练窗 | 全模型RMSE | 固定−1基准RMSE | 全模型相对R² |','|---|---|---:|---:|---:|']
    for r in result[result.scope.eq('all')].itertuples():lines.append(f'| {r.horizon} | {r.lookback} | {r.full_rmse:.4f} | {r.offset_baseline_rmse:.4f} | {r.r2_vs_offset_baseline:.3f} |')
    lines+=['','该固定系数基准可能很差；全模型胜过它也不识别资金行为。此处没有新增价格收益规则，没有调参挑最佳策略，也没有修改ETF执行文件。检查结果见checks.json。']
    (OUT/'目标变换与识别复核.md').write_text('\n'.join(lines),encoding='utf-8')
    print(result[result.scope.eq('all')].round(6).to_string(index=False));print(checks)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
