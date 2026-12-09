"""Origin-turnover-only forecast benchmark and independent raw-scale OLS audit."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_turnover_surprise import OUT,BASE,FEATURES

def main():
    source=pd.read_parquet(BASE/'confirmation_panel.parquet');forecast=pd.read_parquet(OUT/'forecast_panel.parquet');audit=pd.read_csv(OUT/'training_audit.csv');parts=[];checks=[]
    for r in audit.itertuples():
        asof=pd.Period(r.month).start_time;z=source[source.horizon.eq(r.horizon)].dropna(subset=FEATURES)
        train=z[z.origin_date.ge(pd.Timestamp(r.train_start))&z.confirm_date.lt(asof)&z.confirm_turn.notna()]
        test=forecast[forecast.horizon.eq(r.horizon)&forecast.lookback.eq(r.lookback)&forecast.train_asof.eq(asof)].copy()
        assert len(train)==r.rows and train.origin_date.nunique()==r.origin_dates
        sectors=sorted(train.sector.unique())[1:]
        def matrix(s,cols):return np.column_stack([np.ones(len(s)),s[cols].to_numpy(),pd.get_dummies(s.sector,dtype=float).reindex(columns=sectors,fill_value=0).to_numpy()])
        beta=np.linalg.lstsq(matrix(train,['v']),train.confirm_turn.to_numpy(),rcond=None)[0]
        test['v_only_forecast']=matrix(test,['v'])@beta;parts.append(test[['row','horizon','lookback','confirm_date','confirm_turn','forecast','v_only_forecast']])
        # Audit several timestamps against an independently assembled unscaled full-model matrix.
        if r.month in ['2022-08','2024-01','2026-11']:
            full=np.linalg.lstsq(matrix(train,FEATURES),train.confirm_turn.to_numpy(),rcond=None)[0]
            assert np.allclose(matrix(test,FEATURES)@full,test.forecast,atol=1e-8)
            checks.append(dict(horizon=r.horizon,lookback=r.lookback,month=r.month,rows=len(test)))
    z=pd.concat(parts,ignore_index=True).dropna(subset=['confirm_turn']);rows=[]
    for (h,w),s in z.groupby(['horizon','lookback']):
        for scope,g in [('all',s)]+[(str(y),p) for y,p in s.groupby(s.confirm_date.dt.year)]:
            a=(g.confirm_turn-g.forecast)**2;b=(g.confirm_turn-g.v_only_forecast)**2
            rows.append(dict(horizon=h,lookback=w,scope=scope,rows=len(g),full_rmse=float(np.sqrt(a.mean())),v_only_rmse=float(np.sqrt(b.mean())),full_r2_vs_v_only=1-float(a.sum()/b.sum())))
    result=pd.DataFrame(rows);result.to_csv(OUT/'v_only_benchmark.csv',index=False)
    (OUT/'independent_forecast_audit.json').write_text(json.dumps(dict(independent_unscaled_ols_matches=True,all_training_sample_sizes_match=True,samples=checks),indent=2),encoding='utf-8')
    lines=['# 起始换手能解释多少预测能力？','','在同样的滚动月份、训练窗口和共同完整样本上，仅以起始V和行业虚拟变量预测确认换手K。该基准不使用当前价格、历史收益、波动、规模、大单信息；不根据收益挑模型。','',
    '比较指标仍是换手预测平方误差，full_r2_vs_v_only=1−SSE_full/SSE_Vonly，正数表示全模型较好。标准化不改变无惩罚OLS预测，本补充用独立构建的未标准化矩阵在多个时点复算，核对原预测。','',
    '| 确认 | 训练窗 | 范围 | 完整模型RMSE | 起始换手基准RMSE | 完整模型增量R² |','|---|---|---|---:|---:|---:|']
    for r in result.itertuples():lines.append(f'| {r.horizon} | {r.lookback} | {r.scope} | {r.full_rmse:.4f} | {r.v_only_rmse:.4f} | {r.full_r2_vs_v_only:.3f} |')
    lines+=['','这不是资金身份或因果机制识别。起始V与K共享当日换手项，预测关系可能包含数学耦合；仅凭关系负向不能宣布经济均值回归。相对滚动训练均值改善预测，也不代表能预测股票收益。未据该基准另行挖掘收益信号。']
    (OUT/'起始换手预测基准复核.md').write_text('\n'.join(lines),encoding='utf-8');print(result[result.scope.eq('all')].round(6).to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
