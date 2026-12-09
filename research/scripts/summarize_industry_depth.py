"""Paired third-versus-second hierarchy increment and visual diagnostics."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_industry_depth import OUT,daily_mean
from research_limitup_leaders import inference

def main():
    p=pd.read_parquet(OUT/'pair_panel.parquet');q=p[p.kind.isin(['common_l2','common_l3'])].copy();key=['date','l1','unit']
    a=q[q.kind.eq('common_l2')].set_index(key);b=q[q.kind.eq('common_l3')].set_index(key)
    assert a.index.equals(b.index)
    assert a.event_codes.equals(b.event_codes)
    for x,y in zip(a.itertuples(),b.itertuples()):assert set(x.near_codes.split(','))|set(x.far_codes.split(','))==set(y.near_codes.split(','))|set(y.far_codes.split(','))
    z=(b[['next5_diff','median5_diff']]-a[['next5_diff','median5_diff']]).reset_index()
    z['strict']=(a.near_coverage.eq(1)&a.far_coverage.eq(1)&b.near_coverage.eq(1)&b.far_coverage.eq(1)).to_numpy()
    ci=inference(pd.DatetimeIndex(p.date.unique()).sort_values());rows=[]
    for scope,s in [('all',z)]+[(str(y),g) for y,g in z.groupby(z.date.dt.year)]:
        for coverage,r in [('available',s),('all_original_quotes',s[s.strict])]:
            for metric in ['next5_diff','median5_diff']:
                v=daily_mean(r,metric);lo,hi=ci(v);rows.append(dict(scope=scope,coverage=coverage,metric=metric,rows=int(r[metric].notna().sum()),days=len(v),increment=v.mean(),ci_low=lo,ci_high=hi))
    result=pd.DataFrame(rows);result.to_csv(OUT/'third_minus_second.csv',index=False)
    lines=['# 相同事件与股票池：三级是否比二级多提供信息？','','common_l2与common_l3使用同一三级事件单位、相同信号日股票池。逐行断言事件代码相同、股票池并集相同；先计算每对三级价差减二级价差，再按一级行业、日期等权，而不是用两个不相关均值相减。',
    '严格覆盖要求两种层级所有原始股票均有目标报价。这里只改变关联的分组距离，仍不等同于真实题材或资金传递。','','| 范围 | 覆盖 | 目标 | 日数 | 三级相对二级增量 | 95%区间 |','|---|---|---|---:|---:|---|']
    for r in result.itertuples():lines.append(f'| {r.scope} | {r.coverage} | {r.metric} | {r.days} | {r.increment:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','主报告不同时段有效日期可能不同，价格变化也有不同起点，不可把当日、跳空及后续价差直接相加。近似10%组不代表20%组或全部A股；无法满足两侧至少5只股票的行业不进入检验。']
    (OUT/'共同事件下的行业细分增量.md').write_text('\n'.join(lines),encoding='utf-8')
    plot(pd.read_csv(OUT/'summary.csv'),result)
    print(result[result.scope.eq('all')].round(6).to_string(index=False))

def plot(s,increment):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,3,figsize=(16,5.3),layout='constrained')
    q=s[s.scope.eq('all')&s.coverage.eq('available')&s.kind.eq('primary_l2')].set_index('metric').reindex(['prior5_diff','ret_diff','gap_diff','next5_diff'])
    x=np.arange(len(q));axes[0].vlines(x,q.ci_low*100,q.ci_high*100);axes[0].plot(x,q['mean']*100,'o');axes[0].set_xticks(x,['此前五日','信号当天','次日跳空','开盘后五日']);axes[0].set_title('同二级减同一级其他：价格时序')
    q=s[s.scope.str.fullmatch(r'\d{4}')&s.coverage.eq('available')&s.kind.eq('primary_l2')&s.metric.eq('next5_diff')].sort_values('scope');x=np.arange(len(q));axes[1].vlines(x,q.ci_low*100,q.ci_high*100);axes[1].plot(x,q['mean']*100,'o');axes[1].set_xticks(x,q.scope);axes[1].set_title('主比较：后续五日逐年结果')
    q=increment[increment.scope.eq('all')&increment.coverage.eq('available')].set_index('metric').reindex(['next5_diff','median5_diff']);x=np.arange(2);axes[2].vlines(x,q.ci_low*100,q.ci_high*100);axes[2].plot(x,q.increment*100,'o');axes[2].set_xticks(x,['均值','中位数']);axes[2].set_title('相同事件：三级比二级的增量')
    for ax in axes:ax.axhline(0,color='grey',linewidth=.8);ax.set_ylabel('价格差／百分点')
    fig.suptitle('行业关联更近，会带来补涨吗？｜2022—2026，10%组\n线段为95%分块区间；固定名单，次日开盘起算，非净收益账户')
    fig.savefig(OUT/'industry_depth_validation.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
