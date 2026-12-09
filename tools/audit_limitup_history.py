"""Independent file inventory audit of the expanded limit-up raw warehouse."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
STORE=ROOT/'data/limitup_flow';OUT=ROOT/'research/results/research_limitup_flow_history_results'

def main():
    m=json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'));rows=m['results'];errors=[]
    assert m['finished'] and m['complete']==m['requested']
    keys=set()
    for r in rows:
        key=(r['api'],r['date']);assert key not in keys;keys.add(key)
        path=STORE/r['api']/f'{r["date"]}.parquet'
        if not path.is_file() or path.stat().st_size!=r['bytes']:errors.append(dict(api=r['api'],date=r['date'],reason='missing or changed size'))
    data=pd.DataFrame(rows);data['year']=data.date.str[:4]
    coverage=data.groupby(['year','api']).agg(files=('date','size'),rows=('rows','sum'),bytes=('bytes','sum')).reset_index()
    OUT.mkdir(exist_ok=True);coverage.to_csv(OUT/'raw_coverage.csv',index=False)
    summary=dict(start=m['start'],end=m['end'],sessions=len(m['dates']),files=len(rows),rows=int(data.rows.sum()),size_gib=float(data.bytes.sum()/1024**3),complete=m['complete'],provider_rate_events=len(m['rate_events']),all_expected_file_sizes_match=not errors,errors=errors,independent_vendor_completeness_not_certified=True)
    (OUT/'download_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    labels={'daily':'日线','stk_limit':'实际涨跌停价','daily_basic':'换手与估值','moneyflow':'大小单与主动成交代理','top_list':'龙虎榜汇总','top_inst':'龙虎榜前五席位'}
    lines=['# 扩大历史数据覆盖','','日期按亚洲/上海交易日理解。原45日研究清单manifest.json和报告保持不变，新历史清单为history_manifest.json。',f'覆盖{m["start"]}至{m["end"]}，{len(m["dates"])}个交易日，{len(rows):,}份日文件；各接口合计{summary["rows"]:,}行（包含不同接口对同一股票日期的重复观测，不能把总行数当独立样本量），约{summary["size_gib"]:.2f}GiB。',
        '下载时逐文件检查返回上限、日期、必要数据非空及适用的主键唯一性；此处再次核对所有预期文件存在和大小。它不能独立证明供应商没有漏报个别股票或修订历史。',
        '## 各年覆盖','','| 年份 | 接口 | 完整交易日日文件 | 原始记录行数 |','|---|---|---:|---:|']
    for r in coverage.itertuples():lines.append(f'| {r.year} | {labels[r.api]} | {r.files} | {r.rows:,} |')
    lines+=['','## 使用边界','','1. 日线的成交额单位为千元，moneyflow金额单位为万元，龙虎榜金额为元；相除前必须统一。',
        '2. 大小单是订单金额与供应商主动成交算法的分类，不代表机构、游资、散户身份；net_mf_amount也不能简单由大小单净额相加重建。',
        '3. 龙虎榜同时有单日、多日口径和多个触发理由，必须分别保存并固定选择口径，不能累加成全市场净流入。',
        '4. 行业成员存续日期使用已缓存的历史区间，分类体系和历史修订仍有时点误差；行业内匹配从2022年开始只作敏感性，2020—2021主检验使用同日同限幅市场匹配。',
        '5. 本次未取得逐笔订单、封单撤单、封板时间和完整题材历史；日线不能据此反推出实际资金目的。',
        '6. 部分原始接口可能包含B股等记录，基础数据完整保留，研究层再明确筛选A股，不把原始行数等同A股投资池。',
        '资料：[moneyflow](https://tushare.pro/document/2?doc_id=170)、[实际涨跌停价](https://tushare.pro/document/2?doc_id=183)、[龙虎榜](https://tushare.pro/document/2?doc_id=106)。']
    (OUT/'扩大数据覆盖与口径.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    assert not errors

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
