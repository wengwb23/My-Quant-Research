"""Summarize issuer-guidance coverage; keep missing coverage and revisions explicit."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd

def main():
 folder=ROOT/'data/earnings_guidance';manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
 frames=[];empty=0
 for path in folder.glob('*.parquet'):
  z=pd.read_parquet(path)
  if z.empty:empty+=1;continue
  assert z.ts_code.eq(path.stem).all();frames.append(z)
 z=pd.concat([g.dropna(axis=1,how='all') for g in frames],ignore_index=True)
 z['announcement']=pd.to_datetime(z.ann_date,errors='coerce');z['period']=pd.to_datetime(z.end_date,errors='coerce')
 annual=z[z.period.dt.strftime('%m%d').eq('1231')]
 revisions=annual.groupby(['ts_code','end_date']).ann_date.nunique()
 status=dict(stocks_complete=manifest['stocks_complete'],stocks_with_guidance=int(z.ts_code.nunique()),stocks_empty=empty,
  rows=len(z),annual_rows=len(annual),annual_stock_years=int(annual[['ts_code','end_date']].drop_duplicates().shape[0]),
  annual_pairs_multiple_announcement_dates=int(revisions.gt(1).sum()),
  rows_flagged_updated=int(z.update_flag.astype(str).isin(['1','1.0']).sum()),
  announcement_start=str(z.announcement.min().date()),announcement_end=str(z.announcement.max().date()),
  scope='381 historical constituents of six industry benchmarks, not all A shares; empty guidance is not negative surprise; multiple announcement dates do not certify immutable revision history')
 (folder/'coverage.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
 annual.groupby(annual.announcement.dt.year).agg(rows=('ts_code','size'),stocks=('ts_code','nunique')).to_csv(folder/'annual_coverage.csv')
 out=ROOT/'research/results/research_etf_earnings_surprise_results'
 lines=['# 公司业绩预告数据库覆盖','','| 项目 | 数量 |','|---|---:|']
 for key,value in status.items():lines.append(f'| {key} | {value} |')
 lines+=['','原始数据位于data/earnings_guidance/，覆盖2019-01-01至2026-11-02查询区间。没有预告的公司或年份不是盈利未改善，更不是低于市场预期。首次公告、修订公告和公告更正须分别处理。','','公司业绩预告库扩容不等于券商预测库扩容。年度“超预期”匹配目前仍仅三只股票8个事件，不能据此宣布已验证ETF行业配置策略。']
 (out/'公司业绩预告数据库覆盖.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(status,ensure_ascii=False,indent=2))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
