"""Retrieve historical CSI/SSE/SZSE dividend index weights in validated yearly slices."""
import os
from pathlib import Path

import pandas as pd
from tushare.pro.client import DataApi

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/etf_index_reference_20261120/s003_dividend_weights'
CODES=('000015.SH','H30269.CSI','399324.SZ')


def main():
    OUT.mkdir(exist_ok=True)
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    api=DataApi(token,timeout=20)
    for code in CODES:
        for year in range(2019,2027):
            path=OUT/f'{code}_{year}.parquet'
            if path.is_file():
                continue
            start=f'{year}0101'
            end=min(f'{year}1231','20261201')
            table=api.query('index_weight',index_code=code,start_date=start,end_date=end,
                            fields='index_code,con_code,trade_date,weight')
            if table.empty:
                print(code,year,'empty',flush=True)
                continue
            if (len(table)>=5000 or not table.index_code.eq(code).all() or
                    not table.trade_date.astype(str).between(start,end).all() or
                    table.duplicated(['con_code','trade_date']).any() or not table.weight.gt(0).all()):
                raise ValueError(f'{code} {year} invalid or capped')
            temp=path.with_suffix('.tmp')
            table.to_parquet(temp,index=False)
            temp.replace(path)
            print(code,year,len(table),table.trade_date.nunique(),flush=True)


if __name__=='__main__':
    main()
