"""Fetch resource futures daily settlements and check dates and ordering."""
import os
from pathlib import Path
import pandas as pd
from tushare.pro.client import DataApi


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"data/resource_futures"
CODES=["CU.SHF","RB.SHF","JM.DCE","SC.INE"]


def main():
    OUT.mkdir(exist_ok=True)
    api=DataApi(os.getenv("TUSHARE_TOKEN") or (ROOT/"token.txt").read_text(encoding="utf8").strip(),timeout=12)
    for code in CODES:
        parts=[]
        for start,end in [("20140101","20191231"),("20200101","20261204")]:
            q=api.query("fut_daily",ts_code=code,start_date=start,end_date=end,
                        fields="ts_code,trade_date,close,pre_close,settle,pre_settle,vol")
            if not (0<len(q)<2000 and q.trade_date.astype(str).between(start,end).all()
                    and q.ts_code.eq(code).all() and q.trade_date.is_unique):
                raise ValueError(f"{code}: invalid or empty {start}–{end} response")
            parts.append(q)
        q=pd.concat(parts,ignore_index=True).sort_values("trade_date")
        q.to_parquet(OUT/f"{code}.parquet",index=False)
        print(code,len(q),q.trade_date.min(),q.trade_date.max(),flush=True)


if __name__=="__main__":
    main()
