"""Record when the selected daily ETF shares were actually polled successfully."""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import pandas as pd
from tushare.pro.client import DataApi
from audit_market_weekday_flow import CODES, OUT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("trade_date")
    args=parser.parse_args()
    date=pd.Timestamp(args.trade_date).strftime("%Y%m%d")
    root=Path(__file__).resolve().parents[2]
    api=DataApi(os.getenv("TUSHARE_TOKEN") or (root/"token.txt").read_text(encoding="utf8").strip(),timeout=12)
    frame=api.query("fund_share",trade_date=date,ts_code=",".join(CODES),fields="ts_code,trade_date,fd_share")
    t=datetime.now(timezone(timedelta(hours=8)))
    if not frame.empty:
        assert frame.trade_date.astype(str).eq(date).all() and frame.ts_code.is_unique
        assert set(frame.ts_code)<=set(CODES)
        assert pd.to_numeric(frame.fd_share,errors="coerce").gt(0).all()
    present=sorted(frame.ts_code) if not frame.empty else []
    result=dict(queried_at=t.isoformat(),trade_date=date,observed=present,missing=sorted(set(CODES)-set(present)))
    OUT.mkdir(exist_ok=True)
    path=OUT/"份额可见性抽查.jsonl"
    with path.open("a",encoding="utf8") as f:
        f.write(json.dumps(result,ensure_ascii=False)+"\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
