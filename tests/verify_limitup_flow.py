"""Actual price limits and disclosed-seat aggregation boundary checks."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_flow import classify,canonical_lhb,a_share,bh,OUT

def main():
    frame=pd.DataFrame([dict(pre_close=10.,up_limit=u,down_limit=d,close=c,high=h) for u,d,c,h in [(11,9,11,11),(12,8,12,12),(10.5,9.5,10.5,10.5),(11,9,10.8,11),(0,0,15,15)]])
    z=classify(frame)
    assert z.close_up.tolist()==[True,True,True,False,False]
    assert z.touch_unclosed.tolist()==[False,False,False,True,False]
    assert z.limit_band.iloc[:3].tolist()==['10%','20%','5%']
    assert a_share(pd.Series(['302132.SZ','600000.SH','920001.BJ','123001.SZ'])).tolist()==[True,True,True,False]
    rows=[dict(trade_date='20260101',ts_code='600001.SH',reason=reason,net_amount=net) for reason,net in [('日涨幅偏离值达到7%的前5只证券',40.),('日换手率达到20%的前5只证券',999.),('连续三个交易日内涨幅累计',5000.)]]
    seats=pd.DataFrame([dict(trade_date='20260101',ts_code='600001.SH',reason=rows[0]['reason'],exalter='机构专用',side=side,buy=100.,sell=60.) for side in [0,1]])
    t=canonical_lhb(pd.DataFrame(rows),seats)
    assert len(t)==1 and t.iloc[0].net_amount==40.
    assert t.iloc[0].inst_buy_top5==100. and t.iloc[0].inst_sell_top5==60. and t.iloc[0].inst_top5_difference==40.
    assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
    panel=pd.read_parquet(OUT/'stock_panel.parquet')
    assert not panel.duplicated(['date','ts_code']).any()
    assert not (panel.close_up&panel.touch_unclosed).any()
    # Every abnormal-turnover baseline excludes the current and future observations.
    sample=panel[panel.ts_code.eq('600000.SH')].sort_values('date')
    expected=sample.turnover_rate/sample.turnover_rate.shift(1).rolling(20,min_periods=15).mean()
    np.testing.assert_allclose(sample.abnormal_turnover20,expected,equal_nan=True)
    result=dict(price_limit_not_fixed10=True,unknown_limit_excluded=True,touch_not_closing=True,new302_codes_included=True,multiday_lhb_excluded=True,multiple_reasons_not_added=True,dual_side_seats_not_double_counted=True,bh_correct=True,turnover_past_only=True)
    (OUT/'unit_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
