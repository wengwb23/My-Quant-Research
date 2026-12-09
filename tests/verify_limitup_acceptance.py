"""Check close location, flat-price handling and lagged turnover denominator."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_acceptance import price_features

def main():
    q=pd.DataFrame(dict(open=[9.,10.,9.,9.],high=[12.,10.,12.,12.],low=[8.,10.,8.,8.],close=[11.,10.,11.,13.],pre_close=10.),index=['A','B','C','D'])
    turn=pd.Series(4.,index=q.index);sums=pd.Series(40.,index=q.index);count=pd.Series([20,20,19,20],index=q.index)
    a=price_features(q,turn,sums,count)
    assert np.isclose(a.at['A','log_turn'],np.log(2))
    assert np.isclose(a.at['A','close_location'],.75)
    assert np.isclose(a.at['A','upper_wick'],.25)
    assert np.isclose(a.at['A','day_range'],.4)
    assert np.isnan(a.at['B','close_location']) and np.isnan(a.at['C','log_turn'])
    assert np.isnan(a.at['D','close_location'])
    b=price_features(q,turn*2,sums,count)
    assert np.isclose(b.at['A','log_turn']-a.at['A','log_turn'],np.log(2))
    assert a.close_location.equals(b.close_location)
    print('PASS: lagged denominator, log ratio, close location, wick, flat and invalid prices, missing history')

if __name__=='__main__':main()
