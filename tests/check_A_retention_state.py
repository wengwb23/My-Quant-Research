"""Holding-state safeguards: eligibility retention, loss of eligibility, independent reset."""
import pandas as pd
from research_A_signal_horizon import retention_targets

def main():
    rows=[];signals=pd.to_datetime(['2026-01-02','2026-01-09','2026-01-16'])
    for week,signal in enumerate(signals):
        for j in range(14):
            a=float(j)
            if week>=1 and j==8:a=12.5
            if week==2 and j==9:a=-10.
            rows.append(dict(signal=signal,entry=signal+pd.Timedelta(days=3),exit=signal+pd.Timedelta(days=10),breadth=.8,code=f'C{j:02d}',A20=a,priorA20=float(j),vol20=.01,forward_return=j/100))
    p=pd.DataFrame(rows);a=retention_targets(p)
    assert 'C09' in a.codes.iloc[1] and 'C08' not in a.codes.iloc[1],'Qualified incumbent retained despite lower rank'
    assert 'C09' not in a.codes.iloc[2] and 'C08' in a.codes.iloc[2],'Lost eligibility exits'
    restart=retention_targets(p[p.signal.ge(signals[1])]);assert 'C08' in restart.codes.iloc[0] and 'C09' not in restart.codes.iloc[0],'Independent account starts without inherited positions'
    prefix=retention_targets(p[p.signal.le(signals[1])]);assert prefix.codes.tolist()==a.codes.iloc[:2].tolist(),'Future observations do not change earlier decisions'
    p['forward_return']=-p.forward_return*100;assert retention_targets(p).codes.tolist()==a.codes.tolist(),'Future labels are not decision inputs'
    print('PASS: retention, eligibility exit, independent reset, prefix and future-label invariance')

if __name__=='__main__':main()
