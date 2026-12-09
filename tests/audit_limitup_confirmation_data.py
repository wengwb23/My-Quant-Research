"""Independent raw quote/turnover reconstruction of delayed labels across years."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_confirmation import OUT,ACCEPT,STORE

def main():
    p=pd.read_parquet(ACCEPT/'acceptance_panel.parquet').set_index('row');labels=pd.read_parquet(OUT/'confirmation_labels.parquet')
    dates=pd.DatetimeIndex(pd.to_datetime(json.loads((STORE/'history_manifest.json').read_text(encoding='utf-8'))['dates']));checked=[]
    for year in range(2022,2027):
        row=p.index[p.date.dt.year.eq(year)&p.date.dt.month.ge(6)][0];origin=p.loc[row];codes=origin.peer_codes.split(',');t=dates.get_loc(origin.date)
        q={a:pd.read_parquet(STORE/'daily'/f'{dates[t+a]:%Y%m%d}.parquet').set_index('ts_code').reindex(codes) for a in range(1,8)}
        turn={a:pd.read_parquet(STORE/'daily_basic'/f'{dates[t+a]:%Y%m%d}.parquet').set_index('ts_code').turnover_rate.reindex(codes) for a in range(3)}
        for h in [1,2]:
            target=labels[labels.row.eq(row)&labels.horizon.eq(h)].iloc[0]
            price=np.ones(len(codes));k=np.zeros(len(codes))
            for a in range(1,h+1):
                price*=q[a].close.to_numpy()/q[a].pre_close.to_numpy()
                ratio=(turn[a]/turn[0]).where(turn[a].gt(0)&turn[0].gt(0));k+=np.log(ratio.to_numpy())
            valid=np.isfinite(price)&np.isfinite(k)
            assert np.isclose(valid.mean(),target.confirm_coverage)
            if valid.mean()>=.8 and valid.sum()>=5:
                assert np.isclose((price[valid]-1).mean(),target.confirm_price)
                assert np.isclose((k[valid]/h).mean(),target.confirm_turn)
            a=h+1;future=q[a].close.to_numpy()/q[a].open.to_numpy()
            for a in range(h+2,h+6):future*=q[a].close.to_numpy()/q[a].pre_close.to_numpy()
            r=future-1;r=r[np.isfinite(r)]
            assert np.isclose(r.mean(),target.next5) and np.isclose(np.median(r),target.median5)
            assert np.isclose(len(r)/len(codes),target.future_coverage)
            assert target.entry_date==dates[t+h+1] and target.exit_date==dates[t+h+5]
            checked.append(dict(row=int(row),origin=f'{origin.date:%Y-%m-%d}',wait=h,entry=f'{target.entry_date:%Y-%m-%d}',exit=f'{target.exit_date:%Y-%m-%d}'))
    checks=dict(independent_raw_confirmation_and_future_matches=True,samples=checked)
    (OUT/'raw_label_audit.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
