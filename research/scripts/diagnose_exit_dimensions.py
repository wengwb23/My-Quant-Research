"""Expanding-year event diagnostics for the high-breadth exit rule."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from research_fast_slow_A import OUT, ROOT, STORE

DEST=ROOT/'research/results/diagnose_exit_dimensions_results'
BLOCKS={
    '原快慢幅度':['slow15','fast5','zfast'],
    '市场状态':['market_median','down_depth','dispersion','breadth_change'],
    '行业绝对走势':['absolute20','absolute5'],
    '残差变化':['acceleration'],
    '成交参与':['amount_ratio','down_amount_share'],
    '可执行性':['remaining_sessions','fee_fraction'],
}
INTERACTION=['weak_market','unusual_amount','weak_market_x_amount']


def main():
    DEST.mkdir(exist_ok=True)
    e=pd.read_csv(OUT/'matched_exit_events.csv',parse_dates=['signal','next_month'])
    assert e.status.eq('complete').all()
    f=pd.read_parquet(OUT/'weekly_components.parquet')
    f['negative_depth']=f.R20.where(f.R20.lt(0),0).where(f.R20.notna())
    f['positive']=f.R20.gt(0).where(f.R20.notna())
    market=f.groupby('signal').agg(market_median=('R20','median'),down_depth=('negative_depth','mean'),
        dispersion=('R20',lambda x:x.quantile(.75)-x.quantile(.25)),weekly_breadth=('positive','mean'))
    market['breadth_change']=market.weekly_breadth.diff()
    e=e.join(market,on='signal')
    days=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet').index
    for code,g in e.groupby('code'):
        quote=pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').reindex(days)
        px=quote.adj_close
        volume=quote.amount
        features=pd.DataFrame({
            'absolute20':px/px.shift(20)-1,
            'absolute5':px/px.shift(5)-1,
            'signal_close':quote.close,
            'amount_ratio':volume.rolling(5).mean()/volume.shift(5).rolling(20).mean(),
            'down_amount_share':volume.where(px.diff().lt(0),0).rolling(5).sum()/volume.rolling(5).sum(),
        })
        e.loc[g.index,features.columns]=features.reindex(g.signal).to_numpy()
    e['acceleration']=e.fast5/5-e.slow15/15
    e['remaining_sessions']=days.searchsorted(e.next_month)-days.searchsorted(e.signal)
    estimated_amount=e.shares.abs()*e.signal_close
    e['fee_fraction']=np.maximum(5.,estimated_amount*.0005)/estimated_amount
    e['weak_market']=e.market_median.lt(0).where(e.market_median.notna())
    e['unusual_amount']=e.amount_ratio.gt(1).where(e.amount_ratio.notna())
    e['weak_market_x_amount']=e.weak_market.astype(float)*e.unusual_amount.astype(float)
    e.to_csv(DEST/'event_features.csv',index=False)
    columns=sum(BLOCKS.values(),[])
    e[columns]=e[columns].astype(float)
    e=e[np.isfinite(e[columns]).all(axis=1)].copy()
    quadrants=e.groupby(['pool','capital','weak_market','unusual_amount']).agg(
        events=('code','size'),average_hold_return=('hold_return','mean'),
        exit_advantage_cny=('early_exit_advantage_cny','sum'))
    quadrants.to_csv(DEST/'market_volume_quadrants.csv')
    forecasts=[]
    for (pool,capital),g in e.groupby(['pool','capital']):
        for year,test in g.groupby('year'):
            train=g[g.next_month.lt(pd.Timestamp(year=year,month=1,day=1))]
            if len(train)<12:continue
            base=BLOCKS['原快慢幅度']
            models={'历史均值':[],'原快慢幅度':base}
            for block,features in BLOCKS.items():
                if block!='原快慢幅度':models['原快慢＋'+block]=list(dict.fromkeys(base+features))
            models['全部维度']=columns
            models['市场成交主效应']=base+INTERACTION[:2]
            models['市场成交交互']=base+INTERACTION
            y=train.early_exit_advantage
            for model,features in models.items():
                estimate=np.repeat(y.mean(),len(test))
                if features:
                    # Fixed shrinkage; no choice based on test performance.
                    estimate=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(train[features],y).predict(test[features])
                forecasts.append(test[['pool','capital','year','signal','code','amount','early_exit_advantage','early_exit_advantage_cny']].assign(
                    model=model,estimate=estimate,train_events=len(train)))
    p=pd.concat(forecasts,ignore_index=True)
    p['error']=(p.estimate-p.early_exit_advantage)**2
    p['gated_cny']=p.early_exit_advantage_cny.where(p.estimate.gt(0),0)
    p['sells']=p.estimate.gt(0)
    p.to_csv(DEST/'forward_predictions.csv',index=False)
    for keys,name in [(['pool','capital','model'],'summary'),(['pool','capital','year','model'],'annual')]:
        result=p.groupby(keys).agg(events=('error','size'),mse=('error','mean'),sells=('sells','sum'),
            gated_cny=('gated_cny','sum'),always_cny=('early_exit_advantage_cny','sum')).reset_index()
        result['rmse']=np.sqrt(result.pop('mse'))
        result.to_csv(DEST/(name+'.csv'),index=False)
    print(f'{len(e)} complete rows; {len(p)} forecasts')


if __name__=='__main__':
    main()
