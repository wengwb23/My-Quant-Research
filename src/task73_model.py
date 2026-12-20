"""Task 73 WLS designs: five-group (weak ref) and three-group reproduction."""
import numpy as np
import pandas as pd


def build_design5(g):
    ind = pd.get_dummies(g.sector, prefix='ind', drop_first=True, dtype=float)
    cols = [np.ones(len(g)), g.m_pos.to_numpy(float), g.m_neg.to_numpy(float),
            g.s_pos.to_numpy(float), g.s_neg.to_numpy(float)]
    names = ['intercept', 'm_pos', 'm_neg', 's_pos', 's_neg']
    for c in ind.columns:
        cols.append(ind[c].to_numpy(float)); names.append(c)
    cols.append(g.S_pct.to_numpy(float)); names.append('S_pct')
    for c in ['mv_r', 'sigma20_r', 'raw20_r', 'turn20_r']:
        cols.append(g[c].to_numpy(float)); names.append(c)
    X = np.column_stack(cols)
    rank = int(np.linalg.matrix_rank(X))
    if rank < X.shape[1]:
        return dict(ok=False, reason='design_rank_deficient', rank=rank, ncols=X.shape[1])
    return dict(ok=True, X=X, names=names, target_idx=np.array([1, 2, 3, 4]), rank=rank, ncols=X.shape[1])


def fit5(des, y, w):
    y = np.asarray(y, float); w = np.asarray(w, float)
    if not (np.isfinite(y).all() and np.isfinite(w).all()):
        return dict(ok=False, reason='nonfinite')
    if np.any(w < 0) or w.sum() <= 0:
        return dict(ok=False, reason='bad_weights')
    use = w > 0
    n, p = des['X'].shape
    if use.sum() <= p:
        return dict(ok=False, reason='no_df')
    sw = np.sqrt(w[use]); Xw = des['X'][use] * sw[:, None]; yw = y[use] * sw
    if np.linalg.matrix_rank(Xw) < p:
        return dict(ok=False, reason='weighted_design_rank_deficient')
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    sse = float(np.sum(resid ** 2)); ybar = float(np.average(y[use], weights=w[use]))
    sst = float(np.sum(w[use] * (y[use] - ybar) ** 2))
    idx = des['target_idx']
    return dict(ok=True, beta=beta, names=des['names'],
                P_m=float(beta[idx[0]]), N_m=float(beta[idx[1]]),
                P_s=float(beta[idx[2]]), N_s=float(beta[idx[3]]),
                df_resid=int(use.sum() - p), rank=int(np.linalg.matrix_rank(Xw)), n=int(use.sum()),
                r2=(1 - sse / sst) if sst > 0 else np.nan, cond=float(np.linalg.cond(Xw)))


def build_design3(g):
    ind = pd.get_dummies(g.sector, prefix='ind', drop_first=True, dtype=float)
    cols = [np.ones(len(g)), g.s_pos.to_numpy(float), g.s_neg.to_numpy(float)]
    names = ['intercept', 's_pos', 's_neg']
    for c in ind.columns:
        cols.append(ind[c].to_numpy(float)); names.append(c)
    cols.append(g.S_pct.to_numpy(float)); names.append('S_pct')
    for c in ['mv_r', 'sigma20_r', 'raw20_r', 'turn20_r']:
        cols.append(g[c].to_numpy(float)); names.append(c)
    X = np.column_stack(cols)
    rank = int(np.linalg.matrix_rank(X))
    if rank < X.shape[1]:
        return dict(ok=False, reason='design_rank_deficient', rank=rank, ncols=X.shape[1])
    return dict(ok=True, X=X, names=names, target_idx=np.array([1, 2]), rank=rank, ncols=X.shape[1])


def fit3(des, y, w):
    y = np.asarray(y, float); w = np.asarray(w, float)
    if not (np.isfinite(y).all() and np.isfinite(w).all()):
        return dict(ok=False, reason='nonfinite')
    if np.any(w < 0) or w.sum() <= 0:
        return dict(ok=False, reason='bad_weights')
    use = w > 0
    n, p = des['X'].shape
    if use.sum() <= p:
        return dict(ok=False, reason='no_df')
    sw = np.sqrt(w[use]); Xw = des['X'][use] * sw[:, None]; yw = y[use] * sw
    if np.linalg.matrix_rank(Xw) < p:
        return dict(ok=False, reason='weighted_design_rank_deficient')
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    sse = float(np.sum(resid ** 2)); ybar = float(np.average(y[use], weights=w[use]))
    sst = float(np.sum(w[use] * (y[use] - ybar) ** 2))
    idx = des['target_idx']
    return dict(ok=True, beta=beta, names=des['names'],
                P_s=float(beta[idx[0]]), N_s=float(beta[idx[1]]),
                df_resid=int(use.sum() - p), rank=int(np.linalg.matrix_rank(Xw)), n=int(use.sum()),
                r2=(1 - sse / sst) if sst > 0 else np.nan, cond=float(np.linalg.cond(Xw)))
