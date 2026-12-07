"""Shared exploratory benchmark. OT rows = treated, columns = control."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.decomposition import FastICA, PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'comparison'
DATA = OUT / 'shared_input.npz'
SEED = 0
REG = .15  # entropy parameter for mean squared standardized latent distance
TOL = 1e-5  # global L1 marginal error, not original per-cell eps


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def load_data(path=DATA):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def masks(d):
    return d['t'] == 1, d['t'] == 0


def marginals(d):
    tr, co = masks(d)
    a = np.full(tr.sum(), 1/tr.sum())
    ct, cc = d['types'][tr], d['types'][co]
    b = np.array([np.sum(ct == k)/np.sum(cc == k) for k in cc], float)
    if b.sum() == 0:
        raise ValueError('No shared cell types')
    b /= b.sum()
    return a, b


def xi_scores(z, t, seed=SEED):
    # Chatterjee xi for binary t, random tie breaking for x.
    rng = np.random.default_rng(seed)
    n = len(t); f = rankdata(t, method='max')/n
    g = rankdata(-t.astype(float), method='max')/n
    den = 2*n*np.mean(g*(1-g))
    if den <= 0: raise ValueError('Both treatment groups are required')
    return np.array([1 - np.abs(np.diff(f[np.lexsort((rng.random(n), x))])).sum()/den for x in z.T])


def select(z, t, threshold=.5):
    xi = xi_scores(z, t)
    keep = xi < threshold
    if not keep.any(): raise ValueError('No components pass Xi threshold')
    return z[:,keep], xi, keep


def standard(z):
    z = np.asarray(z, dtype=np.float64)
    if not np.isfinite(z).all(): raise ValueError('Nonfinite representation')
    keep = z.std(axis=0) > 1e-8
    if not keep.any(): raise ValueError('Collapsed representation')
    return StandardScaler().fit_transform(z[:,keep])


def solve_ot(z, d, reg=REG, tol=TOL, max_iter=2500):
    """Same dense entropy-regularized OT for all three embeddings.
    Positive kernel floor prevents zero support; flag nonconvergence explicitly.
    """
    tr, co = masks(d); a,b = marginals(d); positive = b > 0
    z = standard(z)
    cost = cdist(z[tr], z[co][positive], 'sqeuclidean') / z.shape[1]
    # Most costs are moderate at reg=.15; extremely small kernel values floored.
    logk = -cost/reg
    floor_fraction = float(np.mean(logk < -600))
    k = np.exp(np.maximum(logk, -600)); del cost, logk
    bp = b[positive]; v = np.ones(len(bp)); converged = False
    with threadpool_limits(limits=2):
        for it in range(1, max_iter+1):
            u = a / (k @ v)
            v = bp / (k.T @ u)
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                raise FloatingPointError('Nonfinite Sinkhorn scales')
            if it % 10 == 0 or it == max_iter:
                err = np.abs(u*(k @ v)-a).sum()
                if err <= tol:
                    converged=True; break
        p = np.zeros((len(a), len(b)), float)
        p[:,positive] = u[:,None]*k*v[None,:]
    if not np.isfinite(p).all() or (p.sum(axis=1)<=0).any():
        raise FloatingPointError('Invalid OT plan')
    info = {'reg':reg,'iterations':it,'converged':converged,
            'kernel_floor_fraction':floor_fraction}
    return p,info


def probe(z, labels, scoring):
    labels=np.asarray(labels)
    counts=pd.Series(labels).value_counts()
    valid=np.isin(labels,counts[counts>=5].index)
    if len(np.unique(labels[valid])) < 2: return None
    pipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=0))
    cv=StratifiedKFold(5,shuffle=True,random_state=0)
    with threadpool_limits(limits=2):
        return float(cross_val_score(pipe,z[valid],labels[valid],cv=cv,scoring=scoring,error_score='raise').mean())


def evaluate(d,z,p,te=None,info=None,do_probes=True):
    tr,co=masks(d); a,b=marginals(d)
    assert p.shape==(tr.sum(),co.sum())
    assert np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
    w=p/p.sum(1)[:,None]
    same=d['types'][tr,None]==d['types'][None,co]
    x=d['x']; y0=w@x[co]; estimate=x[tr]-y0
    if te is not None:
        if not np.allclose(te,estimate,rtol=1e-5,atol=1e-5):
            raise ValueError('Saved TE differs from recomputed TE; check ordering/numerics')
    entropy=-(w*np.log(np.maximum(w,1e-300))).sum(1)
    common=standard(d['pca'][:,:20]); q=common[tr]; r=common[co]
    pooled=np.sqrt((q.var(0,ddof=1)+r.var(0,ddof=1))/2).clip(1e-12)
    # Common observed PCA includes treatment signals: descriptive, not confounder proof.
    m={ 'latent_dim':int(z.shape[1]),'row_marginal_l1_error':float(np.abs(p.sum(1)-a).sum()),
        'column_marginal_l1_error':float(np.abs(p.sum(0)-b).sum()),
        'cell_type_agreement':float((w*same).sum(1).mean()),
        'independent_matching_agreement':float((same*b[None,:]).sum(1).mean()),
        'mean_maximum_weight':float(w.max(1).mean()),
        'mean_normalized_entropy':float(entropy.mean()/np.log(w.shape[1])),
        'mean_effective_matches':float(np.exp(entropy).mean()),
        'common_pca_smd_before':float(np.mean(np.abs(q.mean(0)-r.mean(0))/pooled)),
        'common_pca_smd_after':float(np.mean(np.abs(q.mean(0)-(w@r).mean(0))/pooled)),
        'te_mean':float(estimate.mean()),'te_std':float(estimate.std())}
    if do_probes:
        m['treatment_auc']=probe(z,d['t'],'roc_auc')
        m['cell_type_balanced_accuracy']=probe(z,d['types'],'balanced_accuracy')
        within=[]; sizes=[]
        for k in np.unique(d['types']):
            mask=d['types']==k
            if min(np.sum(d['t'][mask]==0),np.sum(d['t'][mask]==1))>=10:
                within.append(probe(z[mask],d['t'][mask],'roc_auc')); sizes.append(mask.sum())
        m['within_type_treatment_auc']=float(np.average(within,weights=sizes)) if sizes else None
    if 'y0_true' in d:
        m['counterfactual_rmse']=float(np.sqrt(np.mean((y0-d['y0_true'][tr])**2)))
        m['ite_rmse']=float(np.sqrt(np.mean((estimate-d['ite_true'][tr])**2)))
        m['ate_rmse']=float(np.sqrt(np.mean((estimate.mean(0)-d['ite_true'][tr].mean(0))**2)))
        # Match underlying states, not just cell labels; no exact paired control exists.
        latent=d['state']; dist=cdist(latent[tr],latent[co],'sqeuclidean')/latent.shape[1]
        m['weighted_true_state_rmse']=float(np.sqrt((w*dist).sum(1).mean()))
    if info: m.update(info)
    return m,estimate,y0


def run_and_save(name,d,z,folder=OUT,reg=REG,extra=None):
    start=time.perf_counter(); p,info=solve_ot(z,d,reg=reg)
    info['ot_seconds']=time.perf_counter()-start
    m,te,y0=evaluate(d,z,p,info=info)
    m['model']=name
    if extra: m.update(extra)
    dest=Path(folder)/name; dest.mkdir(parents=True,exist_ok=True)
    np.save(dest/'embedding.npy',z); np.save(dest/'ot_matrix.npy',p)
    np.save(dest/'treatment_effect.npy',te); np.save(dest/'counterfactual.npy',y0)
    tr,co=masks(d)
    pd.Series(d['ids'][tr],name='cell_id').to_csv(dest/'ot_row_cells.csv',index=False)
    pd.Series(d['ids'][co],name='cell_id').to_csv(dest/'ot_column_cells.csv',index=False)
    pd.DataFrame({'gene':d['genes'],'mean_effect':te.mean(0),'mean_absolute_effect':np.abs(te).mean(0)}).to_csv(dest/'gene_effects.csv',index=False)
    dump(dest/'metrics.json',m); print(json.dumps(m,indent=2),flush=True)
    if not info['converged']: print('WARNING: common OT failed L1 tolerance; do not rank as converged.',flush=True)
    return m


def ica_embedding(d,threshold=.5,max_iter=1000):
    with threadpool_limits(limits=2):
        z=FastICA(n_components=20,random_state=0,whiten='arbitrary-variance',max_iter=max_iter).fit_transform(d['pca'][:,:20])
    return select(z,d['t'],threshold)
