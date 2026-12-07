"""Run in cinema_ot. Original author solver and tutorial settings; no overwrite."""
import itertools,time,warnings
import numpy as np
import pandas as pd
import scanpy as sc
from cinemaot.cinemaot import cinemaot_unweighted
from comparison_common import ROOT, OUT, evaluate, dump
from scipy.sparse import issparse

def main():
    a=sc.read_h5ad(ROOT/'data/processed/H3D2_IFNb_control.h5ad')
    r=ROOT/'results'; meta=pd.read_csv(r/'metadata/cell_metadata.csv',index_col=0)
    assert list(meta.index.astype(str))==list(a.obs_names.astype(str))
    a.obsm['X_pca']=np.load(r/'representation/pca.npy')
    d={'x':a.X.toarray() if issparse(a.X) else np.asarray(a.X), 'pca':a.obsm['X_pca'], 't':(a.obs['perturbation']=='IFNb').to_numpy(int), 'types':a.obs['cell_type0528'].astype(str).to_numpy()}
    cases=[(.5,1e-5,1e-3),(.5,1e-5,1e-5),(.5,1e-5,1e-7),(.5,1e-4,1e-7),(.3,1e-5,1e-7),(.15,1e-5,1e-7),(.1,1e-5,1e-7)]
    results=[]; dest=r/'sensitivity'; dest.mkdir(exist_ok=True)
    for th,sm,eps in cases:
        rec={'threshold':th,'smoothness':sm,'eps':eps}; start=time.perf_counter()
        print('Running',rec,flush=True)
        try:
            np.random.seed(0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                z,p,te=cinemaot_unweighted(a,obs_label='perturbation',ref_label='IFNb',expr_label='No stimulation',dim=20,thres=th,smoothness=sm,eps=eps,mode='parametric',preweight_label='cell_type0528')
            rec['warnings']=' | '.join(sorted(set(str(w.message) for w in caught)))
            rec['core_seconds']=time.perf_counter()-start
            rec.update(evaluate(d,z,p,te=np.asarray(te.X)))
            rec['status']='ok'
            rec['strict_marginals']=bool(max(rec['row_marginal_l1_error'],rec['column_marginal_l1_error'])<=1e-5)
        except Exception as e:
            rec.update(status='failed',error=str(e))
        results.append(rec); pd.DataFrame(results).to_csv(dest/'sensitivity.csv',index=False)
        print(rec,flush=True)
    print('Saved',dest/'sensitivity.csv')
if __name__=='__main__': main()
