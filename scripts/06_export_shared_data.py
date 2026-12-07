"""Run in cinema_ot. Export a shared array dataset and re-solve original ICA representation."""
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from comparison_common import ROOT, OUT, DATA, masks, evaluate, dump, run_and_save

def main():
    r=ROOT/'results'; OUT.mkdir(parents=True,exist_ok=True)
    a=sc.read_h5ad(ROOT/'data/processed/H3D2_IFNb_control.h5ad')
    meta=pd.read_csv(r/'metadata/cell_metadata.csv',index_col=0)
    ids=np.asarray(a.obs_names,dtype=str); assert np.array_equal(ids,meta.index.to_numpy(str))
    d={'x':np.asarray(a.X.toarray() if issparse(a.X) else a.X,dtype=np.float64), 'pca':np.load(r/'representation/pca.npy'), 't':(a.obs.perturbation=='IFNb').to_numpy(int), 'types':a.obs.cell_type0528.to_numpy(str), 'ids':ids, 'genes':np.asarray(a.var_names,dtype=str)}
    assert np.isfinite(d['x']).all() and np.isfinite(d['pca']).all()
    tr,co=masks(d)
    for mask,file in [(tr,'ot_row_cells.csv'),(co,'ot_column_cells.csv')]:
        assert np.array_equal(ids[mask],pd.read_csv(r/'matching'/file).cell_id.to_numpy(str))
    te=sc.read_h5ad(r/'treatment_effect/TE.h5ad'); assert np.array_equal(np.asarray(te.obs_names,dtype=str),ids[tr]); assert np.array_equal(np.asarray(te.var_names,dtype=str),d['genes'])
    z=np.load(r/'representation/confounder.npy'); p=np.load(r/'matching/ot_matrix.npy')
    m,_,_=evaluate(d,z,p,te=np.asarray(te.X))
    m.update(model='M1_original',converged=None)
    dump(OUT/'M1_original'/'metrics.json',m)
    np.savez_compressed(DATA,**d); print('Shared data:',DATA,flush=True)
    run_and_save('M1_ICA_shared_OT',d,z)
if __name__=='__main__': main()
