"""Run in cinema_ot; descriptive baseline plots, no rerun of model."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scanpy as sc
from anndata import AnnData
from comparison_common import ROOT

def main():
    r=ROOT/'results'; out=r/'figures'/'baseline'; out.mkdir(parents=True,exist_ok=True)
    m=json.loads((r/'evaluation/evaluation_summary.json').read_text())
    fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(2)
    ax.bar(x-.18,[m['pca_treatment_auc'],m['pca_cell_type_balanced_accuracy']],.36,label='PCA')
    ax.bar(x+.18,[m['confounder_treatment_auc'],m['confounder_cell_type_balanced_accuracy']],.36,label='CINEMA-OT confounder')
    ax.set_xticks(x,['Treatment AUC','Cell-type balanced accuracy']); ax.set_ylim(0,1.08); ax.legend(); fig.tight_layout(); fig.savefig(out/'representation_metrics.png',dpi=200); plt.close(fig)
    a=sc.read_h5ad(ROOT/'data/processed/H3D2_IFNb_control.h5ad')
    meta=pd.read_csv(r/'metadata/cell_metadata.csv',index_col=0); assert list(meta.index.astype(str))==list(a.obs_names.astype(str))
    for label,z in [('PCA',np.load(r/'representation/pca.npy')[:,:20]),('ICA_confounder',np.load(r/'representation/confounder.npy'))]:
        b=AnnData(z,obs=a.obs[['perturbation','cell_type0528']].copy())
        b.obsm['X_rep']=z; sc.pp.neighbors(b,use_rep='X_rep',random_state=0); sc.tl.umap(b,random_state=0)
        sc.pl.umap(b,color=['perturbation','cell_type0528'],show=False,wspace=.5)
        plt.savefig(out/f'{label}_UMAP.png',dpi=200,bbox_inches='tight'); plt.close('all')
    genes=pd.read_csv(r/'evaluation/gene_treatment_effects.csv')
    genes=genes.nlargest(15,'mean_absolute_effect').sort_values('mean_absolute_effect')
    fig,ax=plt.subplots(figsize=(7,5)); ax.barh(genes.gene,genes.mean_effect); ax.axvline(0,color='black',lw=.7); ax.set_xlabel('Mean signed estimated effect (processed expression)'); fig.tight_layout(); fig.savefig(out/'top_effect_genes.png',dpi=200); plt.close(fig)
    print('Saved baseline figures:',out)
if __name__=='__main__': main()
