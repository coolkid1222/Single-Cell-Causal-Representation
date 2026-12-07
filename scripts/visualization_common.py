"""Plot saved results without training or changing any model outputs."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from comparison_common import ROOT, OUT, load_data, masks

MODELS = {'M1_ICA_shared_OT':'M1 ICA', 'M2_AE_Xi_shared_OT':'M2 AE + Xi', 'M3_invariant_AE_shared_OT':'M3 invariant AE'}
DEST = ROOT / 'results/figures'

def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ('png','pdf'):
        fig.savefig(folder / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

def read_model(name, d):
    p=OUT/name; tr,co=masks(d)
    for mask,fn in [(tr,'ot_row_cells.csv'),(co,'ot_column_cells.csv')]:
        ids=pd.read_csv(p/fn,dtype=str).cell_id.to_numpy()
        if not np.array_equal(ids,d['ids'][mask]): raise ValueError(f'{name}: cell order mismatch')
    z=np.load(p/'embedding.npy'); ot=np.load(p/'ot_matrix.npy'); te=np.load(p/'treatment_effect.npy')
    if z.shape[0]!=len(d['ids']) or ot.shape!=(tr.sum(),co.sum()) or te.shape!=(tr.sum(),len(d['genes'])): raise ValueError(f'{name}: shape mismatch')
    if not all(np.isfinite(a).all() for a in (z,ot,te)) or (ot<0).any() or (ot.sum(1)<=0).any(): raise ValueError(f'{name}: invalid arrays')
    return z,ot/ot.sum(1)[:,None],te,json.loads((p/'metrics.json').read_text())

def umap(z):
    import scanpy as sc
    from anndata import AnnData
    a=AnnData(np.asarray(z,dtype=np.float32)); a.obsm['X_rep']=a.X.copy()
    sc.pp.neighbors(a,use_rep='X_rep',random_state=0); sc.tl.umap(a,random_state=0)
    return a.obsm['X_umap']

def scatter(ax,xy,labels,title):
    labels=np.asarray(labels); rng=np.random.default_rng(0); order=rng.permutation(len(labels))
    cats=np.unique(labels)
    for i,k in enumerate(cats):
        j=order[labels[order]==k]; ax.scatter(xy[j,0],xy[j,1],s=4,alpha=.65,label=str(k),color=plt.get_cmap('tab10')(i%10),rasterized=True)
    ax.set(title=title,xlabel='UMAP 1',ylabel='UMAP 2'); ax.set_xticks([]); ax.set_yticks([])

def type_matrix(d,w):
    tr,co=masks(d); types=np.unique(d['types']); a=d['types'][tr]; b=d['types'][co]
    mat=np.full((len(types),len(types)),np.nan)
    for i,k in enumerate(types):
        if np.any(a==k):
            for j,l in enumerate(types): mat[i,j]=w[a==k][:,b==l].sum(1).mean()
    return types,mat

def heat(ax,types,mat,title):
    im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis'); ax.set_xticks(range(len(types)),types,rotation=45,ha='right'); ax.set_yticks(range(len(types)),types); ax.set(xlabel='Matched control type',ylabel='Treated type',title=title)
    return im

def individual(name):
    d=load_data(); z,w,te,m=read_model(name,d); folder=DEST/name; label=MODELS[name]; p=OUT/name
    note='' if m.get('converged') is True else ' (OT not confirmed converged)'
    xy=umap(z); np.save(p/'visualization_umap.npy',xy)
    fig,axs=plt.subplots(1,2,figsize=(11,5)); scatter(axs[0],xy,np.where(d['t']==1,'IFNb','No stimulation'),label+' | Treatment'); scatter(axs[1],xy,d['types'],label+' | Cell type')
    for ax in axs: ax.legend(markerscale=2,fontsize=8,loc='best')
    save(fig,folder,'latent_umap')
    h=pd.read_csv(p/'training_history.csv'); fig,ax=plt.subplots(figsize=(7,4)); ax.plot(h.epoch,h.reconstruction_mse,label='Reconstruction MSE'); ax.set(xlabel='Epoch',ylabel='Loss',title=label+' reconstruction'); ax.legend(); save(fig,folder,'reconstruction_history')
    if name.startswith('M3'):
        fig,ax=plt.subplots(figsize=(7,4)); ax.plot(h.epoch,h.adversary_bce,label='Adversary BCE'); ax.plot(h.epoch,h.type_ce,label='Cell-type CE'); ax.set(xlabel='Epoch',ylabel='Loss',title=label+' auxiliary objectives'); ax.legend(); save(fig,folder,'auxiliary_history')
    xi=pd.read_csv(p/'xi_scores.csv'); fig,ax=plt.subplots(figsize=(9,4)); ax.bar(xi.component,xi.xi,color=np.where(xi.retained,'#397a91','#c77b55')); ax.set(xlabel='Latent component',ylabel='Chatterjee xi',title=label+' component scores'); ax.set_xticks(xi.component)
    if m.get('xi_threshold') is not None: ax.axhline(m['xi_threshold'],ls='--',label='Filter threshold'); ax.legend()
    save(fig,folder,'xi_scores')
    types,mat=type_matrix(d,w); fig,ax=plt.subplots(figsize=(7,6)); im=heat(ax,types,mat,label+note); fig.colorbar(im,ax=ax,label='Mean conditional matching weight'); save(fig,folder,'cell_type_matching')
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(w.max(1),bins=np.linspace(0,1,31)); ax.set(xlabel='Largest row-normalized weight',ylabel='Treated cells',title=label+note); save(fig,folder,'matching_concentration')
    order=np.argsort(np.abs(te).mean(0))[-15:]; fig,ax=plt.subplots(figsize=(7,6)); ax.barh(d['genes'][order],te.mean(0)[order]); ax.axvline(0,color='black',lw=.8); ax.set(xlabel='Mean signed effect (processed expression)',title=label+note); save(fig,folder,'top_effect_genes')
    print('Saved:',folder)
