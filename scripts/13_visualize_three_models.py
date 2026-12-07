"""Compare exactly the three shared-OT models; never silently omit a model."""
from visualization_common import *

def main():
    d=load_data(); names=list(MODELS); labels=list(MODELS.values()); folder=DEST/'three_model_comparison'
    records=[read_model(n,d) for n in names]; metrics=[r[3] for r in records]
    labels=[l if m.get('converged') is True else l+'*' for l,m in zip(labels,metrics)]
    if any(m.get('converged') is not True for m in metrics): print('WARNING: * indicates OT convergence not confirmed; do not rank these models as converged.')
    fig,axs=plt.subplots(2,3,figsize=(15,9))
    for i,(z,w,te,m) in enumerate(records):
        xy=umap(z); scatter(axs[0,i],xy,np.where(d['t']==1,'IFNb','No stimulation'),labels[i]); scatter(axs[1,i],xy,d['types'],labels[i]);
    axs[0,-1].legend(markerscale=2,fontsize=8); axs[1,-1].legend(markerscale=2,fontsize=8); fig.suptitle('Separate UMAP fits: axes and distances are not directly comparable'); save(fig,folder,'three_model_umap')
    keys=['treatment_auc','within_type_treatment_auc','cell_type_balanced_accuracy','cell_type_agreement']
    titles=['Treatment AUC','Within-type treatment AUC','Cell-type balanced accuracy','Same-type matching weight']
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,k,title in zip(axs.flat,keys,titles):
        vals=[m.get(k) for m in metrics]; vals=[np.nan if v is None else v for v in vals]; ax.bar(labels,vals); ax.set_ylim(0,1.08); ax.set_title(title); ax.tick_params(axis='x',rotation=15)
        if 'auc' in k: ax.axhline(.5,ls='--',color='gray')
        for i,v in enumerate(vals): ax.text(i,v+.02 if np.isfinite(v) else .03,f'{v:.3f}' if np.isfinite(v) else 'N/A',ha='center')
    fig.suptitle('Exploratory real-data metrics (*: OT convergence not confirmed)'); save(fig,folder,'representation_matching_metrics')
    fig,axs=plt.subplots(1,3,figsize=(16,5))
    for ax,rec,label in zip(axs,records,labels):
        types,mat=type_matrix(d,rec[1]); im=heat(ax,types,mat,label); fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    save(fig,folder,'matching_type_heatmaps')
    fig,ax=plt.subplots(figsize=(8,5)); bins=np.linspace(0,1,31)
    for rec,label in zip(records,labels): ax.hist(rec[1].max(1),bins=bins,histtype='step',density=True,lw=1.7,label=label)
    ax.set(xlabel='Largest row-normalized weight',ylabel='Density',title='Matching concentration (not accuracy)'); ax.legend(); save(fig,folder,'matching_concentration')
    # Same genes in every panel; selected by largest pooled absolute effect.
    te=np.stack([r[2].mean(0) for r in records]); order=np.argsort(np.mean(np.stack([np.abs(r[2]).mean(0) for r in records]),axis=0))[-20:][::-1]; v=max(np.abs(te[:,order]).max(),1e-12)
    fig,ax=plt.subplots(figsize=(7,8)); im=ax.imshow(te[:,order].T,cmap='RdBu_r',vmin=-v,vmax=v,aspect='auto'); ax.set_xticks(range(3),labels,rotation=20,ha='right'); ax.set_yticks(range(len(order)),d['genes'][order]); fig.colorbar(im,ax=ax,label='Mean signed effect (processed expression)'); ax.set_title('Estimated effects on a common gene set'); save(fig,folder,'gene_effect_heatmap')
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(3); ax.bar(x-.18,[m['row_marginal_l1_error'] for m in metrics],.36,label='Row'); ax.bar(x+.18,[m['column_marginal_l1_error'] for m in metrics],.36,label='Column'); ax.set_yscale('symlog',linthresh=1e-12); ax.axhline(1e-5,ls='--',color='gray',label='Shared tolerance'); ax.set_xticks(x,labels); ax.set_ylabel('Marginal L1 error'); ax.legend(); save(fig,folder,'ot_marginal_errors')
    # Plot paired-seed simulation results only if all three models converged for that seed.
    p=ROOT/'results/simulation/simulation_runs.csv'
    if p.exists():
        s=pd.read_csv(p)
        if {'status','converged','ica_converged','ite_rmse','scenario','seed','model'}.issubset(s.columns):
            good=s[(s.status=='ok') & (s.converged.astype(str).str.lower()=='true') & (s.ica_converged.astype(str).str.lower()!='false')]
            for scenario,g in good.groupby('scenario'):
                pivot=g.pivot(index='seed',columns='model',values='ite_rmse').reindex(columns=names).dropna()
                if pivot.empty: continue
                fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(3)
                for _,row in pivot.iterrows(): ax.plot(x,row.to_numpy(), 'o-',alpha=.45,color='gray')
                ax.plot(x,pivot.mean().to_numpy(),'o-',lw=2,label='Mean'); ax.set_xticks(x,list(MODELS.values())); ax.set(ylabel='ITE RMSE',title=f'{scenario}: {len(pivot)} complete paired seeds'); ax.legend(); save(fig,folder,f'simulation_{scenario}_ite_rmse')
    print('Saved:',folder)
if __name__=='__main__': main()
