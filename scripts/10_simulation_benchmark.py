"""Known potential outcomes: independent cells, not artificial paired observations."""
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.special import expit
from comparison_common import ROOT, ica_embedding, solve_ot, evaluate, dump
from deep_models import train


def simulate(seed,scenario,n=1200,g=80):
    rng=np.random.default_rng(seed); typ=rng.integers(0,4,n); s=rng.normal(size=(n,4)); oh=np.eye(4)[typ]
    state=np.c_[oh,s]
    nonlinear=np.c_[state,np.sin(s),s[:,0]*s[:,1],s[:,2]**2-1]
    W=rng.normal(0,.45,(nonlinear.shape[1],g)); y0=nonlinear@W+rng.normal(0,.15,(n,g))
    # Heterogeneous effects: depend on both type and continuous pre-treatment state.
    delta=np.zeros((n,g)); delta[:,:20]=.8+oh@rng.normal(0,.35,(4,20))+np.tanh(s[:,:2])@rng.normal(0,.45,(2,20))
    delta[:,20:30]=-.55+.25*s[:,2,None]
    p=np.full(n,.5) if scenario=='randomized' else expit(.7*s[:,0]-.45*s[:,1]+np.array([-.8,-.2,.3,.8])[typ])
    t=rng.binomial(1,p); x=y0+t[:,None]*delta
    pca=PCA(n_components=20,random_state=0).fit_transform(x)
    return {'x':x,'pca':pca,'t':t,'types':np.asarray([f'Type{k}' for k in typ]),'ids':np.array([f'cell_{i}' for i in range(n)]),'genes':np.array([f'gene_{i}' for i in range(g)]),'y0_true':y0,'ite_true':delta,'state':state}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--epochs',type=int,default=80); p.add_argument('--n',type=int,default=1200); args=p.parse_args()
    out=ROOT/'results/simulation'; out.mkdir(parents=True,exist_ok=True); records=[]
    for scenario in ['randomized','confounded']:
        for seed in range(args.seeds):
            d=simulate(seed,scenario,args.n); np.savez_compressed(out/f'data_{scenario}_{seed}.npz',**d)
            for name,kind in [('M1_ICA_shared_OT','ica'),('M2_AE_Xi_shared_OT','ae'),('M3_invariant_AE_shared_OT','invariant')]:
                print(scenario,seed,name,flush=True)
                try:
                    if kind=='ica':
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always')
                            z,_,_=ica_embedding(d)
                        ica_ok=not any('FastICA did not converge' in str(w.message) for w in caught)
                        warning_text=' | '.join(sorted(set(str(w.message) for w in caught)))
                    else:
                        z,*_=train(d,kind,epochs=args.epochs,seed=seed,verbose=False)
                        ica_ok=None; warning_text=''
                    pmat,info=solve_ot(z,d); m,_,_=evaluate(d,z,pmat,info=info)
                    m.update(model=name,scenario=scenario,seed=seed,status='ok',ica_converged=ica_ok,warnings=warning_text); print(m['ite_rmse'],m['converged'],flush=True)
                except Exception as e: m=dict(model=name,scenario=scenario,seed=seed,status='failed',error=str(e)); print(m,flush=True)
                records.append(m); pd.DataFrame(records).to_csv(out/'simulation_runs.csv',index=False)
    df=pd.DataFrame(records); valid=df[(df.status=='ok') & (df.converged==True)] if 'converged' in df else df.iloc[:0]
    metrics=['ite_rmse','counterfactual_rmse','ate_rmse','weighted_true_state_rmse','cell_type_agreement','treatment_auc','within_type_treatment_auc']
    if len(valid):
        summary=valid.groupby(['scenario','model'])[metrics].agg(['mean','std','count']); summary.columns=['_'.join(c) for c in summary.columns]; summary.to_csv(out/'simulation_summary.csv'); print(summary.to_string())
    print('Saved',out/'simulation_runs.csv','; only OT-converged runs included in summary. Check ica_converged separately.')
    if len(valid):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(9,4)); x=np.arange(3); names=['M1_ICA_shared_OT','M2_AE_Xi_shared_OT','M3_invariant_AE_shared_OT']
            for i,scenario in enumerate(['randomized','confounded']):
                g=valid[valid.scenario==scenario].groupby('model').ite_rmse.agg(['mean','std']).reindex(names)
                ax.bar(x+(i-.5)*.34,g['mean'],.34,yerr=g['std'].fillna(0),label=scenario,capsize=3)
            ax.set_xticks(x,['M1 ICA','M2 AE+Xi','M3 invariant AE']); ax.set_ylabel('ITE RMSE (lower is better)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'simulation_ite_rmse.png',dpi=220); plt.close(fig)
        except ImportError: print('matplotlib missing: CSV saved, figure skipped')
if __name__=='__main__': main()
