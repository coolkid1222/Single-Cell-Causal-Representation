"""Run in either environment (matplotlib needed)."""
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from comparison_common import OUT,ROOT

def main():
    names=['M1_original','M1_ICA_shared_OT','M2_AE_Xi_shared_OT','M3_invariant_AE_shared_OT']
    records=[]
    for name in names:
        path=OUT/name/'metrics.json'
        if path.exists(): records.append(json.loads(path.read_text()))
        else: print('Missing:',name)
    if not records: raise FileNotFoundError('Run 06 first')
    df=pd.DataFrame(records); df.to_csv(OUT/'comparison_summary.csv',index=False)
    cols=['model','treatment_auc','within_type_treatment_auc','cell_type_balanced_accuracy','cell_type_agreement','row_marginal_l1_error','column_marginal_l1_error','converged']
    print(df.reindex(columns=cols).to_string(index=False))
    short={'M1_original':'M1 original','M1_ICA_shared_OT':'M1 shared OT','M2_AE_Xi_shared_OT':'M2 AE + Xi','M3_invariant_AE_shared_OT':'M3 invariant AE'}
    fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(df)); metrics=['treatment_auc','within_type_treatment_auc','cell_type_balanced_accuracy','cell_type_agreement']; labels=['Treatment AUC','Within-type AUC','Cell-type balanced accuracy','Same-type agreement']
    for i,(k,l) in enumerate(zip(metrics,labels)): ax.bar(x+(i-1.5)*.19,df[k],.19,label=l)
    ax.set_xticks(x,[short[n] for n in df.model]); ax.set_ylim(0,1.12); ax.axhline(.5,ls='--',color='gray',lw=.8); ax.legend(ncol=2); ax.set_title('Exploratory real-data comparison (not counterfactual accuracy)'); fig.tight_layout(); fig.savefig(OUT/'model_comparison.png',dpi=220); plt.close(fig)
    # Visualize nonlinear model representation training histories.
    for name in names[2:]:
        p=OUT/name/'training_history.csv'
        if not p.exists(): continue
        h=pd.read_csv(p); fig,ax=plt.subplots(figsize=(6,3.5)); ax.plot(h.epoch,h.reconstruction_mse); ax.set(xlabel='Epoch',ylabel='Reconstruction MSE',title=short[name]); fig.tight_layout(); fig.savefig(OUT/name/'training_curve.png',dpi=180); plt.close(fig)
    # Sensitivity figures are optional.
    p=ROOT/'results/sensitivity/sensitivity.csv'
    if p.exists():
        s=pd.read_csv(p); s=s[s.status=='ok']
        if len(s):
            lab=[f'xi={r.threshold:g}\ns={r.smoothness:g}\neps={r.eps:g}' for r in s.itertuples()]
            fig,ax=plt.subplots(figsize=(10,4)); ax.plot(range(len(s)),s.row_marginal_l1_error,'o-'); ax.set_yscale('symlog',linthresh=1e-9); ax.set_xticks(range(len(s)),lab,fontsize=8); ax.set_ylabel('Row marginal L1 error'); fig.tight_layout(); fig.savefig(p.parent/'sensitivity_marginals.png',dpi=200); plt.close(fig)
    print('Saved:',OUT/'comparison_summary.csv')
if __name__=='__main__': main()
