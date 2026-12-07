"""CPU-only small nonlinear encoders; exploratory transductive analysis."""
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from comparison_common import select

class AE(nn.Module):
    def __init__(self, n, conditional, ntypes):
        super().__init__(); self.conditional=conditional
        self.encoder=nn.Sequential(nn.Linear(n,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,20))
        self.decoder=nn.Sequential(nn.Linear(20+int(conditional),32),nn.GELU(),nn.Linear(32,64),nn.GELU(),nn.Linear(64,n))
        if conditional:
            self.adversary=nn.Sequential(nn.Linear(20+ntypes,32),nn.GELU(),nn.Linear(32,1))
            self.type_head=nn.Linear(20,ntypes)
    def decode(self,z,t):
        return self.decoder(torch.cat([z,t],1) if self.conditional else z)


def train(d,kind='ae',epochs=100,seed=0,threshold=.5,adv_weight=.5,type_weight=.2,verbose=True):
    if kind not in ('ae','invariant'): raise ValueError(kind)
    torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)
    conditional=kind=='invariant'
    # Both encoders see exactly the same first 20 PCs used by the ICA baseline.
    scaler=StandardScaler(); x=torch.tensor(scaler.fit_transform(d['pca'][:,:20]),dtype=torch.float32)
    t=torch.tensor(d['t'],dtype=torch.float32).reshape(-1,1)
    names,idx=np.unique(d['types'],return_inverse=True)
    types=torch.tensor(idx,dtype=torch.long); onehot=F.one_hot(types,len(names)).float()
    model=AE(x.shape[1],conditional,len(names))
    params=list(model.encoder.parameters())+list(model.decoder.parameters())
    if conditional: params+=list(model.type_head.parameters())
    opt=torch.optim.AdamW(params,lr=1e-3,weight_decay=1e-4)
    if conditional: discopt=torch.optim.AdamW(model.adversary.parameters(),lr=1e-3)
    hist=[]; start=time.perf_counter()
    for epoch in range(1,epochs+1):
        totals=np.zeros(4)
        for ind in torch.randperm(len(x)).split(256):
            xb,tb,cb,oh=x[ind],t[ind],types[ind],onehot[ind]
            z=model.encoder(xb)
            # First update discriminator using detached latent, then update encoder adversarially.
            if conditional:
                for _ in range(2):
                    discopt.zero_grad(); logits=model.adversary(torch.cat([z.detach(),oh],1)); dl=F.binary_cross_entropy_with_logits(logits,tb); dl.backward(); discopt.step()
                for p in model.adversary.parameters(): p.requires_grad_(False)
            opt.zero_grad(); pred=model.decode(z,tb); rec=F.mse_loss(pred,xb)
            if conditional:
                adv=F.binary_cross_entropy_with_logits(model.adversary(torch.cat([z,oh],1)),tb)
                typ=F.cross_entropy(model.type_head(z),cb)
                # Ramp adversarial penalty after a short reconstruction warmup.
                strength=adv_weight*min(1.,epoch/20.)
                loss=rec-strength*adv+type_weight*typ
            else:
                adv=torch.zeros(()); typ=torch.zeros(()); loss=rec
            if not torch.isfinite(loss): raise FloatingPointError('Training diverged')
            loss.backward(); torch.nn.utils.clip_grad_norm_(params,5.); opt.step()
            if conditional:
                for p in model.adversary.parameters(): p.requires_grad_(True)
            totals+=np.array([loss.item(),rec.item(),adv.item(),typ.item()])*len(ind)
        vals=totals/len(x); hist.append(dict(epoch=epoch,loss=vals[0],reconstruction_mse=vals[1],adversary_bce=vals[2],type_ce=vals[3]))
        if verbose and (epoch==1 or epoch%20==0 or epoch==epochs): print(f'{kind}: epoch {epoch}/{epochs}, recon MSE={vals[1]:.4f}, adversary BCE={vals[2]:.4f}',flush=True)
    model.eval()
    with torch.no_grad(): z=model.encoder(x).numpy()
    if not np.isfinite(z).all(): raise ValueError('Invalid latent')
    if kind=='ae':
        chosen,xi,keep=select(z,d['t'],threshold)
    else:
        from comparison_common import xi_scores
        chosen=z; xi=xi_scores(z,d['t']); keep=np.ones(z.shape[1],bool)
    info={'training_seconds':time.perf_counter()-start,'epochs':epochs,'seed':seed,'reconstruction_mse':float(hist[-1]['reconstruction_mse']),'xi_threshold':threshold if kind=='ae' else None,'adversarial_weight':adv_weight if conditional else None,'cell_type_loss_weight':type_weight if conditional else None}
    checkpoint={'state_dict':model.state_dict(),'input_mean':torch.tensor(scaler.mean_), 'input_scale':torch.tensor(scaler.scale_), 'cell_types':names.tolist(),'kind':kind,'latent_dim':20}
    return chosen,z,xi,keep,pd.DataFrame(hist),info,checkpoint


def run_real(kind,epochs=100,seed=0):
    from comparison_common import OUT,load_data,run_and_save
    d=load_data(); name='M2_AE_Xi_shared_OT' if kind=='ae' else 'M3_invariant_AE_shared_OT'
    chosen,z,xi,keep,history,info,checkpoint=train(d,kind,epochs=epochs,seed=seed)
    dest=OUT/name; dest.mkdir(parents=True,exist_ok=True)
    np.save(dest/'all_latent.npy',z); pd.DataFrame({'component':np.arange(len(xi))+1,'xi':xi,'retained':keep}).to_csv(dest/'xi_scores.csv',index=False)
    history.to_csv(dest/'training_history.csv',index=False); torch.save(checkpoint,dest/'model.pt')
    run_and_save(name,d,chosen,extra=info)
