import argparse
from deep_models import run_real
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=100); p.add_argument('--seed',type=int,default=0); a=p.parse_args()
    run_real('invariant',a.epochs,a.seed)
