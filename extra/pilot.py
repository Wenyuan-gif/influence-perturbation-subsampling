"""Sensitivity of oracle linearized risk to pilot size. Run with pinned dependencies."""
import csv,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'simulation'))
import engine as e
import numpy as np

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    seed, fixed, n=2026102603,2000001,10000
    budgets=range(1000,5001,1000)
    data=[]
    for c in range(1,13):
        model,dgp=e.CASES[c]
        X,y,_=e.generate(c,n,fixed,seed)
        beta,_=e.fit(X,y,np.ones(n),model)
        h=e.subset_influence(X,y,beta,model,np.ones(n),n)
        a=np.einsum('ij,ij->i',h,h)
        opt={r:e.protected_design(a,r)[2] for r in budgets}
        for k in range(100):
            for n0 in [50,100,200,500,1000]:
                p=e.setup_pilot(X,y,model,n0,e.rng(seed,c,fixed,1217,n0,k))
                scores=p['a']
                for r in budgets:
                    pi,s,_,_=e.protected_design(scores,r)
                    value=float((a/pi).sum())
                    if value<opt[r]*(1-1e-10):raise ValueError('Risk below oracle')
                    data.append([c,model,dgp,k,n0,r,s,value,opt[r],100*(value/opt[r]-1)])
    with (out/'pilot_draws.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('case model covariates pilot n0 r s objective oracle excess_percent'.split())
        w.writerows(data)
if __name__=='__main__':
    run(ROOT/'generated')
