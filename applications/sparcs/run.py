from pathlib import Path
from time import perf_counter as clock
import csv, json, hashlib, platform, sys, zipfile
import engine as e
import numpy as np

ROOT=Path(__file__).resolve().parent
SEED=20261120
smoke='--smoke' in sys.argv
r,m,M=10000,200,(2 if smoke else 50)
repeat=2 if smoke else 30
out=ROOT/('smoke_results' if smoke else 'formal_results')
out.mkdir(exist_ok=True)

def run_method(method,rep):
    result={}
    begin=clock()
    pilot=None
    if method=='new':
        ix=e.rng(SEED,rep,102).choice(n,2000,replace=False)
        xp=X[ix]
        pilot,_=e.fit(xp,y[ix],np.ones(2000),'linear',penalty=.0005)
        inv=e.spd_inverse((xp.T@xp+np.eye(X.shape[1]))/2000)
        tick=clock()
        a=((Z@pilot)[g]-y)**2*np.sum((Z@inv.T)**2,axis=1)[g]
        pi,s,J,J0=e.protected_design(a,r)
        result.update(J_drop_pct=100*(1-J/J0),certainty=s,pilot_seconds=tick-begin,score_design_seconds=clock()-tick)
    else:
        pi=np.full(n,r/n)
    fits=[]
    for outer in range(M):
        obj=e.perturb_outer(X,y,'linear',pi,'gamma',[m],e.rng(SEED,rep,outer,201),lambda k:e.rng(SEED,rep,outer,k,301),start=pilot)
        snap=obj['snapshots'][str(m)]
        if snap['status']!='ok':
            raise RuntimeError(str(snap.get('error',snap['status'])))
        fits.append(snap)
        if (outer+1)%10==0:
            print(f'  {method} {outer+1}/{M}',flush=True)

    tick=clock()
    beta,D,T,_=e.combine(fits,weighted='paper_original' if method=='paper' else True)
    result.update(seconds=clock()-begin,combine_seconds=clock()-tick,beta=beta.tolist(),
                  se_D=np.sqrt(np.diag(D)).tolist(),se_T=np.sqrt(np.diag(T)).tolist())
    for key in ('sampling_seconds','weight_seconds','fit_seconds','variance_seconds'):
        result[key]=sum(row[key] for row in fits)
    return result

def save_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

if __name__=='__main__':
    start=clock()
    path=ROOT/'data.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    sys.path.insert(0, str(ROOT.parent))
    from prepare import verify_arrays
    with np.load(path) as data:
        verify_arrays('sparcs', data)
        Z,g,y,labels=(data[k] for k in ('Z','g','y','labels'))
    X=Z[g];n=len(y)
    prep=clock()-start
    tick=clock()
    full=np.linalg.solve(X.T@X,X.T@y)
    elapsed=clock()-tick
    metadata=dict(seed=SEED,r=r,inner=m,outer=M,distribution='gamma',pilot=2000,replicates=repeat,
                  n=n,labels=labels.tolist(),full=full.tolist(),full_seconds=elapsed,
                  prepare_seconds=prep,python=sys.version,numpy=np.__version__,machine=platform.node(),data_sha256=digest)
    meta=out/'metadata.json'
    if meta.exists():
        old=json.loads(meta.read_text())
        for k in ('seed','r','inner','outer','replicates','machine','numpy','data_sha256'):
            if old[k]!=metadata[k]:raise RuntimeError('Resume mismatch: '+k)
    else:save_json(meta,metadata)
    records=[]
    for rep in range(repeat):
        path=out/f'pair_{rep+1:03}.json'
        if path.exists():
            records.append(json.loads(path.read_text()))
            print(f'Resumed {rep+1}/{repeat}',flush=True)
            continue
        order=['paper','new'] if rep%2==0 else ['new','paper']
        row=dict(rep=rep+1,order=order)
        for method in order:
            print(f'Pair {rep+1}/{repeat}: {method}',flush=True)
            row[method]=run_method(method,rep)
        save_json(path,row)
        records.append(row)
    with (out/'paired_mse.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['coefficient','full','paper_MSE','new_MSE','new_minus_paper','paired_MCSE','pairs'])
        for j,label in enumerate(labels):
            errors=[np.array([(row[k]['beta'][j]-full[j])**2 for row in records]) for k in ('paper','new')]
            diff=errors[1]-errors[0]
            w.writerow([label,full[j],errors[0].mean(),errors[1].mean(),diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff)),len(diff)])
    archive=ROOT/('smoke_check.zip' if smoke else 'SPARCS_30pairs_results.zip')
    temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            if path.name == 'metadata.json':
                public = json.loads(path.read_text(encoding='utf-8'))
                public.pop('machine', None)
                z.writestr(path.name, json.dumps(public, indent=2))
            elif path.suffix in ('.json', '.csv'):
                z.write(path,path.name)
    temp.replace(archive)
    print('Finished:',archive,flush=True)
