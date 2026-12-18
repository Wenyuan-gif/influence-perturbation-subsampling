"""Conditional paired comparisons. No simulation runs on import."""
import csv
import hashlib
import functools
from pathlib import Path
import engine as e
import numpy as np

ROOT = Path(__file__).resolve().parent
N, PILOT, SEED, FIXED = 10000, 200, 2026102603, 2000001
REPS, OUTER, INNER = 200, 20, 200
DESIGNS = [(c,r) for r in (1000,3000) for c in (1,3,5,7,9,11)]
ARMS = ['IF0','IF10','IF25','IF50','Adaptive']

@functools.lru_cache(None)
def archive():
    with (ROOT/'adaptive.csv').open(newline='',encoding='utf8') as f:
        data = list(csv.DictReader(f))
    ref = {(int(a['case']),int(a['r']),int(a['rep'])):a for a in data}
    if len(data)!=len(ref) or set(ref)!={(c,r,k) for c,r in DESIGNS for k in range(REPS)}:
        raise ValueError('Incomplete adaptive reference')
    return ref

def vector(row,name):
    return np.array([float(row[name+str(i)]) for i in range(3)])

@functools.lru_cache(None)
def setup(c,r):
    X,y,_ = e.generate(c,N,FIXED,SEED)
    model = e.CASES[c][0]
    pilot = e.setup_pilot(X,y,model,PILOT,e.rng(SEED,c,FIXED,102))
    full,_ = e.fit(X,y,np.ones(N),model)
    a = pilot['a']
    pi,s,j,_ = e.protected_design(a,r,.5)
    order = np.argsort(-a,kind='stable')
    designs = {}
    for arm,h in zip(ARMS,[0,r//10,r//4,r//2,s]):
        probs = np.full(N,(r-h)/(N-h))
        probs[order[:h]] = 1.
        value = float(np.sum(a/probs))
        if abs(probs.sum()-r)>1e-8 or value<j-1e-8*max(1,j):
            raise ValueError('Budget or criterion check failed')
        designs[arm] = (h,probs,value)
    np.testing.assert_array_equal(designs['Adaptive'][1],pi)
    xhash = hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()
    phash = hashlib.sha256(pilot['beta'].tobytes()).hexdigest()
    for k in range(REPS):
        row=archive()[c,r,k]
        if (row['status']!='ok' or row['data_sha256']!=xhash or int(row['protected_n'])!=s
                or not np.allclose(vector(row,'full'),full,rtol=1e-9,atol=1e-11)):
            raise ValueError(f'Archived data mismatch at {c}/{r}/{k}')
    return X,y,pilot['beta'],full,designs,phash

def fit_arm(c,r,k,arm):
    X,y,start,full,designs,_ = setup(c,r)
    h,pi,_ = designs[arm]
    snapshots=[]
    try:
        for outer in range(OUTER):
            sr=e.rng(SEED,c,k,r,outer,201)
            def wr(i):
                return e.rng(SEED,c,k,r,outer,i,301)
            z=e.perturb_outer(X,y,e.CASES[c][0],pi,'gamma',[INNER],sr,wr,start=start)
            item=z['snapshots'][str(INNER)]
            if item['status']!='ok':
                raise e.FitError(item['error'])
            snapshots.append(item)
        beta,D,_,_=e.combine(snapshots,weighted=True)
        return {'status':'ok','beta':beta.tolist(),'variance':D.diagonal().tolist(),
                'actual_n':float(np.mean([x['actual_n'] for x in snapshots]))}
    except (e.FitError,np.linalg.LinAlgError,FloatingPointError) as exc:
        return {'status':'failed','error':str(exc)}

def from_archive(c,r,k):
    row=archive()[c,r,k]
    return dict(status='ok',beta=vector(row,'beta').tolist(),
                variance=vector(row,'var_cond').tolist(),actual_n=float(row['actual_n']))

def check(key):
    c,r=key
    ref=from_archive(c,r,0)
    new=fit_arm(c,r,0,'Adaptive')
    if new['status']!='ok':
        raise ValueError(str(new))
    for field in ['beta','variance','actual_n']:
        np.testing.assert_allclose(new[field],ref[field],rtol=1e-7,atol=1e-12,
                                   err_msg=f'Control {c}/{r}, {field}')
    return dict(case=c,r=r,control='passed',pilot_bitwise=setup(c,r)[-1]==archive()[c,r,0]['pilot_sha256'])

def run_job(job):
    c,r,k,arm=job
    return dict(case=c,r=r,rep=k,arm=arm,**fit_arm(c,r,k,arm))
