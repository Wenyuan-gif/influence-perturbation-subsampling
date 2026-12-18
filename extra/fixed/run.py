"""Single computer, resumable Windows launcher for Table S6."""
import csv, hashlib, json, os, sqlite3, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import study as st
import numpy as np
import scipy
from scipy.stats import t

ROOT=st.ROOT
WORKERS=3
SOURCES=['study.py','engine.py','run.py','adaptive.csv','README.txt']
FILES=['paired.csv','summary.csv','designs.csv','metadata.json','controls.json']

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)

def arm_jobs(designs,reps):
    plan=[]
    for c,r in designs:
        d=st.setup(c,r)[4]
        plan.append((c,r,[a for a in st.ARMS[:-1] if d[a][0]!=d['Adaptive'][0]]))
    return [(c,r,k,a) for k in range(reps) for c,r,arms in plan for a in arms]

def report(out,db,designs,reps,testing):
    saved={(c,r,k,a):json.loads(data) for c,r,k,a,data in db.execute('SELECT * FROM results')}
    pairs,summary,info=[],[],[]
    for c,r in designs:
        model,dgp=st.e.CASES[c]
        _,_,_,full,d,_=st.setup(c,r)
        base=dict(case=c,model=model,covariates=dgp,r=r)
        adaptive=d['Adaptive'][0]
        risks={a:[] for a in st.ARMS}
        for a,(h,prob,j) in d.items():
            info.append(dict(**base,arm=a,s=h,share=h/r,remaining_p=float(min(prob)),J=j,
                             J_over_adaptive=j/d['Adaptive'][2]))
        for k in range(reps):
            block=[]
            for a in st.ARMS:
                reused=d[a][0]==adaptive
                z=st.from_archive(c,r,k) if reused else saved[c,r,k,a]
                err=float(np.sum((np.array(z['beta'])-full)**2)) if z['status']=='ok' else None
                risks[a].append(err)
                row=dict(**base,rep=k,arm=a,s=d[a][0],source='archive' if reused else 'new',
                         status=z['status'],error=z.get('error',''),actual_n=z.get('actual_n',''),sq_error=err)
                for name,v in [('full',full),('beta',z.get('beta',['']*3)),('var_cond',z.get('variance',['']*3))]:
                    row.update({name+str(j+1):v[j] for j in range(3)})
                block.append(row)
            for row in block:
                row['common_success']=int(all(w['status']=='ok' for w in block))
            pairs.extend(block)
        valid=[k for k in range(reps) if all(risks[a][k] is not None for a in st.ARMS)]
        n=len(valid)
        ref=np.array([risks['Adaptive'][k] for k in valid])
        for a in st.ARMS:
            x=np.array([risks[a][k] for k in valid])
            diff=x-ref
            delta=float(diff.mean()) if n else None
            se=float(diff.std(ddof=1)/np.sqrt(n)) if n>1 else None
            half=t.ppf(.975,n-1)*se if n>1 else None
            summary.append(dict(**base,arm=a,s=d[a][0],n_planned=reps,n_matched=n,
                n_failed_arm=risks[a].count(None),MSE=x.mean() if n else None,
                ratio_to_adaptive=x.mean()/ref.mean() if n and ref.mean()>0 else None,
                paired_difference=delta,MCSE=se,MC95_L=delta-half if n>1 else None,
                MC95_U=delta+half if n>1 else None))
    write_csv(out/'paired.csv',pairs)
    write_csv(out/'summary.csv',summary)
    write_csv(out/'designs.csv',info)
    path=ROOT/('TEST_ONLY.zip' if testing else 'S6_results.zip')
    tmp=path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in FILES: z.write(out/f,f)
        for f in SOURCES: z.write(ROOT/f,'source/'+f)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None: raise IOError('Archive verification failed')
    os.replace(tmp,path)
    print('Rows:',len(pairs),'Failed fits:',sum(z['status']!='ok' for z in pairs))
    print('DONE:',path.name,flush=True)

def main():
    testing=sys.argv[1:]==['--smoke']
    if sys.argv[1:] and not testing: raise ValueError('Invalid option')
    designs,reps=([(1,1000)],2) if testing else (st.DESIGNS,st.REPS)
    out=ROOT/('test_only' if testing else 'results')
    out.mkdir(exist_ok=True)
    versions=[sys.version.split()[0],np.__version__,scipy.__version__]
    if versions!=['3.11.9','2.3.5','1.16.3'] or st.e.SPECIAL_BACKEND!='scipy':
        raise RuntimeError('Open START.bat with the included runtime.')
    import msvcrt
    with (out/'exclusive.lock').open('a+b') as lock:
        if lock.tell()==0:
            lock.write(b'1'); lock.flush()
        lock.seek(0)
        try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise SystemExit('Another window is already using this folder.')
        print('S6 | Fixed versus adaptive |',WORKERS,'workers | checking inputs...',flush=True)
        jobs=arm_jobs(designs,reps)
        meta=dict(test_only=testing,versions=versions,designs=[list(x) for x in designs],reps=reps,
            seed=st.SEED,fixed_data_and_pilot=st.FIXED,n=st.N,n0=st.PILOT,M=st.OUTER,m=st.INNER,
            dist='gamma',workers=WORKERS,new_jobs=len(jobs),arms=st.ARMS,
            hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in SOURCES})
        path=out/'metadata.json'
        if path.exists() and json.loads(path.read_text(encoding='utf8'))!=meta:
            raise RuntimeError('Files changed. Preserve results and extract a fresh copy.')
        save(path,meta)
        db=sqlite3.connect(out/'progress.sqlite')
        db.execute('CREATE TABLE IF NOT EXISTS results(c INTEGER,r INTEGER,k INTEGER,a TEXT,data TEXT, PRIMARY KEY(c,r,k,a))')
        done=set(db.execute('SELECT c,r,k,a FROM results'))
        todo=[job for job in jobs if job not in done]
        if not done.issubset(set(jobs)): raise RuntimeError('Unexpected checkpoint keys')
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            ctrl=out/'controls.json'
            if not ctrl.exists():
                print('Replaying one archived control per setting. Please wait...',flush=True)
                controls=[]
                for chk in pool.map(st.check,designs):
                    controls.append(chk)
                    print(f"Control {len(controls)}/{len(designs)} passed.",flush=True)
                save(ctrl,controls)
            print(f'Resuming from {len(done)}/{len(jobs)} saved jobs. Keep this window open.',flush=True)
            start=time.monotonic()
            count=0
            # Interleave cases and budgets so the elapsed average covers all model types.
            for offset in range(0,len(todo),96):
                tasks={pool.submit(st.run_job,job):job for job in todo[offset:offset+96]}
                try:
                    for fut in as_completed(tasks):
                        z=fut.result()
                        job=tasks[fut]
                        with db:
                            db.execute('INSERT INTO results VALUES (?,?,?,?,?)',(*job,json.dumps(z,allow_nan=False)))
                        count+=1
                        if count<=3 or count%12==0 or count==len(todo):
                            remaining=(time.monotonic()-start)*(len(todo)-count)/count/3600
                            eta=f' | approx {remaining:.1f} h left' if count>=48 else ' | estimating time'
                            print(f'Saved {len(done)+count}/{len(jobs)} | {job} | {z["status"]}'+eta,flush=True)
                except BaseException:
                    for f in tasks: f.cancel()
                    raise
        report(out,db,designs,reps,testing)
        db.close()

if __name__=='__main__':
    main()
