"""Deterministic seeds, checkpoints after every outer sample, resumable stages."""
import os
for _key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_key]="1"
import argparse,concurrent.futures,copy,hashlib,importlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
import engine as e
ROOT=Path(__file__).resolve().parent

def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(clean(value),ensure_ascii=False,allow_nan=False),encoding="utf8")
    os.replace(temp,path)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def setup_times(context):
    if context is None:return dict(pilot_seconds=0.,score_seconds=0.)
    return dict(pilot_seconds=context["pilot_seconds"],
                score_seconds=context["gradient_seconds"]+context["influence_seconds"])

def result(case,rep,r,algorithm,method,dist,m,M,snapshot,truth,full,setup,protected=0,extra=None):
    row=dict(case=case,model=e.CASES[case][0],dgp=e.CASES[case][1],rep=rep,r=r,
             algorithm=algorithm,method=method,dist=dist,m=m,M=M,protected_n=protected,
             pilot_n=setup.get("pilot_n",0),pilot_seconds=setup.get("pilot_seconds",0.),
             score_seconds=setup.get("score_seconds",0.),design_seconds=setup.get("design_seconds",0.),
             status=snapshot.get("status","failed"),error=snapshot.get("error",""),
             inference="candidate_first_order_z" if algorithm in (2,3) else "point_only")
    for name in ("sampling_seconds","weight_seconds","fit_seconds","variance_seconds"):
        row[name]=snapshot.get(name,0.)
    row["optimizer_iterations"]=snapshot.get("iterations",0)
    row["completed_fit_count"]=snapshot.get("completed_fits",snapshot.get("inner_fits",1))
    row["actual_n"]=snapshot.get("actual_n",0)
    row["expected_sample_budget"]=r
    row["budget_unit"]="draws" if method in ("unisMUL","A","L","A_repeat","L_repeat") else "expected_selected_rows"
    row["inner_fits"]=snapshot.get("inner_fits",m*M if dist!="none" else M)
    row["failure_seconds"]=snapshot.get("failure_seconds",0.)
    row["total_seconds"]=sum(row[k] for k in ("pilot_seconds","score_seconds","design_seconds","sampling_seconds","weight_seconds","fit_seconds","variance_seconds","failure_seconds"))+snapshot.get("combination_seconds",0.)
    row["point_seconds"]=row["total_seconds"] if algorithm==3 and dist!="none" else sum(row[k] for k in ("pilot_seconds","score_seconds","design_seconds","sampling_seconds","weight_seconds","fit_seconds"))+snapshot.get("combination_seconds",0.)
    if method=="paper_original":
        row["point_seconds"]=sum(row[k] for k in ("pilot_seconds","score_seconds","design_seconds","sampling_seconds","weight_seconds","fit_seconds"))+snapshot.get("covariance_sample_seconds",0.)+snapshot.get("combination_seconds",0.)
    row["conditioning"]="D_and_shared_pilot" if method in ("new","A","L","A_repeat","L_repeat","A_Pois","L_Pois","A_Pois_repeat","L_Pois_repeat") else "D"
    for j in range(len(truth)):
        row[f"truth{j}"]=truth[j]
        row[f"full{j}"]=full[j] if full is not None else None
        row[f"beta{j}"]=None
        row[f"var_cond{j}"]=None;row[f"var_unc{j}"]=None
    if row["status"]=="ok":
        for j,b in enumerate(snapshot["beta"]):
            row[f"beta{j}"]=b
            if algorithm in (2,3) and "D" in snapshot:
                row[f"var_cond{j}"]=snapshot["D"][j][j]
                row[f"var_unc{j}"]=snapshot["T"][j][j]
    if extra:row.update(extra)
    return clean(row)

def worker(cfg,case,rep,out_text):
    out=Path(out_text);n=cfg["n"];seed=cfg["seed"]
    paths=[out/"cells"/f"case{case:02d}_rep{rep:05d}_r{r:05d}.json" for r in cfg["r"]]
    if all(p.exists() and read(p).get("complete") for p in paths):
        return dict(case=case,rep=rep,skipped=True,failed=0)
    conditional=cfg.get("mode","unconditional")=="conditional"
    data_rep=cfg["fixed_data_rep"] if conditional else rep
    pilot_rep=cfg["fixed_pilot_rep"] if conditional else rep
    X,y,truth=e.generate(case,n,data_rep,seed);model=e.CASES[case][0]
    data_sha256=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()
    setup_path=out/"setup"/f"case{case:02d}_rep{rep:05d}.json"
    fixed_dir=out/"fixed_setup"
    fixed_meta=fixed_dir/f"case{case:02d}.json"
    fixed_context=fixed_dir/f"case{case:02d}_context.npz"
    previous=read(setup_path) if setup_path.exists() else (read(fixed_meta) if conditional and fixed_meta.exists() else {})
    full_info=previous.get("full")
    if full_info is None:
        begin=time.perf_counter()
        try:
            beta,it=e.fit(X,y,np.ones(n),model)
            full_info=dict(status="ok",beta=beta.tolist(),seconds=time.perf_counter()-begin,iterations=it)
        except Exception as exc:
            full_info=dict(status="failed",error=f"{type(exc).__name__}: {exc}",seconds=time.perf_counter()-begin)
    full=np.array(full_info["beta"]) if full_info["status"]=="ok" else None
    context=None;pilot_error=""
    pilot_begin=time.perf_counter()
    try:
        if conditional and fixed_context.exists():
            with np.load(fixed_context,allow_pickle=False) as cache:
                context={k:(cache[k].item() if cache[k].ndim==0 else cache[k].copy()) for k in cache.files}
        else:
            context=e.setup_pilot(X,y,model,cfg["pilot_n"],e.rng(seed,case,pilot_rep,102))
            if conditional:
                fixed_dir.mkdir(parents=True,exist_ok=True)
                temp=fixed_context.with_suffix(".npz.tmp")
                with temp.open("wb") as f:np.savez_compressed(f,**context)
                os.replace(temp,fixed_context)
        if previous.get("pilot"):
            # Restore original measured setup time when resuming.
            for key in ("pilot_seconds","gradient_seconds","influence_seconds","gradient_norm_seconds"):
                context[key]=previous["pilot"].get(key,context[key])
    except Exception as exc:pilot_error=f"{type(exc).__name__}: {exc}"
    pilot_failed_seconds=time.perf_counter()-pilot_begin if context is None else 0.
    pilot_meta=None if context is None else {k:clean(v) for k,v in context.items() if k not in ("a","g_norm")}
    pilot_sha256=hashlib.sha256(context["beta"].tobytes()).hexdigest() if context is not None else "failed"
    save(setup_path,dict(full=full_info,pilot=pilot_meta,pilot_error=pilot_error,
        mode=cfg["mode"],data_rep=data_rep,pilot_rep=pilot_rep,data_sha256=data_sha256,
        pilot_sha256=pilot_sha256))
    if conditional and not fixed_meta.exists():
        save(fixed_meta,read(setup_path))
    all_failed=0
    maxM=max(cfg["M"]);layers=cfg["layers"];ms=cfg["m"] if any(x in layers for x in (2,3)) else [1]
    for r,path in zip(cfg["r"],paths):
        if path.exists() and read(path).get("complete"):continue
        state=read(path) if path.exists() else dict(complete=False,outers={},baselines={},rows=[])
        state["rows"]=[]
        if full is not None:
            state["rows"].append(result(case,rep,0,0,"Full","none",0,1,
                dict(status="ok",beta=full.tolist(),actual_n=n,fit_seconds=full_info["seconds"]),
                truth,full,{},extra={"inference":"not_evaluated","expected_sample_budget":n}))
        else:
            state["rows"].append(result(case,rep,0,0,"Full","none",0,1,dict(full_info,fit_seconds=full_info["seconds"]),truth,None,{}))
        # Setup probabilities once per dataset and r; standalone time charged to each method.
        designs={};design_meta={}
        begin=time.perf_counter()
        designs["paper"]=np.full(n,r/n)
        paper_design_seconds=time.perf_counter()-begin
        design_meta["paper"]=dict(design_seconds=paper_design_seconds,pilot_n=0)
        if context is not None:
            begin=time.perf_counter()
            fixed_design=fixed_dir/f"case{case:02d}_r{r:05d}_new.json"
            cached=read(fixed_design) if conditional and fixed_design.exists() else None
            if cached:
                pi=np.array(cached["pi"]);s=cached["s"];J=cached["J"];J0=cached["J0"]
                design_seconds=cached["design_seconds"]
            else:
                pi,s,J,J0=e.protected_design(context["a"],r,cfg["protected_cap"])
                design_seconds=time.perf_counter()-begin
                if conditional:save(fixed_design,dict(pi=pi,s=s,J=J,J0=J0,design_seconds=design_seconds))
            designs["new"]=pi
            design_meta["new"]=dict(**setup_times(context),pilot_n=context["pilot_n"],
                                    design_seconds=design_seconds,s=s,J=J,J_uniform=J0,
                                    pilot_penalty=context["penalty"])
        if "design_meta" in state:
            for name,old in state["design_meta"].items():
                if name in design_meta:design_meta[name]=old
        else:state["design_meta"]=design_meta
        # Paper and improved perturbation estimators, share sampling uniforms across distributions.
        for method in ("paper","new"):
            setup=design_meta.get(method,dict(pilot_n=cfg["pilot_n"],pilot_seconds=pilot_failed_seconds))
            protected=setup.get("s",0)
            for dist in cfg["dist"]:
                key=method+"_"+dist
                sequence=state["outers"].setdefault(key,[])
                needed=maxM if 3 in layers else 1
                while len(sequence)<needed:
                    outer=len(sequence)
                    if method not in designs:
                        item={"snapshots":{str(m):dict(status="failed",error="pilot: "+pilot_error) for m in ms}}
                    else:
                        pi=designs[method]
                        begin=time.perf_counter()
                        item=e.perturb_outer(X,y,model,pi,dist,ms,
                            e.rng(seed,case,rep,r,outer,201),
                            lambda k,outer=outer,dist=dist:e.rng(seed,case,rep,r,outer,k,301+e.DISTS.index(dist)),
                            start=context["beta"] if method=="new" else None)
                        item["wall_seconds"]=time.perf_counter()-begin
                    sequence.append(item);save(path,state)
                    if len(sequence)==1 or len(sequence)%5==0 or len(sequence)==needed:
                        print(f"case {case} rep {rep} r={r}: {method}/{dist} outer {len(sequence)}/{needed}",flush=True)
                if 1 in layers:
                    first=sequence[0]["snapshots"][str(min(ms))]
                    # The first point remains valid even if a later variance replicate fails.
                    item=sequence[0]
                    point=item.get("point")
                    if point is None and first.get("status")=="ok":
                        point=dict(first)
                    if point is not None:
                        point=copy.deepcopy(point)
                        point["variance_seconds"]=0.
                        point["fit_seconds"]=point.get("first_fit_seconds",point.get("fit_seconds",0.))
                        point["weight_seconds"]=point.get("first_weight_seconds",point.get("weight_seconds",0.))
                        point["inner_fits"]=1;point["completed_fits"]=1
                    else:point=first
                    state["rows"].append(result(case,rep,r,1,method,dist,1,1,point,truth,full,setup,protected,
                        {"J":setup.get("J"),"J_uniform":setup.get("J_uniform")}))
                for m in ms:
                    if 2 in layers:
                        z=sequence[0]["snapshots"][str(m)]
                        state["rows"].append(result(case,rep,r,2,method,dist,m,1,z,truth,full,setup,protected))
                    if 3 in layers:
                        for M in cfg["M"]:
                            snapshots=[z["snapshots"][str(m)] for z in sequence[:M]]
                            agg=aggregate(snapshots,weighted=True)
                            state["rows"].append(result(case,rep,r,3,method,dist,m,M,agg,truth,full,setup,protected))
                            if method=="paper":
                                original=aggregate(snapshots,weighted="paper_original")
                                state["rows"].append(result(case,rep,r,3,"paper_original",dist,m,M,original,truth,full,setup,
                                    extra={"comparison":"original_precision_point_first_draw_convention"}))
        # Classical baselines and matched repeated A/L comparisons.
        if cfg.get("baselines",True):
            for method,kind in (("unisMUL","MUL"),("unisWOR","WOR"),("noPERT","BERN"),("A","MUL"),("L","MUL"),
                                ("A_Pois","POISSON"),("L_Pois","POISSON")):
                if method not in cfg.get("baseline_methods",["unisMUL","A","L"]):continue
                optimal=method in ("A","L","A_Pois","L_Pois")
                setup={};prob=None
                if optimal and context is not None:
                    begin=time.perf_counter()
                    fixed_prob=fixed_dir/f"case{case:02d}_r{r:05d}_{method}.json"
                    cached=read(fixed_prob) if conditional and fixed_prob.exists() else None
                    if cached:
                        prob=np.array(cached["pi"]);design_seconds=cached["design_seconds"]
                    else:
                        score=np.sqrt(context["a"]) if method in ("A","A_Pois") else context["g_norm"]
                        prob=e.optimal_poisson_probabilities(score,r) if kind=="POISSON" else e.optimal_probabilities(score)
                        design_seconds=time.perf_counter()-begin
                        if conditional:save(fixed_prob,dict(pi=prob,design_seconds=design_seconds))
                    setup=dict(**setup_times(context),pilot_n=context["pilot_n"],design_seconds=design_seconds)
                    if method in ("L","L_Pois"):setup["score_seconds"]=context["gradient_seconds"]+context["gradient_norm_seconds"]
                elif optimal:setup=dict(pilot_n=cfg["pilot_n"],pilot_seconds=pilot_failed_seconds)
                sequence=state["baselines"].setdefault(method,[])
                needed=maxM if optimal and cfg.get("repeat_optimal",True) and 3 in layers else 1
                while len(sequence)<needed:
                    outer=len(sequence)
                    attempt_begin=time.perf_counter()
                    try:
                        if optimal and context is None:raise e.FitError("pilot: "+pilot_error)
                        z=e.single_sample(X,y,model,r,kind,e.rng(seed,case,rep,r,outer,401),
                            start=context["beta"] if optimal else None,prob=prob)
                    except Exception as exc:z=dict(status="failed",error=f"{type(exc).__name__}: {exc}",failure_seconds=time.perf_counter()-attempt_begin)
                    sequence.append(z);save(path,state)
                if 1 in layers:
                    state["rows"].append(result(case,rep,r,1,method,"none",0,1,sequence[0],truth,full,setup))
                if 3 in layers:
                    state["rows"].append(result(case,rep,r,3,method,"none",0,1,sequence[0],truth,full,setup,
                        extra={"comparison":"single_sample_reference"}))
                    if optimal and cfg.get("repeat_optimal",True):
                        for M in cfg["M"]:
                            z=aggregate(sequence[:M],weighted=False)
                            state["rows"].append(result(case,rep,r,3,method+"_repeat","none",0,M,z,truth,full,setup,
                                extra={"comparison":"matched_outer_count_equal_average"}))
        for row in state["rows"]:
            row["pilot_error"]=pilot_error
            row.update(experiment_mode=cfg["mode"],data_rep=data_rep,pilot_rep=pilot_rep,
                       data_sha256=data_sha256,pilot_sha256=pilot_sha256)
            if conditional:row["conditioning"]="fixed_D_and_fixed_pilot"
            row["warmup"]=cfg.get("purpose")=="timing" and rep==cfg.get("first",0)
        state["complete"]=True;save(path,state)
        all_failed+=sum(z["status"]!="ok" for z in state["rows"])
    return dict(case=case,rep=rep,skipped=False,failed=all_failed)

def aggregate(snapshots,weighted):
    agg=dict(status="ok")
    for name in ("sampling_seconds","weight_seconds","fit_seconds","variance_seconds"):
        agg[name]=sum(z.get(name,0.) for z in snapshots)
    agg["failure_seconds"]=sum(z.get("failure_seconds",0.) for z in snapshots)
    agg["covariance_sample_seconds"]=sum(z.get("covariance_sample_seconds",0.) for z in snapshots)
    agg["actual_n"]=float(np.mean([z.get("actual_n",0) for z in snapshots]))
    agg["iterations"]=sum(z.get("iterations",0) for z in snapshots)
    agg["completed_fits"]=sum(z.get("completed_fits",z.get("inner_fits",1)) for z in snapshots)
    agg["inner_fits"]=sum(z.get("completed_fits",z.get("inner_fits",1)) for z in snapshots)
    begin=time.perf_counter()
    try:
        beta,D,T,E=e.combine(snapshots,weighted=weighted)
        agg.update(beta=beta.tolist(),D=D.tolist(),T=T.tolist(),
                   max_weight_norm=max(float(np.linalg.norm(x,2)) for x in E))
    except Exception as exc:
        details=[z.get("error","") for z in snapshots if z.get("status")!="ok"]
        agg.update(status="failed",error=f"{type(exc).__name__}: {exc}; "+" | ".join(details[:2]))
    agg["combination_seconds"]=time.perf_counter()-begin
    return agg

def validate(cfg):
    assert cfg["mode"] in ("conditional","unconditional")
    if cfg["mode"]=="conditional":
        assert len(cfg["cases"])==1, "Conditional parallel run requires exactly one case"
        assert isinstance(cfg["fixed_data_rep"],int) and cfg["fixed_data_rep"]>=0
        assert isinstance(cfg["fixed_pilot_rep"],int) and cfg["fixed_pilot_rep"]>=0
    assert 1<=cfg["workers"]<=8
    assert cfg["n"]>cfg["pilot_n"]>3
    assert set(cfg["cases"])<=set(e.CASES) and cfg["cases"]
    assert cfg["reps"]>0 and min(cfg["r"])>3 and max(cfg["r"])<cfg["n"]
    assert cfg["M"] and min(cfg["M"])>=1 and cfg["m"] and min(cfg["m"])>=2
    assert set(cfg["dist"])<=set(e.DISTS) and cfg["dist"]
    assert 0<cfg["protected_cap"]<1
    assert set(cfg["layers"])<=set((1,2,3))
    assert cfg["stage"].replace("_","").isalnum()
    if cfg["purpose"]=="timing":assert cfg["workers"]==1
    if 3 in cfg["layers"]:
        table=read(ROOT/"critical_values.json")["entries"]
        for mm in cfg["m"]:
            for MM in cfg["M"]:
                for dist in cfg["dist"]:
                    tag=f"d3_m{mm}_M{MM}_{dist}"
                    if tag not in table:raise ValueError("Critical table missing: "+tag)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--case",type=int)
    args=parser.parse_args()
    cfg=read(args.config)
    if args.case:
        cfg["cases"]=[args.case];cfg["stage"]+=f"_case{args.case:02d}"
    validate(cfg)
    out=ROOT/"results"/cfg["stage"];out.mkdir(parents=True,exist_ok=True)
    lock=(out/"RUNNING.lock").open("a+b")
    if os.name=="nt":
        import msvcrt
        lock.write(b"0");lock.flush();lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise SystemExit("This stage is already running.")
    versions={}
    for module in ("numpy","pandas","scipy"):
        try:versions[module]=importlib.import_module(module).__version__
        except ImportError:versions[module]="unavailable"
    files=("run_parallel.py","engine.py","run_all.py","summarize.py","plot_results.py","package_results.py","calibrated_coverage.py","critical_values.json","METHOD_FREEZE.md")
    manifest=dict(config=cfg,python=platform.python_version(),versions=versions,
                  special_backend=e.SPECIAL_BACKEND,
                  hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
                  method_version="paper2_frozen_v3_first_draw_T_precision",
                  inference_status="normal_and_fixed_m_sparse_pivot; scope_in_METHOD_FREEZE")
    mp=out/"manifest.json"
    if mp.exists() and read(mp)!=manifest:
        raise SystemExit("Code/config/environment changed. Use a NEW stage name. Existing results preserved.")
    save(mp,manifest)
    count=len(cfg["cases"])*cfg["reps"]
    percell=2*len(cfg["dist"])*(max(cfg["M"]) if 3 in cfg["layers"] else 1)*max(cfg["m"])
    estimate=count*len(cfg["r"])*percell
    print(f"Stage: {cfg['stage']}; datasets: {count}; approximately {estimate:,} perturbation fits; workers: {cfg['workers']}",flush=True)
    print("Checkpoints after each outer subsample. Ctrl+C stops; rerunning resumes. Outputs include failures.",flush=True)
    jobs=iter((c,b) for c in cfg["cases"] for b in range(cfg.get("first",0),cfg.get("first",0)+cfg["reps"]))
    errors=[];done=0;interrupted=False
    if cfg["workers"]==1:
        try:
            for c,b in jobs:
                try:
                    res=worker(cfg,c,b,str(out));done+=1
                    print(f"[{done}/{count}] case {c} rep {b}: failed rows {res['failed']}; resumed={res['skipped']}",flush=True)
                except Exception:
                    log=traceback.format_exc();errors.append(dict(case=c,rep=b,error=log))
                    (out/f"error_case{c}_rep{b}.txt").write_text(log,encoding="utf8")
                save(out/"progress.json",dict(completed_datasets=done,total_datasets=count,errors=errors))
        except KeyboardInterrupt:interrupted=True
    else:
        # Initialize conditional caches in one process before any concurrent writes.
        # One entire repetition also provides a normal checkpoint and is not repeated.
        if cfg.get("mode")=="conditional":
            if len(cfg["cases"])!=1:raise ValueError("Parallel launcher requires exactly one case")
            c,b=next(jobs)
            print("Preparing fixed data/pilot caches: first repetition runs serially.",flush=True)
            res=worker(cfg,c,b,str(out));done+=1
            print(f"[{done}/{count}] cache preparation complete; starting {cfg['workers']} workers",flush=True)
        pool=concurrent.futures.ProcessPoolExecutor(max_workers=cfg["workers"])
        pending={}
        try:
            exhausted=False
            while pending or not exhausted:
                while not exhausted and len(pending)<cfg["workers"]*2:
                    try:c,b=next(jobs)
                    except StopIteration:exhausted=True;break
                    pending[pool.submit(worker,cfg,c,b,str(out))]=(c,b)
                if not pending:break
                ready,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in ready:
                    c,b=pending.pop(future)
                    try:
                        res=future.result();done+=1
                        print(f"[{done}/{count}] case {c} rep {b}: failed rows {res['failed']}",flush=True)
                    except Exception:errors.append(dict(case=c,rep=b,error=traceback.format_exc()))
                save(out/"progress.json",dict(completed_datasets=done,total_datasets=count,errors=errors))
        except KeyboardInterrupt:
            interrupted=True
            for future in pending:future.cancel()
            # Stop only our worker processes; completed atomic checkpoints remain valid.
            for proc in getattr(pool,"_processes",{}).values():proc.terminate()
        finally:pool.shutdown(wait=True,cancel_futures=True)
    from summarize import summarize
    summarize(out)
    from calibrated_coverage import add_calibrated_coverage
    add_calibrated_coverage(out)
    from plot_results import plot
    plot(out)
    from package_results import package
    package(out)
    print("Send:",out/"share_results.zip",flush=True)
    if interrupted or errors:raise SystemExit(1)

if __name__=="__main__":main()

