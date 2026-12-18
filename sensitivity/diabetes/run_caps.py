"""Paired cap sensitivity on the fixed diabetes cohort, Windows offline edition."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import sys
import time
import zipfile

import engine as e
import numpy as np
import scipy
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODELS = ("logit", "probit")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1), encoding="utf8")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def reference():
    return read(ROOT / "reference.json")


@lru_cache(maxsize=1)
def cohort():
    path = ROOT / "data.npz"
    sys.path.insert(0, str(ROOT.parents[1] / "applications"))
    from prepare import verify_arrays
    with np.load(path, allow_pickle=False) as d:
        verify_arrays("diabetes", {key: d[key] for key in d.files})
        X, y, labels = d["X"], d["y"], d["labels"].tolist()
    for model in MODELS:
        meta = reference()[model]["meta"]
        if labels != meta["labels"] or len(y) != meta["n"]:
            raise ValueError("The data do not match the archived application.")
    return X, y


def fit_design(model, rep, pi, start, meta):
    X, y = cohort()
    seed, inner = meta["seed"], meta["inner"]
    snapshots = []
    for outer in range(meta["outer"]):
        member_rng = e.rng(seed, rep-1, outer, 201)
        def weight_rng(k):
            return e.rng(seed, rep-1, outer, k, 301)
        sample = e.perturb_outer(X, y, model, pi, meta["distribution"], [inner],
                                 member_rng, weight_rng, start=start)
        fit = sample["snapshots"][str(inner)]
        if fit["status"] != "ok":
            raise RuntimeError(f"{model} rep {rep} outer {outer}: {fit.get('error')}")
        snapshots.append(fit)
    beta, _, _, _ = e.combine(snapshots, weighted=True)
    if not np.isfinite(beta).all():
        raise ValueError("Nonfinite estimate")
    return beta


def designs(model, rep):
    X, y = cohort()
    entry = reference()[model]
    meta, old = entry["meta"], entry["old"][str(rep)]
    pilot = e.setup_pilot(X, y, model, meta["pilot"], e.rng(meta["seed"], rep-1, 102))
    p, s, j, j0 = e.protected_design(pilot["a"], meta["r"], .5)
    q, u, h, _ = e.protected_design(pilot["a"], meta["r"], .75)
    if s != old["certainty"] or not np.isclose(100*(1-j/j0),old["J_drop_pct"],rtol=1e-7,atol=1e-7):
        raise ValueError(f"Archived design mismatch: {model} rep {rep}")
    return p, q, pilot["beta"], s, u, j, h


def compare(model, rep):
    meta, old = reference()[model]["meta"], reference()[model]["old"][str(rep)]
    p, q, start, s, u, j, h = designs(model,rep)
    same = np.array_equal(p,q)
    beta = np.asarray(old["beta"]) if same else fit_design(model,rep,q,start,meta)
    full = np.asarray(meta["full"])
    d50 = float(np.linalg.norm(old["beta"]-full))
    d75 = float(np.linalg.norm(beta-full))
    return dict(model=model,rep=rep,s50=s,s75=u,reused=bool(same),J50=j,J75=h,
                beta50=old["beta"],beta75=beta.tolist(),full=meta["full"],
                l2_50=d50,l2_75=d75,delta_l2=d75-d50)


def checkpoint(model,rep):
    return OUT / f"{model}_{rep:02}.json"


def write_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    summary, pairs, coefficients = [], [], []
    for model in MODELS:
        meta=reference()[model]["meta"]
        n=meta["replicates"]
        rows=[read(checkpoint(model,i)) for i in range(1,n+1)]
        diff=np.array([row["delta_l2"] for row in rows])
        mcse=float(np.std(diff,ddof=1)/np.sqrt(n))
        half=float(t.ppf(.975,n-1))*mcse
        means=[float(np.mean([row[key] for row in rows])) for key in ("l2_50","l2_75")]
        summary.append(dict(model=model,pairs=n,refit=sum(not row["reused"] for row in rows),
                            mean_l2_50=means[0],mean_l2_75=means[1],delta_75_minus_50=float(diff.mean()),
                            paired_mcse=mcse,mc95_low=float(diff.mean()-half),mc95_high=float(diff.mean()+half)))
        for row in rows:
            pairs.append({k:v for k,v in row.items() if k not in ("beta50","beta75","full")})
            for k,label in enumerate(meta["labels"]):
                coefficients.append(dict(model=model,rep=row["rep"],coefficient=label,full=row["full"][k],
                                         beta50=row["beta50"][k],beta75=row["beta75"][k]))
    names=["summary.csv","paired_distances.csv","coefficients.csv"]
    for name, rows in zip(names,[summary,pairs,coefficients]):
        write_csv(OUT/name,rows)
    archive=ROOT/"diabetes_cap_results.zip"
    tmp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for name in names+["manifest.json"]:
            z.write(OUT/name,name)
        for name in ["run_caps.py","engine.py","reference.json"]:
            z.write(ROOT/name,name)
    os.replace(tmp,archive)
    print("DONE: diabetes_cap_results.zip",flush=True)


def run():
    versions=[sys.version.split()[0],np.__version__,scipy.__version__]
    if versions!=["3.11.9","2.3.5","1.16.3"] or e.SPECIAL_BACKEND!="scipy":
        raise RuntimeError("Use START.bat and the included runtime.")
    cohort()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a+b") as lock:
        if lock.tell()==0:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("This experiment is already running in another window.")
        signature={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
                   for n in ["data.npz","engine.py","reference.json","run_caps.py"]}
        manifest=dict(hashes=signature,versions=versions,caps=[.5,.75],workers=3,
                      metric="mean Euclidean distance to the fixed full-data estimate",
                      interval="paired t Monte Carlo interval for mean L2 difference, conditional on data")
        mp=OUT/"manifest.json"
        if mp.exists() and read(mp)!=manifest:
            raise ValueError("Results belong to another code or data version. Use a fresh folder.")
        save(mp,manifest)
        jobs=[(m,i) for i in range(1,31) for m in MODELS if not checkpoint(m,i).exists()]
        done=60-len(jobs)
        print(f"Diabetes cap comparison | 3 workers | {done}/60 already saved",flush=True)
        before=time.monotonic()
        with ProcessPoolExecutor(max_workers=3) as pool:
            for offset in range(0,len(jobs),6):
                pending=[pool.submit(compare,m,i) for m,i in jobs[offset:offset+6]]
                for future in as_completed(pending):
                    row=future.result()
                    save(checkpoint(row["model"],row["rep"]),row)
                    done+=1
                    print(f"Saved {done}/60  {row['model']} rep {row['rep']}  "
                          f"{'same design: reused' if row['reused'] else 'refitted'}  "
                          f"elapsed {(time.monotonic()-before)/60:.1f} min",flush=True)
        report()


if __name__=="__main__":
    run()
