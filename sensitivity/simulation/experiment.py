from concurrent.futures import ProcessPoolExecutor
import csv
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

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SETTINGS = {6: (3000, "gamma"), 10: (2000, "geom")}
SEED = 2026102603
FIXED = 2000001
M = 50
INNER = 200
REPS = 1000
WORKERS = 3
CACHE = {}


def references():
    with (ROOT / "reference50.csv").open(encoding="utf8", newline="") as stream:
        return {(int(row["case"]), int(row["rep"])): row for row in csv.DictReader(stream)}


def setup(case, cap):
    key = case, cap
    if key not in CACHE:
        r, _ = SETTINGS[case]
        model = e.CASES[case][0]
        X, y, _ = e.generate(case, 10000, FIXED, SEED)
        pilot = e.setup_pilot(X, y, model, 200, e.rng(SEED, case, FIXED, 102))
        pi, s, _, _ = e.protected_design(pilot["a"], r, cap)
        CACHE[key] = X, y, model, pilot["beta"], pi, s
    return CACHE[key]


def simulate(job):
    case, rep, cap = job
    r, dist = SETTINGS[case]
    X, y, model, start, pi, s = setup(case, cap)
    snapshots = []
    for outer in range(M):
        sample_rng = e.rng(SEED, case, rep, r, outer, 201)
        def weight_rng(k):
            return e.rng(SEED, case, rep, r, outer, k, 301 + e.DISTS.index(dist))
        item = e.perturb_outer(X, y, model, pi, dist, [INNER], sample_rng, weight_rng, start=start)
        snapshots.append(item["snapshots"][str(INNER)])
    record = dict(case=case, rep=rep, cap=cap, r=r, dist=dist, s=s, m=INNER, M=M)
    try:
        beta, D, _, _ = e.combine(snapshots, weighted=True)
    except (e.FitError, ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        detail = next((z["error"] for z in snapshots if z["status"] != "ok"), str(error))
        return dict(record, status="failed", error=detail)
    return dict(record, status="ok", beta=beta.tolist(), variance=D.diagonal().tolist())


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    os.replace(temporary, path)


def validate_control(row, ref):
    if row["status"] != "ok" or int(ref["protected_n"]) != row["s"]:
        raise RuntimeError(f"Archived control check failed: case {row['case']}")
    for field, prefix in [("beta", "beta"), ("variance", "var_cond")]:
        np.testing.assert_allclose(row[field], [float(ref[f"{prefix}{j}"]) for j in range(3)],
                                   rtol=1e-7, atol=1e-12, err_msg=f"Reference check, case {row['case']}, {field}")


def checkpoint(case, rep):
    return OUT / f"case{case:02}_rep{rep:04}.json"


def completed_rows(pool, jobs):
    for offset in range(0, len(jobs), 4*WORKERS):
        yield from pool.map(simulate, jobs[offset:offset+4*WORKERS], chunksize=1)


def pack_results(refs):
    paired = OUT / "paired_replicates.csv"
    fields = ["case", "rep", "r", "dist", "m", "M", "s50", "s75", "status50", "status75", "error75"]
    fields += [f"{name}_{j+1}" for name in ("full", "beta50", "var50", "beta75", "var75") for j in range(3)]
    with paired.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for key, old in sorted(refs.items()):
            new = json.loads(checkpoint(*key).read_text(encoding="utf8"))
            row = {k:new[k] for k in ("case", "rep", "r", "dist", "m", "M")}
            row.update(s50=old["protected_n"], s75=new["s"], status50=old["status"],
                       status75=new["status"], error75=new.get("error",""))
            for j in range(3):
                for name, prefix in [("full","full"),("beta50","beta"),("var50","var_cond")]:
                    row[f"{name}_{j+1}"] = old[f"{prefix}{j}"]
                if new["status"] == "ok":
                    row[f"beta75_{j+1}"] = new["beta"][j]
                    row[f"var75_{j+1}"] = new["variance"][j]
            writer.writerow(row)
    archive = ROOT / "cap75_results.zip"
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for path in (paired, OUT/"run_metadata.json", ROOT/"experiment.py", ROOT/"engine.py"):
            z.write(path, path.name)
    os.replace(tmp, archive)
    print("DONE: cap75_results.zip", flush=True)


def run():
    import scipy
    if (sys.version_info[:3], np.__version__, scipy.__version__, e.SPECIAL_BACKEND) != ((3,11,9),"2.3.5","1.16.3","scipy"):
        raise RuntimeError("Please use the bundled runtime via START.bat.")
    refs = references()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("Another window is already running this experiment.")
        meta = {"settings":{str(k):v for k,v in SETTINGS.items()}, "M":M,"m":INNER,"reps":REPS,
                "seed":SEED,"fixed_data_and_pilot":FIXED,"caps":[0.5,0.75],
                "versions":[sys.version.split()[0],np.__version__,scipy.__version__],
                "hashes":{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ("engine.py","experiment.py","reference50.csv")}}
        manifest = OUT/"run_metadata.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != json.loads(json.dumps(meta)):
            raise RuntimeError("Checkpoint version mismatch. Use a fresh folder.")
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            if not manifest.exists():
                print("Checking one archived repetition per case. Please wait...",flush=True)
                for row in pool.map(simulate, [(case,0,.5) for case in SETTINGS]):
                    validate_control(row,refs[row["case"],0])
                atomic_json(manifest,meta)
            for start,stop in [(0,12),(12,REPS)]:
                jobs = [(c,rep,.75) for rep in range(start,stop) for c in SETTINGS if not checkpoint(c,rep).exists()]
                if not jobs:continue
                begin=time.perf_counter()
                done_total=2*stop-len(jobs)
                print(f"Running {len(jobs)} repetitions with {WORKERS} workers.",flush=True)
                for done,row in enumerate(completed_rows(pool,jobs),1):
                    atomic_json(checkpoint(row["case"],row["rep"]),row)
                    if done<=3 or done%6==0 or done==len(jobs):
                        hours=(time.perf_counter()-begin)/done*(2*REPS-done_total-done)/3600
                        print(f"Saved {done_total+done}/{2*REPS}  |  case {row['case']} rep {row['rep']} {row['status']}  |  estimated {hours:.1f} hours left",flush=True)
        pack_results(refs)


if __name__ == "__main__":
    run()
