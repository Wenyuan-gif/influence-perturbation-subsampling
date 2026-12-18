"""Regenerate CJS exhibits from the archived study summaries; no patient data needed."""
from pathlib import Path
import argparse, csv, hashlib, shutil, subprocess, sys, json, math, statistics
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SENS = ROOT / "sensitivity"
OUT = ROOT / "generated"
FIG = {"1":"linear_gamma", "2":"logit_gamma", "3":"probit_gamma",
       "4":"certainty_precision", "S1":"linear_beta", "S2":"linear_geom",
       "S3":"logit_beta", "S4":"logit_geom", "S5":"probit_beta",
       "S6":"probit_geom", "S7":"timing"}

def verify():
    lines = (ROOT/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        target = ROOT / name
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise SystemExit("Missing or modified replication file: " + name)
    print(f"Verified {len(lines)} files.", flush=True)

def run(*cmd):
    subprocess.run([str(i) for i in cmd], cwd=ROOT, check=True)

def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def build():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figures", action="store_true", help="Also produce all 11 figures using R")
    p.add_argument("--rscript", default="Rscript", help="Rscript executable name or full path")
    p.add_argument("--verify-only", action="store_true", help="Check input integrity, then exit")
    args=p.parse_args()
    verify()
    if args.verify_only:
        return
    run(sys.executable, ROOT/"report.py")
    run(sys.executable, SENS/"tables.py")
    for src, dest in [("application_l2","5"),("S3","S3"),("S4","S4"),("S5","S5")]:
        shutil.copyfile(SENS/"generated"/(src+".tex"), OUT/("table_"+dest+".tex"))
    shutil.copyfile(SENS/"reference/application_summary.csv", OUT/"table_5.csv")
    for row in records(OUT/"table_5.csv"):
        with ZipFile(SENS/"reference"/(row["model"]+"_30pairs_results.zip")) as z:
            meta=json.loads(z.read("metadata.json"))
            samples=[json.loads(z.read(f"pair_{j:03}.json")) for j in range(1,31)]
        if len(set(v["rep"] for v in samples))!=30:
            raise ValueError("Duplicate pair ID")
        sizes=[v["new"]["certainty"] for v in samples]
        check={"median_s":statistics.median(sizes),"cap_runs":sizes.count(meta["r"]//2)}
        for tag,key in [("IF","new"),("EP","paper")]:
            check["l2_"+tag]=statistics.mean(math.dist(v[key]["beta"],meta["full"]) for v in samples)
            check["seconds_"+tag]=statistics.mean(v[key]["seconds"] for v in samples)
        if not all(math.isclose(v,float(row[k]),rel_tol=1e-10,abs_tol=1e-12) for k,v in check.items()):
            raise ValueError("Table 5 mismatch for "+row["model"])
    for label, n in {"1":24,"2":6,"3":3,"4":4,"5":3,"S1":24,"S2":24}.items():
        if len(records(OUT/f"table_{label}.csv")) != n:
            raise ValueError("Unexpected row count in table "+label)
    data=records(OUT/"paired_MSE.csv")
    wins=sum(float(r["paired_MSE_ratio"])<1 for r in data)
    if (len(data),wins)!=(720,716):
        raise ValueError("Unexpected simulation counts")
    run(sys.executable, ROOT/"extra"/"tables.py")
    print("Numerical outputs for Tables 1-5 and S1-S7 are in generated/.",flush=True)
    if args.figures:
        r=shutil.which(args.rscript)
        if not r:
            p.error("Supply --rscript with the path to Rscript.")
        subprocess.run([r,"--vanilla",str(ROOT/"plots.R")],cwd=OUT,check=True)
        run(r,"--vanilla",SENS/"figure4.R",SENS/"reference",SENS/"generated")
        for num, stem in FIG.items():
            original = (SENS/"generated" if num=="4" else OUT)/(stem+".pdf")
            if original.read_bytes()[:5]!=b"%PDF-":
                raise ValueError("Expected a PDF: "+str(original))
            shutil.copyfile(original, OUT/("figure_"+num+".pdf"))
        print("Figures 1-4 and S1-S7 are in generated/.")

if __name__=="__main__":
    build()
