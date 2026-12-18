"""Reduce a fresh formal case archive, including the comparator's published interval rule."""
import argparse
import json
import re
import sys
from contextlib import contextmanager
import shutil
from uuid import uuid4
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd

SUMMARY = ["manifest.json","mse.csv","paired_comparisons.csv","coverage.csv"]


@contextmanager
def scratch_space(folder):
    folder=folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    scratch=folder/("collect_"+uuid4().hex)
    scratch.mkdir()
    try:
        yield scratch
    finally:
        if scratch.resolve().parent==folder:
            shutil.rmtree(scratch)


def equal_probability_intervals(cell, cfg, totals):
    mode = cfg["mode"]
    target = "full" if mode=="conditional" else "truth"
    for row in cell["rows"]:
        if row["method"] != "paper_original" or row["status"] != "ok":
            continue
        r, M, dist = row["r"], row["M"], row["dist"]
        snaps = [x["snapshots"]["200"] for x in cell["outers"]["paper_"+dist][:M]]
        beta = np.asarray([s["beta"] for s in snaps])
        precision = np.linalg.inv([s["S"] for s in snaps])
        weights = np.linalg.inv(precision.sum(axis=0)) @ precision
        point = np.einsum("lij,lj->i",weights,beta)
        np.testing.assert_allclose(point,[row["beta"+str(j)] for j in range(3)],rtol=1e-10,atol=2e-12)
        g = (weights @ weights.swapaxes(-1,-2)).sum(axis=0)
        centered = beta-beta.mean(axis=0)
        variance = g @ (centered.T @ centered / (M-1))
        if mode=="unconditional":
            q = r/cfg["n"]
            a = {"gamma":1, "beta":1-q+1/3, "geom":2*(1-q)}[dist]
            variance = (q/a * np.linalg.inv(g) + np.eye(3)) @ variance
        diag = variance.diagonal()
        valid = diag > 0
        half = 1.959963984540054 * np.sqrt(np.maximum(0,diag))
        hits = abs(point-[row[target+str(j)] for j in range(3)]) <= half
        totals[r,M,dist] += np.stack([valid,valid & hits,np.where(valid,2*half,0)])


def collect(archive, folder):
    root = Path(__file__).resolve().parent
    with ZipFile(archive) as z, scratch_space(folder) as scratch:
        cfg = json.loads(z.read("manifest.json"))["config"]
        case, = cfg["cases"]
        mode = cfg["mode"]
        if mode not in {"conditional", "unconditional"} or case not in range(1,13):
            raise ValueError("Unrecognized simulation setting")
        if cfg["purpose"]!="formal" or cfg["reps"]!=1000 or cfg["m"]!=[200] or cfg["M"]!=[20,50]:
            raise ValueError("Expected a full manuscript MSE run")
        cells = [n for n in z.namelist() if n.startswith("cells/") and n.endswith(".json")]
        key = f"{mode}{case:02}"
        missing=json.loads((root/"reference/excluded_cells.json").read_text()).get(key,[])
        expected={(i,r) for i in range(cfg["reps"]) for r in cfg["r"]} - {tuple(x) for x in missing}
        seen=set()
        tempdir=Path(scratch)
        rebuild=False
        if missing:
            with z.open("replicate_metrics.csv") as stream:
                metrics=pd.read_csv(stream,usecols=["method","rep","r"])
            observed=set(metrics.loc[metrics.method=="paper_original",["rep","r"]].drop_duplicates().itertuples(index=False,name=None))
            rebuild=observed!=expected
        if rebuild:
            (tempdir/"cells").mkdir()
            (tempdir/"manifest.json").write_bytes(z.read("manifest.json"))
        totals = defaultdict(lambda:np.zeros((3,3)))
        for name in cells:
            filename=re.fullmatch(rf"cells/case{case:02}_rep(\d+)_r(\d+)\.json",name)
            if filename is None:
                raise ValueError(f"Unrecognized checkpoint filename: {name}")
            rep,r=map(int,filename.groups())
            if (rep,r) not in expected:
                continue
            cell=json.loads(z.read(name))
            if not cell.get("complete") or (rep,r) in seen:
                raise ValueError(f"Missing or duplicate completed cell: {name}")
            seen.add((rep,r))
            equal_probability_intervals(cell,cfg,totals)
            if rebuild:
                (tempdir/name).write_text(json.dumps({"complete":True,"rows":cell["rows"]}),encoding="utf-8")
        if seen!=expected:
            raise ValueError(f"Missing {len(expected-seen)} cells used for the manuscript")
        if rebuild:
            sys.path.insert(0,str(root/"simulation"))
            from summarize import summarize
            summarize(tempdir)
        rows=[]
        for (r,M,dist),(valid,hits,length) in sorted(totals.items()):
            for j in range(3):
                rows.append((mode,case,r,M,dist,j+1,int(valid[j]),hits[j]/valid[j],length[j]/valid[j]))
        coverage = pd.DataFrame(rows,columns=["mode","case","r","M","dist","coef","valid","coverage","length"])
        if len(coverage)!=90:
            raise ValueError("Incomplete comparator coverage")
        folder.mkdir(parents=True,exist_ok=True)
        dest = folder/f"{mode}{case:02}.zip"
        temp = scratch/"output.zip"
        with ZipFile(temp,"w",ZIP_DEFLATED) as out:
            for name in SUMMARY:
                out.writestr(name,(tempdir/name).read_bytes() if rebuild else z.read(name))
            out.writestr("original_intervals.csv",coverage.to_csv(index=False))
        temp.replace(dest)
        print(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"regenerated")
    args=parser.parse_args()
    collect(args.archive,args.out)
