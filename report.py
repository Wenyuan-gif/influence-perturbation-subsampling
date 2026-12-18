"""Rebuild the manuscript tables and the inputs to Figures 1–3 and S1–S7."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["mode", "case", "r", "M", "dist"]
APPS = ("sparcs", "logit", "probit")


def summary_inputs(source):
    points, comparisons, intervals, full = [], [], [], []
    for mode in ["conditional", "unconditional"]:
        target = "to_full" if mode == "conditional" else "unconditional"
        for case in range(1, 13):
            with ZipFile(source / f"{mode}{case:02}.zip") as z:
                def read(name):
                    with z.open(name + ".csv") as stream:
                        return pd.read_csv(stream)
                cfg = json.loads(z.read("manifest.json"))["config"]
                if cfg["cases"] != [case] or cfg["mode"] != mode:
                    raise ValueError(f"Incorrect case archive: {mode}{case:02}")
                mse = read("mse")
                p = read("paired_comparisons").query("reference == 'paper_original'").copy()
                p["mode"], p["model"] = mode, mse.model.iloc[0]
                p["paired_MSE_ratio"] = p[target + "_ratio"]
                p["valid_pairs"] = p[target + "_valid_pairs"]
                comparisons.append(p[KEY + ["model","paired_MSE_ratio","valid_pairs"]])
                sel = mse[mse.method.isin(["paper_original","new"])].copy()
                sel["mode"], sel["mse"] = mode, sel["mse_" + target]
                points.append(sel[KEY + ["model","method","mse","point_seconds_mean"]])
                if mode == "unconditional":
                    full.append((mode, case, mse.loc[mse.method == "Full", "mse_unconditional"].iloc[0], mse.model.iloc[0]))
                proposed = read("coverage").query("method=='new' and interval_rule=='candidate_first_order_normal_95'").copy()
                proposed["mode"], proposed["coef"] = mode, proposed.parameter.str[4:].astype(int)
                proposed = proposed.rename(columns={"coverage":"coverage_IF","mean_length":"length_IF","valid_intervals":"valid_IF"})
                original = read("original_intervals").rename(columns={"coverage":"coverage_EP","length":"length_EP","valid":"valid_EP"})
                intervals.append(original.merge(proposed[KEY + ["coef","model","coverage_IF","length_IF","valid_IF"]],
                                                on=KEY+["coef"], validate="one_to_one"))
    curves = pd.concat(points, ignore_index=True)
    paired = pd.concat(comparisons, ignore_index=True)
    coverage = pd.concat(intervals, ignore_index=True)
    for frame, keys, count in [(curves, KEY+["method"],1440),(paired,KEY,720),(coverage,KEY+["coef"],2160)]:
        if len(frame) != count or frame.duplicated(keys).any():
            raise ValueError("Missing or duplicate settings in simulation summaries")
    return curves, paired, coverage, pd.DataFrame(full, columns=["mode","case","full_mse","model"])


def application_pairs(name, archive):
    """Extract just the published contrasts and method times from a full 30-pair output."""
    labels = ([f"APR Severity of Illness Code_{i}" for i in [2,3,4]] if name == "sparcs"
              else ["prior_1", "prior_2plus"])
    records = []
    with ZipFile(archive) as z:
        meta = json.loads(z.read("metadata.json"))
        if (meta["replicates"],meta["r"],meta["inner"],meta["outer"]) != (30,10000,200,50):
            raise ValueError("Expected the formal 30-pair analysis")
        if name != "sparcs" and meta["model"] != name:
            raise ValueError("Incorrect diabetes model")
        for i in range(1,31):
            row = json.loads(z.read(f"pair_{i:03}.json"))
            if row["rep"] != i:
                raise ValueError("Incorrect pair number")
            for label in labels:
                j = meta["labels"].index(label)
                records.append((name,i,label,meta["full"][j],row["paper"]["beta"][j],row["new"]["beta"][j],
                                row["paper"]["seconds"],row["new"]["seconds"]))
    return pd.DataFrame(records, columns=["analysis","pair","contrast","full","EP","IF","seconds_EP","seconds_IF"])


def application_table(pairs):
    rows = []
    for (name,contrast), group in pairs.groupby(["analysis","contrast"],sort=False):
        if sorted(group["pair"].tolist()) != list(range(1,31)) or group.full.nunique()!=1:
            raise ValueError("Incomplete or inconsistent application output")
        mse_ep, mse_if = ((group[key]-group.full).pow(2).mean() for key in ["EP","IF"])
        rows.append((name,contrast,group.full.iloc[0],group.EP.mean(),mse_ep**.5,group.IF.mean(),
                     mse_if**.5,100*(1-mse_if/mse_ep),group.seconds_EP.mean(),group.seconds_IF.mean()))
    return pd.DataFrame(rows, columns=["model","contrast","full","mean_EP","RMSE_EP","mean_IF","RMSE_IF",
                                       "MSE_reduction_pct","seconds_EP","seconds_IF"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=Path, default=ROOT/"reference/simulations")
    parser.add_argument("--out", type=Path, default=ROOT/"generated")
    for name in APPS:
        parser.add_argument("--"+name, type=Path, help="Fresh formal result ZIP, replacing the supplied aggregate")
    parser.add_argument("--figures", action="store_true", help="Draw Figures 1-3 and S1-S7. Use reproduce.py --figures for all 11 figures.")
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable name or full path")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    curves, paired, coverage, full = summary_inputs(args.simulations)
    curves.to_csv(args.out/"plots.csv",index=False)
    full.to_csv(args.out/"full_reference.csv",index=False)
    paired.to_csv(args.out/"paired_MSE.csv",index=False)
    coverage.to_csv(args.out/"coverage_all.csv",index=False)
    for n,r in [("1",3000),("S1",1000),("S2",5000)]:
        subset = coverage.query("r==@r and M==50 and coef==1")
        wide = subset.pivot(index=["mode","case","model"],columns="dist",values=["coverage_EP","coverage_IF","length_EP","length_IF"])
        table = pd.DataFrame(index=wide.index)
        for d in ["gamma","beta","geom"]:
            for method in ["EP","IF"]:
                table[f"{d}_CP_pct_{method}"] = 100*wide["coverage_"+method,d]
        for method in ["EP","IF"]:
            table["gamma_length_"+method] = wide["length_"+method,"gamma"]
        table.to_csv(args.out/f"table_{n}.csv")
    t = curves.query("r==3000 and dist=='gamma' and case in [1,5,9]")
    wide = t.pivot(index=["mode","case","model"],columns=["M","method"],values="point_seconds_mean")
    wide = wide.reindex(columns=[(m,method) for m in [20,50] for method in ["paper_original","new"]])
    wide.columns = ["M20_EP","M20_IF","M50_EP","M50_IF"]
    wide.to_csv(args.out/"table_2.csv")
    apps = []
    for name in APPS:
        archive = getattr(args,name)
        apps.append(application_pairs(name,archive) if archive else pd.read_csv(ROOT/"reference"/(name+"_pairs.csv")))
    table = application_table(pd.concat(apps))
    for num,subset in [(3,table[table.model=="sparcs"]),(4,table[table.model!="sparcs"])]:
        subset.to_csv(args.out/f"table_{num}.csv",index=False)
    print(f"Smaller paired MSE in {(paired.paired_MSE_ratio < 1).sum()} of {len(paired)} comparisons.")
    print(table[["model","contrast","MSE_reduction_pct"]].to_string(index=False))
    if args.figures:
        executable = shutil.which(args.rscript)
        if not executable:
            parser.error("Rscript was not found. Pass --rscript with its full path.")
        subprocess.run([executable,"--vanilla",str(ROOT/"plots.R")],cwd=args.out,check=True)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
