"""Reconstruct the original application pilots and compare the two design caps."""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APPS = ROOT.parent / "applications"
sys.path.insert(0, str(APPS / "diabetes"))
import engine as e
import numpy as np

rows = []
for model in ("logit", "probit", "SPARCS"):
    cost = model == "SPARCS"
    data = APPS / ("sparcs" if cost else "diabetes") / "data.npz"
    with zipfile.ZipFile(ROOT / "reference" / (model + "_30pairs_results.zip")) as z, np.load(data) as d:
        meta = json.loads(z.read("metadata.json"))
        sys.path.insert(0, str(APPS))
        from prepare import verify_arrays
        verify_arrays("sparcs" if cost else "diabetes",{k:d[k] for k in d.files})
        y = d["y"]
        if cost:
            Z, g = d["Z"], d["g"]
        else:
            X = d["X"]
        r = meta["r"]
        half = r // 2
        for rep in range(meta["replicates"]):
            gen = e.rng(meta["seed"], rep, 102)
            if cost:
                idx = gen.choice(len(y), 2000, replace=False)
                xp = Z[g[idx]]
                beta, _ = e.fit(xp, y[idx], np.ones(2000), "linear", penalty=.0005)
                inv = e.spd_inverse((xp.T @ xp + np.eye(xp.shape[1])) / 2000)
                a = ((Z @ beta)[g] - y)**2 * np.sum((Z @ inv.T)**2, axis=1)[g]
            else:
                a = e.setup_pilot(X, y, model, meta["pilot"], gen)["a"]
            p, s, J, J0 = e.protected_design(a, r, .5)
            q, t, H, _ = e.protected_design(a, r, .75)
            observed = json.loads(z.read(f"pair_{rep+1:03}.json"))["new"]
            assert s == observed["certainty"]
            np.testing.assert_allclose(100*(1-J/J0), observed["J_drop_pct"], atol=1e-7)
            # Use the same index ordering as the design for ties at the boundary.
            top = np.flatnonzero(p == 1)
            ordered = np.sort(a)[::-1]
            threshold = ordered[half:].sum() / (r-half)
            rows.append(dict(model=model,rep=rep+1,n=len(y),r=r,s50=s,s75=t,
                             score_share_s50=a[top].sum()/a.sum(),
                             readmitted_share_s50="" if cost else y[top].mean(),
                             next_score_over_threshold_at_half=ordered[half]/threshold,
                             q50=p.min(),q75=q.min(),extra_J_drop_pct=100*(1-H/J)))
out = ROOT / "generated/application_cap_diagnostics.csv"
out.parent.mkdir(exist_ok=True)
with out.open("w",encoding="utf-8-sig",newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for model in ("logit","probit","SPARCS"):
    rr = [v for v in rows if v["model"]==model]
    print(model)
    for k in ("s50","s75","score_share_s50","readmitted_share_s50","next_score_over_threshold_at_half","q50","q75","extra_J_drop_pct"):
        if rr[0][k]!="":
            print(k,np.round(np.percentile([v[k] for v in rr],[0,50,100]),6))
    print("favorable step beyond cap",sum(v["next_score_over_threshold_at_half"]>1 for v in rr))
