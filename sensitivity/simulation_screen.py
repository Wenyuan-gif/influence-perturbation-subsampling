"""Rebuild the 60 conditional design checks, without fitting main subsamples."""
from pathlib import Path
import sys,csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"simulation"))
import engine as e

def main():
    rows=[]
    for case in range(1,13):
        seed,fixed=2026102603,2000001
        X,y,_=e.generate(case,10000,fixed,seed)
        pilot=e.setup_pilot(X,y,e.CASES[case][0],200,e.rng(seed,case,fixed,102))
        for r in range(1000,5001,1000):
            p,s,j,j0=e.protected_design(pilot["a"],r,.5)
            q,t,h,_=e.protected_design(pilot["a"],r,.75)
            rows.append(dict(case=case,r=r,s50=s,s75=t,q50=min(p),q75=min(q),J50_over_J0=j/j0,J75_over_J0=h/j0,J_drop_percent=100*(1-h/j)))
    with (ROOT/"reference/conditional_cap_sensitivity.csv").open(encoding="utf-8-sig") as f:
        expected={(int(v["case"]),int(v["r"])):v for v in csv.DictReader(f)}
    for row in rows:
        old=expected[row["case"],row["r"]]
        assert all(abs(float(old[k])-v)<1e-7 for k,v in row.items())
    out=ROOT/"generated/conditional_cap_sensitivity.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Verified all 60 fixed-data design comparisons.")

if __name__=="__main__": main()
