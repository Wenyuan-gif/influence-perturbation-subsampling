"""Add fixed-m sparse-pivot intervals without changing any point or variance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
RULE='fixed_m_sparse_gaussian_pivot_95'
def key(m,M,dist):return f'd3_m{int(m)}_M{int(M)}_{dist}'
def add_calibrated_coverage(root):
 root=Path(root);cfg=json.loads((root/'manifest.json').read_text(encoding='utf-8'))['config']
 p=root/'coverage.csv'
 if not p.exists() or p.stat().st_size<4:return
 C=pd.read_csv(p)
 if C.empty:return
 C=C[C.interval_rule!=RULE].copy()
 R=pd.read_csv(root/'replicate_metrics.csv');table=json.loads((ROOT/'critical_values.json').read_text(encoding='utf-8'));rows=[];used={}
 conditional=cfg['mode']=='conditional'
 for _,row in C.iterrows():
  if row['method'] not in ('new','paper') or int(row.algorithm)!=3:continue
  tag=key(row.m,row.M,row.dist)
  if tag not in table['entries']:raise RuntimeError('Missing critical value: '+tag)
  entry=table['entries'][tag];used[tag]=entry;q=entry['critical'];h=entry['approx_mc_halfwidth']
  g=R[(R.case==row['case'])&(R.algorithm==3)&(R.method==row['method'])&(R.dist==row.dist)&(R.r==row.r)&(R.m==row.m)&(R.M==row.M)]
  j=int(row.parameter[4:])-1;v=f'var_cond{j}' if conditional else f'var_unc{j}';t=f'full{j}' if conditional else f'truth{j}'
  good=g[(g.status=='ok')&np.isfinite(g[v])&(g[v]>=0)&np.isfinite(g[t])&np.isfinite(g[f'beta{j}'])]
  err=(good[f'beta{j}']-good[t]).abs();se=np.sqrt(good[v]);cover=err<=q*se
  r=row.to_dict();n=len(good);cp=float(cover.mean()) if n else np.nan
  r.update(interval_rule=RULE,critical=q,critical_approx_mc_halfwidth=h,coverage=cp,coverage_mcse=np.sqrt(cp*(1-cp)/n) if n else np.nan,coverage_including_failures=float(cover.sum()/len(g)) if len(g) else np.nan,mean_length=float(2*q*se.mean()) if n else np.nan,coverage_at_critical_mc_low=float((err<=max(0.,q-h)*se).mean()) if n else np.nan,coverage_at_critical_mc_high=float((err<=(q+h)*se).mean()) if n else np.nan,inference_scope='Sparse proportional-covariance limit; binary t3/t5 empirical only; finite r/n may differ')
  rows.append(r)
 if rows:C=pd.concat([C,pd.DataFrame(rows)],ignore_index=True)
 lo=[];hi=[]
 for _,r in C.iterrows():
  n=r.valid_intervals;cpw=r.coverage
  if not np.isfinite(n) or n<=0 or not np.isfinite(cpw):lo.append(np.nan);hi.append(np.nan);continue
  z=1.959963984540054;den=1+z*z/n;mid=(cpw+z*z/(2*n))/den;half=z*np.sqrt(cpw*(1-cpw)/n+z*z/(4*n*n))/den
  lo.append(mid-half);hi.append(mid+half)
 C['coverage_wilson95_low']=lo;C['coverage_wilson95_high']=hi
 C.to_csv(p,index=False,encoding='utf-8-sig')
 (root/'critical_values_used.json').write_text(json.dumps(used,indent=2),encoding='utf-8')
 (root/'calibration_audit.json').write_text(json.dumps(dict(point_estimates_unchanged=True,variance_estimates_unchanged=True,added_interval_rows=len(rows),normal_intervals_retained=True,calibrated_methods=['new','paper'],paper_original_calibrated=False,finite_sample_coverage_guaranteed=False),indent=2),encoding='utf-8')
if __name__=='__main__':
 import sys
 add_calibrated_coverage(sys.argv[1])

