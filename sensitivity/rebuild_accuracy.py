from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
import json
here=Path(__file__).resolve().parent
root=here/'generated'
root.mkdir(exist_ok=True)
ref=here.parent/'reference'
qa=here.parent/'generated'
omits=json.loads((ref/'excluded_cells.json').read_text())
paired=pd.read_csv(qa/'paired_MSE.csv')
cover=pd.read_csv(qa/'coverage_all.csv').query('coef==1')
keys=['mode','case','r','M','dist']
designs=[]; estimates=[]
for fn in (here.parent/'simulation/results').glob('*/share_results.zip'):
    with ZipFile(fn) as z:
        cfg=json.loads(z.read('manifest.json'))['config']
        mode=cfg['mode']; case,=cfg['cases'];
        if cfg['n']!=10000 or mode not in ('conditional','unconditional'):continue
        assert cfg['n']==10000
        t='full' if mode=='conditional' else 'truth'
        cols=['rep','r','method','dist','M','status','protected_n']+[f'{prefix}{j}' for prefix in ['beta',t] for j in range(3)]
        a=pd.read_csv(z.open('replicate_metrics.csv'),usecols=cols)
    a=a[a.method.isin(['new','paper_original'])].copy()
    for rep,r in omits.get(f'{mode}{case:02}',[]):
        a=a[~((a.rep==rep)&(a.r==r))]
    new=a[a.method=='new']
    sw=new[['rep','r','protected_n']].dropna().drop_duplicates()
    assert not sw.duplicated(['rep','r']).any()
    assert ((sw.protected_n>=0)&(sw.protected_n<=sw.r/2)).all()
    for r,df in sw.groupby('r'):
        h=df.protected_n/r
        if mode=='conditional':assert h.nunique()==1
        designs.append(dict(mode=mode,case=case,r=r,recorded=len(df),median_s=df.protected_n.median(),median_share=h.median(),q25=h.quantile(.25),q75=h.quantile(.75),cap_rate=(h==.5).mean()))
    a=a[a.status=='ok'].copy()
    for j in range(3):a[f'e{j}']=a[f'beta{j}']-a[f'{t}{j}']
    cols=['rep','r','M','dist']; err=['e0','e1','e2']
    d=a[a.method=='new'][cols+err].merge(a[a.method=='paper_original'][cols+err],on=cols,suffixes=('_IF','_EP'),validate='one_to_one')
    for (r,m,dist),df in d.groupby(['r','M','dist']):
        row=dict(mode=mode,case=case,r=r,M=m,dist=dist,n_pairs=len(df))
        for tag in ['IF','EP']:
            e=df['e0_'+tag].to_numpy()
            arr=df[[i+'_'+tag for i in err]].to_numpy()
            assert np.isfinite(arr).all()
            row.update({f'bias_{tag}':e.mean(),f'sd_{tag}':e.std(ddof=1),f'rmse_{tag}':np.sqrt((e**2).mean()),f'vec_mse_{tag}':(arr**2).sum(axis=1).mean()})
        estimates.append(row)
d=pd.DataFrame(designs).sort_values(['mode','case','r'])
b=pd.DataFrame(estimates).merge(paired,on=keys,validate='one_to_one').merge(cover.drop(columns='model'),on=keys,validate='one_to_one').sort_values(keys)
assert len(d)==120 and len(b)==720
assert (b.n_pairs==b.valid_pairs).all()
np.testing.assert_allclose(b.vec_mse_IF/b.vec_mse_EP,b.paired_MSE_ratio,rtol=1e-8)
d.to_csv(root/'certainty_design.csv',index=False)
b.to_csv(root/'paired_accuracy.csv',index=False)
apps=[]
for fn in sorted((here/'reference').glob('*30pairs_results.zip')):
    with ZipFile(fn) as z:
        meta=json.loads(z.read('metadata.json'))
        pairs=[json.loads(z.read(n)) for n in z.namelist() if n.startswith('pair_') and n.endswith('.json')]
    assert len(pairs)==len(set(p['rep'] for p in pairs))==30
    s=np.array([p['new']['certainty'] for p in pairs]);full=np.array(meta['full'])
    row=dict(model=fn.name.split('_')[0],n=meta['n'],r=meta['r'],dimension=len(full),median_s=np.median(s),cap_runs=(s==meta['r']//2).sum())
    for method,tag in [('new','IF'),('paper','EP')]:
        row['l2_'+tag]=np.mean([np.linalg.norm(np.array(p[method]['beta'])-full) for p in pairs])
        row['seconds_'+tag]=np.mean([p[method]['seconds'] for p in pairs])
    apps.append(row)
pd.DataFrame(apps).to_csv(root/'application_summary.csv',index=False)
