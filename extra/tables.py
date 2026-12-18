"""Regenerate Tables S6 and S7 from the archived paired results and pilot draws."""
from pathlib import Path
import csv, json, hashlib, math, statistics as st
from collections import defaultdict
here=Path(__file__).resolve().parent
out=here.parent/'generated'
out.mkdir(exist_ok=True)
def read(name):
    with (here/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/('table_'+name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def tex(name,rows):
    (out/('rows_'+name+'.tex')).write_text('\n'.join(' & '.join(row)+r'\\' for row in rows)+'\n',encoding='utf8')
for name,h in json.loads((here/'metadata.json').read_text())['hashes'].items():
    assert hashlib.sha256((here/'fixed'/name).read_bytes()).hexdigest()==h
assert len(json.loads((here/'controls.json').read_text()))==12
p=read('paired.csv')
assert len(p)==12000
a=defaultdict(dict)
for x in p:
    assert x['status']=='ok' and x['common_success']=='1'
    key=int(x['r']),int(x['case']),x['arm']
    err=sum((float(x['beta'+i])-float(x['full'+i]))**2 for i in '123')
    assert math.isclose(err,float(x['sq_error']),rel_tol=1e-10,abs_tol=1e-19)
    a[key][int(x['rep'])]=(err,int(x['s']))
summ=[];lines=[]
for r in (1000,3000):
    for c in (1,3,5,7,9,11):
        def get(arm):
            z=a[r,c,arm]
            assert set(z)==set(range(200)) and len({s for _,s in z.values()})==1
            return [z[i][0] for i in range(200)],z[0][1]
        b,s=get('Adaptive')
        m=st.mean(b)
        l=[f'{r:,}', ['Linear','Logistic','Probit'][(c-1)//4],r'\(N_0\)' if c%4==1 else r'\(t_3\)',f'{s:,}',f'{m*1e5:.3f}']
        for pct in (0,10,25,50):
            v,k=get('IF'+str(pct))
            assert k==r*pct//100
            if s==k:assert b==v
            d=[x-y for x,y in zip(v,b)]
            se=st.stdev(d)/math.sqrt(200)
            # t(199), two sided
            lo=st.mean(d)-1.971956544249395*se
            hi=st.mean(d)+1.971956544249395*se
            ratio=st.mean(v)/m
            summ.append(dict(case=c,r=r,adaptive_s=s,adaptive_mse=m,fixed_pct=pct,fixed_mse=st.mean(v),
                ratio=ratio,paired_diff=st.mean(d),MCSE=se,MC95_L=lo,MC95_U=hi))
            l.append(f'{ratio:.3f}'+(r'\(^*\)' if lo>0 or hi<0 else ''))
        lines.append(l)
write('S6',summ);tex('S6',lines)
data=read('pilot_draws.csv')
assert len(data)==30000
groups=defaultdict(dict)
for x in data:
    k=int(x['n0']),int(x['case']),int(x['r'])
    excess=100*(float(x['objective'])/float(x['oracle'])-1)
    assert excess>=-1e-7
    groups[k][int(x['pilot'])]=excess
rows=[]; lines=[]
for n in (50,100,200,500,1000):
    by=[]
    for r in range(1000,5001,1000):
        v=[]
        for c in range(1,13):
            g=groups[n,c,r]
            assert set(g)==set(range(100))
            v.append(st.median(g.values()))
            rows.append(dict(n0=n,r=r,case=c,median_excess_pct=v[-1]))
        by.append(v)
    allv=sum(by,[])
    lines.append([f'{n:,}']+[f'{st.median(v):.2f}' for v in by]+[f'{st.median(allv):.2f}',f'{max(allv):.2f}'])
write('S7',rows);tex('S7',lines)
print('Tables S6 and S7 checked and regenerated.')
