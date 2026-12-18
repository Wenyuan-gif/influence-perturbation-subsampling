from pathlib import Path
import csv, io, math, statistics as st
from zipfile import ZipFile
root=Path(__file__).resolve().parent
o=root/"reference"
out=root/"generated"
out.mkdir(exist_ok=True)
def read(name):return list(csv.DictReader((o/name).open(encoding='utf-8')))
def box(title,table,note):
 return r'\par\medskip\noindent\begin{minipage}{\linewidth}\centering'+'\n'+title+r'\par\smallskip'+'\n'+table+r'\par\smallskip'+'\n'+r'\raggedright\footnotesize '+note+r'\par\end{minipage}\par\medskip'+'\n'
app_rows=[]
for a in sorted(read('application_summary.csv'),key=lambda x:['SPARCS','logit','probit'].index(x['model'])):
 k=a['model'];fmt=',.2f' if k=='SPARCS' else '.5f'
 app_rows.append(' & '.join([{'SPARCS':'Cost, linear','logit':'Readmission, logistic','probit':'Readmission, probit'}[k],*[format(float(a['l2_'+t]),fmt) for t in ['EP','IF']],*[format(float(a['seconds_'+t]),'.2f') for t in ['EP','IF']],format(float(a['median_s']),',.0f')])+r'\\')
app=box(r'\refstepcounter{table}\textbf{Table~\thetable.} Mean distance from the full-data fit, mean computing time, and median certainty-set size.\label{tab:application-l2}',r"""\small\begin{tabular}{lrrrrr}\hline
 & \multicolumn{2}{c}{Mean \(L_2\) distance} & \multicolumn{2}{c}{Time (s)} & Median \(\widehat s\)\\
Analysis & EP & IF & EP & IF & IF\\\hline
"""+'\n'.join(app_rows)+r'\hline\end{tabular}',r'EP and IF denote equal-probability and influence-guided perturbation subsampling. Euclidean distances were computed within each of 30 paired runs using all fitted coefficients (26 for costs and 10 for each readmission model), then averaged. Distances are on the original coefficient scale and should be compared within models. Times refer to the two subsampling procedures and include pilot fitting and scoring for IF.')
design=read('certainty_design.csv');accuracy=read('paired_accuracy.csv')
rows=[]
models=['Linear','Logistic','Probit']; dist=[r'$N_0$',r'$N_1$',r'$t_3$',r'$t_5$']
for mode in ('conditional','unconditional'):
 rows.append(r'\multicolumn{10}{l}{\itshape '+mode.title()+r'}\\')
 for case in range(1,13):
  x=next(x for x in accuracy if x['mode']==mode and int(x['case'])==case and x['r']=='3000' and x['M']=='50' and x['dist']=='gamma')
  vals=[format(float(x[k+'_'+t])*1000,'.2f') for k in ['bias','sd','rmse'] for t in ['EP','IF']]+[format(float(x['coverage_'+t])*100,'.1f') for t in ['EP','IF']]
  rows.append(' & '.join([models[(case-1)//4] if case%4==1 else '',dist[(case-1)%4],*vals])+r'\\')
supp1=box(r'\textbf{Table S3.} Bias, empirical standard deviation, RMSE, and empirical coverage for the first coefficient.',r"""\small\setlength{\tabcolsep}{3pt}\begin{tabular}{llrrrrrrrr}\hline
 & &\multicolumn{2}{c}{Bias} & \multicolumn{2}{c}{SD} & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{Coverage (\%)}\\
 Model & Design & EP & IF & EP & IF & EP & IF & EP & IF\\\hline
"""+'\n'.join(rows)+r'\hline\end{tabular}',r'At \(r/n=0.30\), \(M=50\), with gamma perturbations. Bias, SD, and RMSE are multiplied by 1,000. Errors are relative to the full-data estimate (conditional) or the true coefficient (unconditional). Point summaries use paired successful runs. Coverage uses valid nominal 95\% intervals for each procedure. EP and IF denote the equal-probability and proposed methods. \(N_0,N_1\) are the mean-zero and nonzero-mean normal designs.')
rows=[]
for case in range(1,13):
 x=next(x for x in design if x['mode']=='unconditional' and int(x['case'])==case and x['r']=='3000')
 rows.append(' & '.join([models[(case-1)//4] if case%4==1 else '',dist[(case-1)%4],x['recorded'],*[f'{100*float(x[k]):.1f}' for k in ['q25','median_share','q75','cap_rate']]])+r'\\')
supp2=box(r'\textbf{Table S4.} Variation in certainty inclusion across regenerated datasets at \(r/n=0.30\).',r"""\small\begin{tabular}{llrrrrr}\hline
Model & Design & Datasets & Q1 (\%) & Median (\%) & Q3 (\%) & At ceiling (\%)\\\hline
"""+'\n'.join(rows)+r'\hline\end{tabular}',r'Quartiles summarize the fraction \(\widehat s/r\) of the budget reserved for certainty observations. The last column gives the percentage of recorded designs with \(\widehat s=\lfloor r/2\rfloor\). Each available dataset and pilot design is counted once, irrespective of how many fits reuse it.')
def records(z,name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))

with ZipFile(o/'cap75_results.zip') as z:
    sims=records(z,'paired_replicates.csv')
arows=[]
for case,setting in [(6,r'Logistic, \(r=3{,}000\)'),(10,r'Probit, \(r=2{,}000\)')]:
    a=[x for x in sims if int(x['case'])==case]
    assert len(a)==len({x['rep'] for x in a})==1000 and all(x['status50']==x['status75']=='ok' for x in a)
    sq,cp=[],[]
    for cap in ('50','75'):
        sq.append([sum((float(x[f'beta{cap}_{j}'])-float(x[f'full_{j}']))**2 for j in range(1,4)) for x in a])
        cp.append(100*st.mean(abs(float(x[f'beta{cap}_1'])-float(x['full_1'])) <=1.959963984540054*math.sqrt(float(x[f'var{cap}_1'])) for x in a))
    u,v=map(st.mean,sq)
    ratio=v/u
    half=1.96*st.stdev(y/v-x/u for x,y in zip(*sq))/math.sqrt(len(a))
    arows.append(' & '.join([setting,f"{int(a[0]['s50']):,}",f"{int(a[0]['s75']):,}",f'{u*1e4:.3f}',f'{v*1e4:.3f}',f'{ratio:.3f} ({ratio*math.exp(-half):.3f}, {ratio*math.exp(half):.3f})',f'{cp[0]:.1f}',f'{cp[1]:.1f}'])+r'\\')
with ZipFile(o/'diabetes_cap_results.zip') as z:
    sums=records(z,'summary.csv')
    pairs=records(z,'paired_distances.csv')
brows=[]
for x in sums:
    a=[p for p in pairs if p['model']==x['model']]
    hits=sum(int(p['s50'])==5000 for p in a)
    nums=[float(x[k]) for k in ('mean_l2_50','mean_l2_75','delta_75_minus_50','mc95_low','mc95_high')]

    assert len(a)==len({p["rep"] for p in a})==30
    delta=[float(p["l2_75"])-float(p["l2_50"]) for p in a]
    avg=st.mean(delta); halfwidth=2.045229642132703*st.stdev(delta)/math.sqrt(len(a))
    rebuilt=[st.mean(float(p[key]) for p in a) for key in ("l2_50","l2_75")]+[avg,avg-halfwidth,avg+halfwidth]
    assert all(math.isclose(v,b,abs_tol=1e-11) for v,b in zip(nums,rebuilt))
    brows.append(' & '.join(['Logistic' if x['model']=='logit' else 'Probit',f'{hits}/{len(a)}',*[f'{n:.5f}' for n in nums[:2]],f'\\({nums[2]:.5f}\\)',f'\\(({nums[3]:.5f}, {nums[4]:.5f})\\)'])+r'\\')

table=r'''\par\bigskip\noindent\begin{minipage}{\linewidth}
\centering
\textbf{Table S5.} Sensitivity of estimation accuracy to the upper bound on certainty inclusion.
\par\medskip
\small
\textit{A. Conditional simulation, 1,000 paired repetitions per setting}\par\smallskip
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrcrr@{}}\hline
& \multicolumn{2}{c}{Certainty count} & \multicolumn{2}{c}{MSE \((\times10^4)\)} & MSE ratio & \multicolumn{2}{c}{Coverage (\%)}\\
Model and budget & Half & Relaxed & Half & Relaxed & (95\% MC interval) & Half & Relaxed\\\hline
@A@
\hline\end{tabular*}
\par\medskip
\textit{B. Diabetes readmission, 30 paired runs per model}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrc@{}}\hline
 & Runs at & \multicolumn{2}{c}{Mean \(L_2\) distance} & Paired & 95\% MC interval\\
Model & original cap & Half & Relaxed & difference & for difference\\\hline
@B@
\hline\end{tabular*}
\par\smallskip\raggedright\footnotesize
Half and Relaxed denote the caps \(\lfloor r/2\rfloor\) and \(\lfloor 3r/4\rfloor\). Within each pair the data, pilot sample, subsampling budget, and random-number streams were held fixed. In panel A, both settings use nonzero-mean normal covariates, \(M=50\) subsamples, and \(m=200\) perturbations per subsample (gamma for logistic and geometric for probit regression). MSE is the mean squared Euclidean distance to the full-data estimate. Coverage is for the first coefficient at the nominal 95\% level. The MSE ratio (relaxed/half) has a paired Monte Carlo (MC) interval computed on the log scale by the delta method. In panel B, \(r=10{,}000\) and the difference is relaxed minus half. Intervals use the standard error of the 30 paired distance differences and a \(t_{29}\) critical value. Each model includes one pair with identical designs and hence zero difference. All MC intervals describe variation across repetitions conditional on the observed data. In the SPARCS analysis, relaxing the ceiling left all 30 designs unchanged.
\end{minipage}\par
'''.replace('@A@','\n'.join(arows)).replace('@B@','\n'.join(brows))

for name, text in [("application_l2",app),("S3",supp1),("S4",supp2),("S5",table)]:
    (out/(name+".tex")).write_text(text,encoding="utf8")
