"""Dependency-light vector figures: SVG and an HTML index, no GUI required."""
from pathlib import Path
import html,json,math,sys
import numpy as np
import pandas as pd
COLORS=["#2563eb","#dc2626","#16a34a","#9333ea","#ea580c","#0891b2","#a16207","#475569","#db2777","#4f46e5","#15803d","#a21caf","#b45309","#111827"]
def svg_plot(path,series,title,xlabel,ylabel,logy=False,reference=None,footnote=""):
    W,H=1120,max(640,105+24*len(series));left,right,top,bottom=95,760,65,550
    series=[(name,[(float(x),float(y)) for x,y in points if np.isfinite(x) and np.isfinite(y) and (y>0 or not logy)]) for name,points in series]
    series=[(name,points) for name,points in series if points]
    points=[v for _,pts in series for v in pts]
    if not points:return False
    xs=[v[0] for v in points];ys=[math.log10(v[1]) if logy else v[1] for v in points]
    xmin,xmax=min(xs),max(xs)
    if xmin==xmax:xmin-=max(1.,abs(xmin)*.05);xmax+=max(1.,abs(xmax)*.05)
    ymin,ymax=min(ys),max(ys)
    if reference is not None:ymin=min(ymin,reference);ymax=max(ymax,reference)
    span=max(ymax-ymin,abs(ymax)*.05,.05);ymin-=.08*span;ymax+=.08*span
    xp=lambda x:left+(x-xmin)/(xmax-xmin)*(right-left)
    yp=lambda y:bottom-(y-ymin)/(ymax-ymin)*(bottom-top)
    esc=lambda s:html.escape(str(s))
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',
         '<style>text{font-family:Arial,sans-serif;fill:#172033;font-size:14px}.small{font-size:12px}</style>',
         f'<text x="{left}" y="30" font-size="19">{esc(title)}</text>']
    for value in np.linspace(ymin,ymax,6):
        y=yp(value);out += [f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#e2e8f0"/>',
                           f'<text x="{left-12}" y="{y+5}" text-anchor="end">{value:.3g}</text>']
    for value in sorted(set(xs)):
        x=xp(value);out += [f'<text x="{x}" y="{bottom+25}" text-anchor="middle">{value:.4g}</text>']
    out += [f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#475569"/>',
            f'<text x="{(left+right)/2}" y="{bottom+55}" text-anchor="middle">{esc(xlabel)}</text>',
            f'<text transform="translate(25,{(top+bottom)/2}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>']
    if reference is not None:
        y=yp(reference);out += [f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#999" stroke-dasharray="6 5"/>']
    for i,(name,pts) in enumerate(series):
        color=COLORS[i%len(COLORS)]
        coords=[(xp(x),yp(math.log10(y) if logy else y)) for x,y in sorted(pts)]
        poly=" ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        out += [f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2"/>']
        for x,y in coords:out += [f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>']
        ly=75+i*24
        out += [f'<line x1="790" y1="{ly}" x2="820" y2="{ly}" stroke="{color}" stroke-width="2"/>',
                f'<text x="830" y="{ly+5}">{esc(name)}</text>']
    out += [f'<text class="small" x="{left}" y="{H-15}">{esc(footnote)}</text></svg>']
    path.write_text("".join(out),encoding="utf8")
    return True

def label(method,dist):
    return method if dist=="none" else method+" / "+dist

def plot(root):
    root=Path(root);fig=root/"figures";fig.mkdir(exist_ok=True)
    path=root/"summary.csv"
    if not path.exists() or path.stat().st_size<4:return
    s=pd.read_csv(path)
    if s.empty:return
    cfg=json.loads((root/"manifest.json").read_text(encoding="utf8"))["config"]
    conditional_mode=cfg["mode"]=="conditional"
    made=[]
    for case in sorted(s.case.unique()):
        case_data=s[s.case==case]
        model=case_data.model.iloc[0];dgp=case_data.dgp.iloc[0]
        full=case_data[case_data.method=="Full"]
        for algorithm in (1,3):
            method_data=case_data[(case_data.algorithm==algorithm)&(case_data.r>0)]
            if method_data.empty:continue
            settings=[(1,1)] if algorithm==1 else list(method_data[method_data.dist!="none"][["M","m"]].drop_duplicates().itertuples(index=False,name=None))
            for M,m in settings:
                if algorithm==1:group=method_data
                else:group=method_data[((method_data.M==M)&((method_data.m==m)|(method_data.dist=="none")))|((method_data.M==1)&(method_data.dist=="none"))]
                for metric in (("mse_to_full",) if conditional_mode else ("mse_unconditional","mse_to_full")):
                    series=[]
                    for (method,dist),g in group.groupby(["method","dist"]):
                        series.append((label(method,dist),list(zip(g.r,g[metric]))))
                    if metric=="mse_unconditional" and len(full):
                        rvals=sorted(group.r.unique())
                        series.append(("Full",[(x,full[metric].iloc[0]) for x in rvals]))
                    name=f"case{case:02d}_alg{algorithm}_M{M}_m{m}_{metric}.svg"
                    if svg_plot(fig/name,series,f"{model} / {dgp}; algorithm {algorithm}; M={M}, m={m}",
                                "Expected selected rows / number of draws","log10("+metric+")",True,
                                footnote="Full-to-itself MSE is 0 (not drawn on log axis). Missing/failed cells are not imputed."):
                        made.append(name)
                if algorithm==3:
                    time_metric="mse_to_full" if conditional_mode else "mse_unconditional"
                    series=[(label(method,dist),list(zip(g.total_seconds_mean,g[time_metric]))) for (method,dist),g in group.groupby(["method","dist"])]
                    name=f"case{case:02d}_M{M}_m{m}_mse_vs_time.svg"
                    if svg_plot(fig/name,series,f"{model} / {dgp}; M={M}, m={m}",
                                "Total seconds (including inference)","log10("+time_metric+")",True,
                                footnote="Use dedicated serial timing runs for computational-efficiency claims."):
                        made.append(name)
    cp=root/"coverage.csv"
    if cp.exists() and cp.stat().st_size>4:
        c=pd.read_csv(cp)
        if len(c):
            # First coefficient in main figures; all three remain in CSV.
            c=c[c.parameter=="beta1"]
            for keys,g in c.groupby(["case","algorithm","m","M","target","interval_rule"]):
                case,alg,m,M,target,rule=keys
                series=[(label(method,dist),list(zip(t.r,t.coverage))) for (method,dist),t in g.groupby(["method","dist"])]
                name=f"case{case:02d}_alg{alg}_M{M}_m{m}_coverage_{target}_{rule}.svg"
                if svg_plot(fig/name,series,f"Coverage beta1; case {case}; M={M}, m={m}; {rule}",
                            "Expected selected rows / number of draws","Coverage",False,.95,
                            "Candidate first-order intervals; smoke coverage is only a pipeline check."):
                    made.append(name)
    links="".join(f'<li><a href="figures/{html.escape(name)}">{html.escape(name)}</a></li>' for name in made)
    page='<!doctype html><meta charset="utf-8"><title>Simulation figures</title><style>body{font:17px/1.7 sans-serif;max-width:1100px;margin:35px auto}li{margin:8px}</style><h1>模拟结果图表</h1><p>SVG为可缩放矢量图。完整数值见summary.csv、coverage.csv、time_summary.csv。原始失败见failures.csv；小规模检查不能用来判断覆盖率是否达到95%。</p><ul>'+links+'</ul>'
    (root/"查看图表.html").write_text(page,encoding="utf8")
    print("SVG figures:",len(made),flush=True)

if __name__=="__main__":plot(sys.argv[1])

