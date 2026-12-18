"""IID convex-loss simulation. No work is run on import."""
import os
for _key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_key]="1"
import math,time
import numpy as np
try:
    from scipy.special import expit,log_ndtr,ndtr
    SPECIAL_BACKEND="scipy"
except ImportError:
    SPECIAL_BACKEND="stdlib_validation_fallback"
    def expit(x):
        return np.exp(-np.logaddexp(0.,-np.asarray(x)))
    def log_ndtr(x):
        x=np.asarray(x,dtype=float)
        def one(v):
            if v>=-35:
                return math.log(.5*math.erfc(-v/math.sqrt(2)))
            t=-v;u=1/(t*t)
            series=1-u+3*u*u-15*u**3+105*u**4-945*u**5+10395*u**6
            return -.5*t*t-math.log(t)-.5*math.log(2*math.pi)+math.log(series)
        return np.fromiter((one(float(v)) for v in x.flat),float,count=x.size).reshape(x.shape)
    def ndtr(x):
        x=np.asarray(x,dtype=float)
        return np.fromiter((.5*math.erfc(-float(v)/math.sqrt(2)) for v in x.flat),float,count=x.size).reshape(x.shape)

DISTS=("gamma","beta","geom")
MODELS=("linear","logit","probit")
DGPS=("normal0","normal1","t3","t5")
CASES={1+4*j+k:(model,dgp) for j,model in enumerate(MODELS) for k,dgp in enumerate(DGPS)}
Z975=1.959963984540054

class FitError(RuntimeError):
    pass

def rng(seed,*keys):
    return np.random.default_rng(np.random.SeedSequence([int(seed)]+[int(k) for k in keys]))

def generate(case,n,rep,seed):
    model,dgp=CASES[case]
    gen=rng(seed,case,rep,101)
    p=3
    sigma=.5**np.abs(np.arange(p)[:,None]-np.arange(p)[None,:])
    X=gen.standard_normal((n,p))@np.linalg.cholesky(sigma).T
    if dgp=="normal1":X+=1.
    elif dgp in ("t3","t5"):
        df=int(dgp[1:])
        X/=np.sqrt(gen.chisquare(df,n)/df)[:,None]
    truth=np.ones(p)
    eta=X@truth
    if model=="linear":y=eta+gen.standard_normal(n)
    else:
        prob=expit(eta) if model=="logit" else ndtr(eta)
        y=gen.binomial(1,prob).astype(float)
    return X,y,truth

def derivatives(X,y,beta,model):
    """Returns per-observation loss, gradient, Hessian scalar multiplier."""
    eta=X@beta
    if model=="linear":
        residual=eta-y
        return .5*residual**2,X*residual[:,None],np.ones(len(y))
    if model=="logit":
        loss=np.logaddexp(0.,eta)-y*eta
        prob=expit(eta)
        curvature=np.exp(-np.logaddexp(0.,eta)-np.logaddexp(0.,-eta))
        return loss,X*(prob-y)[:,None],curvature
    sign=2*y-1;z=sign*eta
    logs=log_ndtr(z)
    mills=np.exp(-.5*z*z-.5*np.log(2*np.pi)-logs)
    curvature=mills*(mills+z)
    tail=z < -35
    if np.any(tail):
        t=-z[tail];u=1/(t*t)
        mills[tail]=t+1/t-2/t**3+10/t**5-74/t**7
        curvature[tail]=1-u+6*u*u-50*u**3
    if not np.isfinite(curvature).all() or np.any(curvature<0):
        raise FitError("invalid probit curvature")
    return -logs,-X*(sign*mills)[:,None],curvature

def spd_inverse(matrix,label="matrix",relative_tol=1e-12):
    matrix=(matrix+matrix.T)/2
    if not np.isfinite(matrix).all():raise FitError(label+": nonfinite")
    vals=np.linalg.eigvalsh(matrix)
    if vals[-1]<=0 or vals[0]<=relative_tol*vals[-1]:
        raise FitError(label+": singular or ill-conditioned")
    return np.linalg.solve(matrix,np.eye(len(matrix)))

def fit(X,y,weights,model,start=None,penalty=0.,maxiter=100,tol=1e-8):
    """All formal fits unpenalized; no separation retries or hidden clipping."""
    weights=np.asarray(weights,dtype=float)
    keep=weights>0
    X=X[keep];y=y[keep];weights=weights[keep]
    p=X.shape[1]
    if len(y)<=p:raise FitError("too few positive-weight observations")
    if not np.isfinite(weights).all() or weights.sum()<=0:raise FitError("invalid weights")
    w=weights/weights.sum()
    if penalty==0:
        spd_inverse((X.T*w)@X,"design")
        if model!="linear" and (np.all(y==0) or np.all(y==1)):
            raise FitError("binary sample contains one response class")
    beta=np.zeros(p) if start is None else np.asarray(start,dtype=float).copy()
    if model=="linear":
        H=(X.T*w)@X+penalty*np.eye(p)
        beta=np.linalg.solve(H,X.T@(w*y))
        if not np.isfinite(beta).all():raise FitError("nonfinite linear estimate")
        return beta,1
    for iteration in range(maxiter):
        loss,gradient,curvature=derivatives(X,y,beta,model)
        grad=w@gradient+penalty*beta
        H=(X.T*(w*curvature))@X+penalty*np.eye(p)
        if np.max(np.abs(grad))<=tol:
            spd_inverse(H,"final Hessian")
            if np.max(np.abs(beta))>100:raise FitError("coefficient magnitude suggests separation")
            return beta,iteration+1
        step=spd_inverse(H,"Newton Hessian")@grad
        objective=float(w@loss+.5*penalty*(beta@beta))
        direction=float(grad@step)
        accepted=False
        for j in range(35):
            rate=.5**j
            trial=beta-rate*step
            trial_loss,_,_=derivatives(X,y,trial,model)
            target=float(w@trial_loss+.5*penalty*(trial@trial))
            if np.isfinite(target) and target<=objective-1e-4*rate*direction+1e-14:
                accepted=True;beta=trial;break
        if not accepted:raise FitError("Newton line search failed")
        if np.max(np.abs(beta))>100:raise FitError("coefficient magnitude suggests separation")
    raise FitError("Newton maximum iterations reached")

def setup_pilot(X,y,model,n0,gen):
    n=len(y);n0=min(int(n0),n)
    begin=time.perf_counter()
    ix=gen.choice(n,n0,replace=False)
    penalty=1/n0
    beta,it=fit(X[ix],y[ix],np.ones(n0),model,penalty=penalty)
    _,_,c=derivatives(X[ix],y[ix],beta,model)
    H=(X[ix].T*c)@X[ix]/n0+penalty*np.eye(X.shape[1])
    inv=spd_inverse(H,"pilot Hessian")
    pilot_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    _,g,_=derivatives(X,y,beta,model)
    gradient_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    h=g@inv.T
    a=np.einsum("ij,ij->i",h,h)
    influence_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    g_norm=np.linalg.norm(g,axis=1)
    gradient_norm_seconds=time.perf_counter()-begin
    return dict(beta=beta,a=a,g_norm=g_norm,gradient_norm_seconds=gradient_norm_seconds,
                pilot_n=n0,penalty=penalty,iterations=it,
                pilot_seconds=pilot_seconds,gradient_seconds=gradient_seconds,
                influence_seconds=influence_seconds)

def protected_design(a,r,kappa=.5):
    """Exact minimization over allowed integer s, ties choose smaller s."""
    n=len(a);r=int(r);a=np.asarray(a,dtype=float)
    if not 0<r<n:raise ValueError("r must lie strictly between 0 and n")
    if np.any(a<0) or not np.isfinite(a).all():raise FitError("invalid influence scores")
    cap=min(int(math.floor(kappa*r)),r-1,n-1)
    if cap:
        top=np.argpartition(-a,cap-1)[:cap]
        # Stable tie rule by original observation index.
        boundary=np.min(a[top])
        larger=np.flatnonzero(a>boundary)
        equal=np.flatnonzero(a==boundary)[:cap-len(larger)]
        top=np.concatenate([larger,equal])
        top=top[np.lexsort((top,-a[top]))]
    else:top=np.array([],dtype=int)
    pref=np.r_[0.,np.cumsum(a[top])]
    s=np.arange(cap+1)
    tail=np.maximum(a.sum()-pref,0.)
    values=pref+(n-s)/(r-s)*tail
    chosen=int(np.argmin(values))
    protected=top[:chosen]
    pi=np.full(n,(r-chosen)/(n-chosen))
    pi[protected]=1.
    assert abs(pi.sum()-r)<=1e-8
    return pi,chosen,float(values[chosen]),float(values[0])

def optimal_probabilities(scores):
    scores=np.asarray(scores,dtype=float)
    if not np.isfinite(scores).all() or np.any(scores<0):raise FitError("invalid optimal scores")
    if scores.sum()==0:return np.full(len(scores),1/len(scores))
    # Explicit numerical floor. Never silently eliminate an observation.
    p=np.maximum(scores/scores.sum(),1e-12/len(scores))
    return p/p.sum()

def optimal_poisson_probabilities(scores,r):
    """Capped square-root allocation for a fixed expected Poisson sample budget.

    A scores are ||H^-1 g||; L scores are ||g||. The relative score floor
    (1e-12 of the largest score) is explicit numerical stabilization.
    """
    scores=np.asarray(scores,dtype=float)
    n=len(scores)
    if not 0<r<n:raise ValueError("Poisson budget must be between 0 and n")
    if np.any(scores<0) or not np.isfinite(scores).all():raise FitError("invalid Poisson scores")
    maximum=scores.max()
    if maximum==0:return np.full(n,r/n)
    w=np.maximum(scores/maximum,1e-12)
    ordered=np.sort(w)[::-1]
    tail=np.cumsum(ordered[::-1])[::-1]
    k=np.arange(min(int(np.ceil(r)),n))
    multipliers=(r-k)/tail[k]
    feasible=multipliers*ordered[k]<=1.+1e-14
    if not feasible.any():raise FitError("Poisson allocation failed")
    count=int(k[np.flatnonzero(feasible)[0]])
    pi=np.minimum(1.,multipliers[count]*w)
    if np.any(pi<=0) or not np.isclose(pi.sum(),r,rtol=1e-12,atol=1e-9):
        raise FitError("Poisson allocation budget mismatch")
    return pi


def stochastic_weights(gen,pi,dist):
    if dist=="gamma":return gen.gamma(1/pi,1.)
    if dist=="beta":return gen.uniform(0.,2.,len(pi))/pi
    return gen.geometric(pi).astype(float)

def make_psd(matrix,label):
    matrix=(matrix+matrix.T)/2
    if not np.isfinite(matrix).all():raise FitError(label+": nonfinite")
    vals=np.linalg.eigvalsh(matrix)
    if vals[0]<-1e-10*max(1.,abs(vals[-1])):raise FitError(label+": not positive semidefinite")
    return matrix

def subset_influence(X,y,beta,model,calibration,n):
    _,g,c=derivatives(X,y,beta,model)
    A=(X.T*(calibration*c))@X/n
    return g@spd_inverse(A,"variance Hessian").T

def perturb_outer(X,y,model,pi,dist,ms,subset_rng,weight_rngs,start=None):
    n=len(y);p=X.shape[1];ms=sorted(set(ms))
    begin=time.perf_counter()
    selected=subset_rng.random(n)<pi
    ix=np.flatnonzero(selected);q=pi[ix];Xs=X[ix];ys=y[ix]
    timings=dict(sampling_seconds=time.perf_counter()-begin,weight_seconds=0.,fit_seconds=0.,variance_seconds=0.)
    covariance_sample_seconds=0.
    def timed(key,func):
        begin=time.perf_counter()
        try:return func()
        finally:timings[key]+=time.perf_counter()-begin
    points=[];saved={};error="";beta_point=None;first_point=None;iterations=0
    for k in range(max(ms)):
        try:
            w=timed("weight_seconds",lambda:stochastic_weights(weight_rngs(k),q,dist))
            beta,it=timed("fit_seconds",lambda:fit(Xs,ys,w,model,start=start if k==0 else beta_point))
            iterations+=it;points.append(beta)
            if k==0:
                beta_point=beta.copy()
                first_point=dict(status="ok",beta=beta_point.tolist(),actual_n=len(ix),
                    iterations=it,inner_fits=1,completed_fits=1,first_fit_seconds=timings["fit_seconds"],
                    first_weight_seconds=timings["weight_seconds"],**timings)
            if k+1 in ms:
                if k+1>1:
                    def covariance():
                        nonlocal covariance_sample_seconds
                        cov_begin=time.perf_counter()
                        S=np.cov(np.array(points),rowvar=False,ddof=1)
                        covariance_sample_seconds+=time.perf_counter()-cov_begin
                        h=subset_influence(Xs,ys,beta_point,model,1/q,n)
                        D=make_psd(S+np.einsum("i,ij,ik->jk",(1-q)/(q*q),h,h)/n**2,"conditional variance")
                        F=make_psd(np.einsum("i,ij,ik->jk",1/q,h,h)/n**2,"full variance component")
                        return D,F,make_psd(D+F,"unconditional variance"),S
                    D,F,T,S=timed("variance_seconds",covariance)
                snap=dict(status="ok",beta=beta_point.tolist(),actual_n=len(ix),iterations=iterations,
                          inner_fits=k+1,completed_fits=k+1,
                          first_fit_seconds=first_point["first_fit_seconds"],
                          first_weight_seconds=first_point["first_weight_seconds"],**timings)
                if k+1>1:snap.update(D=D.tolist(),F=F.tolist(),T=T.tolist(),S=S.tolist(),
                                           covariance_sample_seconds=covariance_sample_seconds)
                saved[str(k+1)]=snap
        except (FitError,np.linalg.LinAlgError,ValueError,FloatingPointError) as exc:
            error=f"{type(exc).__name__}: {exc}"
            break
    for m in ms:
        if str(m) not in saved:
            saved[str(m)]=dict(status="failed",error=error or "missing perturbations",
                              actual_n=len(ix),completed_fits=len(points),inner_fits=len(points),**timings)
    return dict(snapshots=saved,actual_n=len(ix),point=first_point)

def single_sample(X,y,model,r,kind,gen,start=None,prob=None):
    n=len(y);begin=time.perf_counter()
    if kind=="WOR":
        ix=gen.choice(n,r,replace=False);counts=np.ones(r);q=np.full(r,r/n)
        w=1/q
    elif kind in ("BERN","POISSON"):
        pi=np.full(n,r/n) if kind=="BERN" else np.asarray(prob,dtype=float)
        if pi.shape!=(n,) or np.any(pi<=0) or np.any(pi>1) or not np.isclose(pi.sum(),r):
            raise FitError("invalid inclusion probabilities")
        ix=np.flatnonzero(gen.random(n)<pi);counts=np.ones(len(ix));q=pi[ix]
        w=1/q
    else:
        pvec=np.full(n,1/n) if prob is None else prob
        draws=gen.choice(n,r,replace=True,p=pvec)
        ix,counts=np.unique(draws,return_counts=True);q=pvec[ix]
        w=counts/(r*q)
    sampling_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    beta,it=fit(X[ix],y[ix],w,model,start=start)
    fit_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    h=subset_influence(X[ix],y[ix],beta,model,w,n)
    F=np.einsum("i,ij,ik->jk",w,h,h)/n**2
    if kind=="WOR":
        D=(1-r/n)*(h.T@h)/(r*(r-1))
    elif kind in ("BERN","POISSON"):
        D=np.einsum("i,ij,ik->jk",(1-q)/(q*q),h,h)/n**2
    else:
        D=np.einsum("i,ij,ik->jk",counts/(q*q),h,h)/(n*n*r*(r-1))
    variance_seconds=time.perf_counter()-begin
    return dict(status="ok",beta=beta.tolist(),D=make_psd(D,"D").tolist(),
                F=make_psd(F,"F").tolist(),T=make_psd(D+F,"T").tolist(),
                actual_n=len(ix),draw_count=len(ix) if kind in ("BERN","POISSON") else r,iterations=it,
                sampling_seconds=sampling_seconds,fit_seconds=fit_seconds,variance_seconds=variance_seconds,
                weight_seconds=0.,first_draw_seconds=sampling_seconds+fit_seconds)

def combine(outers,weighted=True):
    if not outers or any(z["status"]!="ok" for z in outers):raise FitError("one or more outer fits failed")
    betas=np.array([z["beta"] for z in outers]);p=betas.shape[1];M=len(outers)
    if weighted:
        source="S" if weighted=="paper_original" else "T"
        inverses=[spd_inverse(np.array(z[source]),"outer covariance") for z in outers]
        sum_inv=spd_inverse(sum(inverses),"sum precision")
        E=[sum_inv@a for a in inverses]
    else:E=[np.eye(p)/M for _ in outers]
    beta=sum(e@b for e,b in zip(E,betas))
    D=sum(e@np.array(z["D"])@e.T for e,z in zip(E,outers))
    F=sum(np.array(z["F"]) for z in outers)/M
    return beta,make_psd(D,"combined D"),make_psd(D+F,"combined T"),E
