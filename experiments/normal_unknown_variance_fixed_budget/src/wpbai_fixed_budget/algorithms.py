from __future__ import annotations
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import t as student, chi2
from scipy.integrate import quad
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
from .config import load_config

CONFIG = load_config()
MU = np.array(CONFIG["instance"]["mu"])
SIG = np.array(CONFIG["instance"]["sigma"])
MB = tuple(CONFIG["model"]["mu_bounds"])
SB = tuple(CONFIG["model"]["sigma_bounds"])
OW = np.array(CONFIG["oracle"]["weights"])
# DELTA is solely LUCB-P's sampling-CI error budget, not a stopping risk.
DELTA = CONFIG["sampling_ci_error_budget"]
GLX, GLW = leggauss(16)
CI_Z = ndtri(np.arange(1, 513) / 513.)
CI_QUANTILES = {}


def probability(mu,sigma,grad=False,order=16):
    xg,wg=(GLX,GLW) if order==16 else leggauss(order)
    knots=np.unique((np.asarray(mu)[:,None]+np.asarray(sigma)[:,None]*np.array([-10,-6,-3,-1,0,1,3,6,10])).ravel())
    mid=(knots[:-1]+knots[1:])/2; half=np.diff(knots)/2
    x=(mid[:,None]+half[:,None]*xg).ravel(); w=(half[:,None]*wg).ravel()
    z=(x[:,None]-mu)/sigma; f=np.exp(-z*z/2)/(np.sqrt(2*np.pi)*sigma); F=ndtr(z)
    k=len(mu); p=np.zeros(k); gm=np.zeros((k,k)); gs=np.zeros((k,k))
    for i in range(k):
        other=[j for j in range(k) if j!=i]; density=f[:,i]*np.prod(F[:,other],axis=1); p[i]=w@density
        if grad:
            gm[i,i]=w@(density*z[:,i]/sigma[i]); gs[i,i]=w@(density*(z[:,i]**2-1)/sigma[i])
            for j in other:
                cross=f[:,i]*f[:,j]*np.prod(F[:,[h for h in other if h!=j]],axis=1)
                gm[i,j]=-w@cross; gs[i,j]=-w@(cross*z[:,j])
    return (p,gm,gs) if grad else p


def reference_probability(mu,sigma):
    return np.array([quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)*np.prod(ndtr((mu[i]+sigma[i]*z-np.delete(mu,i))/np.delete(sigma,i))),-12,12,epsabs=2e-12,epsrel=2e-12,limit=350)[0] for i in range(len(mu))])


def confidence(n,sums,squares,delta=DELTA):
    # For n>=2 each of two per-arm intervals has alpha=delta/(2*K*n*(n-1)).
    # Union over n and arms covers adaptive sampling. Quantile-envelope Riemann
    # sums bound WP without using plug-in assumptions; 513 equal u bins.
    k=len(n); lo=np.zeros(k); hi=np.ones(k)
    ml=np.full(k,MB[0]); mh=np.full(k,MB[1]); sl=np.full(k,SB[0]); sh=np.full(k,SB[1])
    for i in range(k):
        ni=int(n[i])
        if ni<2: continue
        cachekey=(ni,delta)
        if cachekey not in CI_QUANTILES:
            alpha=delta/(2*k*ni*(ni-1)); df=ni-1
            CI_QUANTILES[cachekey]=(student.isf(alpha/2,df),chi2.ppf(alpha/2,df),chi2.isf(alpha/2,df))
        tq,cl,ch=CI_QUANTILES[cachekey]; mean=sums[i]/ni
        ss=max(0.,squares[i]-sums[i]**2/ni); s=np.sqrt(ss/(ni-1)); rad=tq*s/np.sqrt(ni)
        ml[i]=max(MB[0],mean-rad); mh[i]=min(MB[1],mean+rad)
        sl[i]=max(SB[0],np.sqrt(ss/ch)); sh[i]=min(SB[1],np.sqrt(ss/cl))
    bad=(ml>mh)|(sl>sh); ml[bad]=MB[0]; mh[bad]=MB[1]; sl[bad]=SB[0]; sh[bad]=SB[1]
    for i in range(k):
        qlo=ml[i]+np.where(CI_Z>=0,sl[i],sh[i])*CI_Z
        qhi=mh[i]+np.where(CI_Z>=0,sh[i],sl[i])*CI_Z
        lower=np.ones(len(CI_Z)); upper=lower.copy()
        for j in range(k):
            if j==i: continue
            zl=qlo-mh[j]; zh=qhi-ml[j]
            lower*=np.clip(ndtr(zl/np.where(zl>=0,sh[j],sl[j]))-2e-14,0,1)
            upper*=np.clip(ndtr(zh/np.where(zh>=0,sl[j],sh[j]))+2e-14,0,1)
        lo[i]=max(0.,lower.sum()/513.-1e-12); hi[i]=min(1.,(upper.sum()+1)/513.+1e-12)
    return lo,hi,ml,mh,sl,sh


def convex_allocation(gaps,q):
    # Equivalent convex epigraph: minimize max_m sum_k (q_km/gap_m^2)/w_k.
    c=q/np.maximum(gaps[None,:]**2,1e-20)
    scale=max(float(np.sum(c)),1e-20); c=c/scale
    init=np.sqrt(np.sum(c,axis=1)); init=np.maximum(init,1e-8); init/=init.sum()
    u=float(np.max(np.sum(c/init[:,None],axis=0)))
    def con(v): return v[-1]-np.sum(c/np.maximum(v[:-1,None],1e-15),axis=0)
    def jac(v): return np.c_[(c/np.maximum(v[:-1,None],1e-15)**2).T,np.ones(c.shape[1])]
    res=minimize(lambda v:v[-1],np.r_[init,u],jac=lambda v:np.r_[np.zeros(5),1.],method='SLSQP',bounds=[(1e-10,1.)]*5+[(0,None)],constraints=[{'type':'eq','fun':lambda v:v[:-1].sum()-1.,'jac':lambda v:np.r_[np.ones(5),0.]},{'type':'ineq','fun':con,'jac':jac}],options={'ftol':1e-10,'maxiter':100})
    w=np.maximum(res.x[:5],0); w/=w.sum()
    rate=1/(2*float(np.max(np.sum(q/np.maximum(gaps[None,:]**2,1e-20)/np.maximum(w[:,None],1e-15),axis=0))))
    return dict(w=w,rate=rate,success=bool(res.success),message=str(res.message))


def fisher_target(mu,sigma):
    p,gm,gs=probability(mu,sigma,True); a=int(p.argmax()); cs=[i for i in range(5) if i!=a]
    gaps=p[a]-p[cs]; dm=(gm[a]-gm[cs]).T; ds=(gs[a]-gs[cs]).T
    q=sigma[:,None]**2*(dm**2+ds**2/2)
    opt=convex_allocation(gaps,q)
    return dict(w_raw=opt['w'],w=opt['w'],rate=opt['rate'],success=opt['success'],message=opt['message'],leader=a,geometry_id='full_local_fisher_analytic_GL16',min_weight=0.,forced_mass=0.)


def posterior_draw(n,sums,squares,rng):
    k0=.01; m0=0.; a0=2.; b0=.5
    kn=k0+n; means=sums/np.maximum(n,1); mn=(k0*m0+sums)/kn
    an=a0+n/2; bn=b0+.5*(squares-n*means**2)+k0*n*(means-m0)**2/(2*kn)
    mu=np.zeros(5); sigma=np.ones(5); good=np.zeros(5,dtype=bool)
    for _ in range(100000):
        ids=np.flatnonzero(~good)
        if not len(ids): return mu,sigma
        v=bn[ids]/rng.gamma(an[ids]); mm=rng.normal(mn[ids],np.sqrt(v/kn[ids])); ss=np.sqrt(v)
        ok=(mm>=MB[0])&(mm<=MB[1])&(ss>=SB[0])&(ss<=SB[1]); yes=ids[ok]
        mu[yes]=mm[ok]; sigma[yes]=ss[ok]; good[yes]=True
    raise RuntimeError('Truncated posterior sampling exhausted')
