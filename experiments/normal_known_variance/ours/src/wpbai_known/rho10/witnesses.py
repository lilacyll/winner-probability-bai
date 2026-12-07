import numpy as np,math
from scipy.special import ndtr
from scipy.optimize import minimize
from .interval_bnb import backend,prob_and_grad,U,sum_up
SIG=np.array([.2,.8,.2,.2,.2])

def probabilities(mu):
 c=backend();lo=[];hi=[]
 for a in range(5):
  l,h=prob_and_grad(mu[None,:],mu[None,:],SIG,a,c,None,256,False);lo.append(l[0]);hi.append(h[0])
 b=int(np.argmax(lo))
 return b,np.array(lo),np.array(hi),bool(lo[b]>max(hi[k] for k in range(5) if k!=b))

def numeric_pg(mu,arm):
 c=backend();z=(c.ql+c.qh)/2;w=(c.wl+c.wh)/2;others=[k for k in range(5) if k!=arm]
 u=(mu[arm]+SIG[arm]*z[None,:]-mu[others,None])/SIG[others,None]
 f=ndtr(u);prod=np.prod(f,axis=0);p=np.dot(w,prod)
 integrals=[]
 for k in range(4):
  integrals.append(np.dot(w,np.exp(-u[k]*u[k]/2)/math.sqrt(2*math.pi)*np.prod(np.delete(f,k,axis=0),axis=0))/SIG[others[k]])
 grad=np.zeros(5);grad[others]=-np.array(integrals);grad[arm]=sum(integrals)
 return p,grad

def propose_pair(n,mu):
 b,pl,ph,sep=probabilities(mu)
 w=n/SIG**2;scale=float(sum(n));candidates=[]
 # All challengers are searched numerically; only validated witnesses or B&B
 # are used in the final decision.
 for j in range(5):
  if j==b:continue
  if SIG[j]==SIG[b]:
   x=mu.copy();mid=(n[b]*mu[b]+n[j]*mu[j])/(n[b]+n[j]);x[b]=mid;x[j]=mid
   candidates.append((float(np.sum(w*(x-mu)**2)/2),j,x));continue
  def gj(x):
   pj,dj=numeric_pg(x,j);pb,db=numeric_pg(x,b);return pj-pb,dj-db
  result=minimize(lambda x:np.sum(w*(x-mu)**2)/(2*scale),mu.copy(),jac=lambda x:w*(x-mu)/scale,
      constraints=[{'type':'ineq','fun':lambda x:gj(x)[0],'jac':lambda x:gj(x)[1]}],
      bounds=[(-1,1)]*5,method='SLSQP',options={'maxiter':150,'ftol':1e-13})
  x=np.clip(result.x,-1,1);candidates.append((float(np.sum(w*(x-mu)**2)/2),j,x))
 val,j,x=min(candidates,key=lambda r:r[0]);points=[]
 # A pair with different rigorously certified winners proves an upper bound
 # on Z_b for EVERY possible empirical recommendation b.
 for eps in (1e-10,3e-10,1e-9,3e-9,1e-8,3e-8,1e-7,1e-6,1e-5,1e-4,.001,.01,.1):
  trial=[]
  for sign in (-1,1):
   y=x.copy();y[j]=np.clip(y[j]+sign*eps,-1,1)
   winner,l,h,valid=probabilities(y)
   if valid:trial.append({'mu':y.tolist(),'winner':winner,'p_lower':l.tolist(),'p_upper':h.tolist()})
  if len(trial)==2 and trial[0]['winner']!=trial[1]['winner']:points=trial;break
 if not points:
  for arm in (b,j):
   y=np.full(5,-1.);y[arm]=1.;winner,l,h,valid=probabilities(y);assert valid
   points.append({'mu':y.tolist(),'winner':winner,'p_lower':l.tolist(),'p_upper':h.tolist()})
 return val,b,points

def objective_upper_all(n,mu,point):
 diff=mu-np.array(point)[None,:]
 dist=np.maximum(np.abs(np.nextafter(diff,-np.inf)),np.abs(np.nextafter(diff,np.inf)))
 den=np.nextafter(2*np.nextafter(SIG*SIG,-np.inf),-np.inf)
 return sum_up(U(n*U(U(dist*dist)/den)))
