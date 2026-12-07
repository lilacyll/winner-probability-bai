"""Interval branch-and-bound with rigorous affine constraint relaxations.
All floating-point decisions use outward-rounded bounds; numerical multipliers
only select valid Lagrange lower bounds and cannot authorize by themselves.
"""
import numpy as np,math,heapq,time
from flint import arb,ctx
from wpbai_known.certificate import _validated_backend,_certified_leader_and_pinsker
from .validated_quadrature import CDF
from functools import lru_cache
@lru_cache(maxsize=1)
def backend():
 return CDF()
D=lambda x:np.nextafter(x,-np.inf)
U=lambda x:np.nextafter(x,np.inf)

def sum_down(v):
 out=np.zeros(v.shape[:-1])
 for i in range(v.shape[-1]):out=D(out+v[...,i])
 return out

def sum_up(v):
 out=np.zeros(v.shape[:-1])
 for i in range(v.shape[-1]):out=U(out+v[...,i])
 return out

def density_interval(lo,hi,cdf):
 mn=np.where((lo<=0)&(hi>=0),0,np.minimum(np.abs(lo),np.abs(hi)))
 mx=np.maximum(np.abs(lo),np.abs(hi))
 k=np.searchsorted(cdf.grid,0.)
 grid=cdf.grid[k:]; pl=cdf.phi_low[k:];ph=cdf.phi_high[k:]
 il=np.minimum(np.searchsorted(grid,mx,side='left'),len(grid)-1)
 iu=np.clip(np.searchsorted(grid,mn,side='right')-1,0,len(grid)-1)
 lower=np.where(mx>grid[-1],0.,pl[il])
 upper=ph[iu]
 # This covers a grid whose nominal zero is represented slightly above zero.
 upper=np.where(mn<=grid[0],float(np.nextafter(float((arb(1)/(2*arb.pi()).sqrt()).upper()),np.inf)),upper)
 return lower,upper

def prob_and_grad(lo,hi,sig,arm,cdf,q,bins,gradient=True):
 bins=len(cdf.ql)
 B,K=lo.shape;other=[a for a in range(K) if a!=arm]
 yl=D(lo[:,arm,None]+D(sig[arm]*cdf.ql[None,:]))
 yh=U(hi[:,arm,None]+U(sig[arm]*cdf.qh[None,:]))
 ul=D(D(yl[:,None,:]-hi[:,other,None])/sig[None,other,None])
 uh=U(U(yh[:,None,:]-lo[:,other,None])/sig[None,other,None])
 fl=cdf.interval(ul)[0];fh=cdf.interval(uh)[1]
 prodlo=np.ones((B,bins));prodhi=np.ones((B,bins))
 for a in range(K-1):prodlo=np.maximum(0,D(prodlo*fl[:,a]));prodhi=U(prodhi*fh[:,a])
 err=bins*bins*np.finfo(float).eps
 pl=np.maximum(0,D(D(D(prodlo*cdf.wl).sum(axis=1)-err)-cdf.error))
 ph=np.minimum(1,U(U(U(prodhi*cdf.wh).sum(axis=1)+err)+cdf.error))
 if not gradient:return pl,ph
 dl,dh=density_interval(ul,uh,cdf)
 il=[];ih=[]
 for a in range(K-1):
  l=dl[:,a].copy();h=dh[:,a].copy()
  for k in range(K-1):
   if k!=a:l=np.maximum(0,D(l*fl[:,k]));h=U(h*fh[:,k])
  il.append(np.maximum(0,D(D(D(D(l*cdf.wl).sum(axis=1)-err)/sig[other[a]])-cdf.error)))
  ih.append(U(U(U(U(h*cdf.wh).sum(axis=1)+err)/sig[other[a]])+cdf.error))
 il=np.array(il).T;ih=np.array(ih).T
 gl=np.zeros((B,K));gh=np.zeros((B,K))
 gl[:,other]=-ih;gh[:,other]=-il
 gl[:,arm]=sum_down(il);gh[:,arm]=sum_up(ih)
 return pl,ph,gl,gh

def gap_grad(lo,hi,sig,b,j,cdf,q,bins):
 pb=prob_and_grad(lo,hi,sig,b,cdf,q,bins)
 pj=prob_and_grad(lo,hi,sig,j,cdf,q,bins)
 return U(pj[1]-pb[0]),D(pj[2]-pb[3]),U(pj[3]-pb[2])

def gap_point_upper(points,sig,b,j,cdf,q,bins):
 pb=prob_and_grad(points,points,sig,b,cdf,q,bins,False)
 pj=prob_and_grad(points,points,sig,j,cdf,q,bins,False)
 return U(pj[1]-pb[0])

def objective_lower(n,mu,sig,lo,hi):
 dist=np.maximum(0,np.maximum(D(lo-mu),D(mu-hi)))
 w=D(n/U(2*U(sig*sig)))
 return np.maximum(0,sum_down(D(w*np.maximum(0,D(dist*dist)))))

def lagrange_lower(n,mu,sig,lo,hi,g0,gu,eta):
 # g(x) <= g0 + sum gu_i*(x_i-lo_i), x_i>=lo_i.
 # Replace eta*gu_i by an upper enclosure; Q uses downward weights.
 w=D(n/U(2*U(sig*sig)))
 a=U(eta[:,None]*gu)
 den=2*w
 shiftlo=D(a/den);shifthi=U(a/den)
 cl=D(mu+shiftlo);ch=U(mu+shifthi)
 dist=np.maximum(0,np.maximum(D(lo-ch),D(cl-hi)))
 term=D(w*np.maximum(0,D(dist*dist)))
 penalty=U(U(a*a)/(4*w))
 # upper enclosure of a*(mu-lo), including either sign of a.
 dl=D(mu-lo);dh=U(mu-lo)
 linear=U(np.where(a>=0,a*dh,a*dl))
 components=D(D(term-penalty)-linear)
 return D(sum_down(components)-U(eta*g0))

def node_bounds(n,mu,sig,lo,hi,b,j,beta,cdf,q,bins):
 lower=objective_lower(n,mu,sig,lo,hi)
 active=np.flatnonzero(lower<beta)
 if not len(active):return lower
 l=lo[active];h=hi[active]
 gap,gl,gh=gap_grad(l,h,sig,b,j,cdf,q,bins)
 lower[active[gap<0]]=beta
 survivors=active[gap>=0]
 if not len(survivors):return lower
 gu=gh[gap>=0];l=lo[survivors];h=hi[survivors]
 g0=gap_point_upper(l,sig,b,j,cdf,q,bins)
 nominal=g0+np.sum(gu*(mu-l),axis=1)
 denom=np.sum(gu*gu*sig*sig/n,axis=1)
 eta=np.maximum(0,-nominal/np.maximum(denom,1e-300))
 # Multipliers are arbitrary nonnegative finite binary64 constants.
 for factor in (.5,1.,2.):
  ll=lagrange_lower(n,mu,sig,l,h,g0,gu,eta*factor)
  lower[survivors]=np.maximum(lower[survivors],ll)
 return lower

def challenger(n,mu,sig,b,j,beta,cap=800000,bins=256,batch=16,mesh=1e-6):
 cdf=backend();q=None
 rad=np.array([U(float((2*arb(beta)*arb(float(s))**2/int(nn)).sqrt().upper())) for nn,s in zip(n,sig)])
 lo=np.maximum(-1,D(mu-rad));hi=np.minimum(1,U(mu+rad))
 heap=[];terminal=math.inf;counter=0;serial=0
 def add(l,h):
  nonlocal counter,serial
  lbs=node_bounds(n,mu,sig,l,h,b,j,beta,cdf,q,bins);counter+=len(l)
  for k,lb in enumerate(lbs):
   if lb<beta:
    heapq.heappush(heap,(float(lb),serial,l[k].copy(),h[k].copy()));serial+=1
 add(lo[None,:],hi[None,:])
 while heap and counter+2<=cap:
  nodes=[heapq.heappop(heap) for _ in range(min(batch,len(heap),(cap-counter)//2))]
  low=[];high=[]
  for lb,_,l,h in nodes:
   if max(h-l)<=mesh:terminal=min(terminal,lb);continue
   arm=int(np.argmax(np.sqrt(n)*(h-l)/sig));mid=l[arm]+(h[arm]-l[arm])/2
   lh=h.copy();lh[arm]=mid;rl=l.copy();rl[arm]=mid
   low.extend([l,rl]);high.extend([lh,h])
  if low:add(np.array(low),np.array(high))
 lower=min(beta,terminal,heap[0][0] if heap else math.inf)
 return dict(lower=lower,certified=lower>=beta,boxes=counter,active=len(heap),bins=bins)

def certify(n,mu,sig,beta,cap=800000,bins=256):
 n=np.asarray(n,dtype=float);mu=np.asarray(mu,dtype=float);sig=np.asarray(sig,dtype=float)
 cdf=backend();q=None
 pl=[];ph=[]
 for a in range(len(n)):
  l,h=prob_and_grad(mu[None,:],mu[None,:],sig,a,cdf,q,bins,False);pl.append(l[0]);ph.append(h[0])
 b=int(np.argmax(pl));point={'certified':pl[b]>max(ph[a] for a in range(len(n)) if a!=b),'leader':b}
 if not point['certified']:return dict(certified=False,lower=0.,leader=point['leader'],boxes=0,status='leader_unresolved')
 b=point['leader'];results=[]
 for j in range(len(n)):
  if j==b:continue
  if sig[b]==sig[j] and mu[b]>mu[j]:
   v=(arb(float(mu[b]))-arb(float(mu[j])))**2/(2*(arb(float(sig[b]))**2/int(n[b])+arb(float(sig[j]))**2/int(n[j])))
   lb=max(0.,float(D(float(v.lower()))))
   if lb>=beta:
    results.append(dict(challenger=j,lower=lb,boxes=0,method='equal_sigma_ordering'));continue
  r=challenger(n,mu,sig,b,j,beta,cap,bins);r['challenger']=j;results.append(r)
  if not r['certified']:return dict(certified=False,lower=0.,leader=b,boxes=sum(x['boxes'] for x in results),status='unresolved',challengers=results)
 return dict(certified=True,lower=beta,leader=b,boxes=sum(x['boxes'] for x in results),status='certified',challengers=results)
