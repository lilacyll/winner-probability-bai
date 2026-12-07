"""Validated Gaussian CDF Taylor table and composite Gauss-Legendre rule.
GL roots are isolated by Arb polynomial signs; coefficients and weights have
outward enclosures. Analytic Cauchy remainder bounds enclose integration error.
"""
from pathlib import Path
import math,numpy as np
from flint import arb,ctx
from scipy.special import roots_legendre
from wpbai_known.certificate import _validated_backend
D=lambda x:np.nextafter(x,-np.inf)
U=lambda x:np.nextafter(x,np.inf)
ctx.prec=192
CACHE=Path(__file__).with_name('validated_quadrature.npz')

def legendre(p,x):
 a=arb(1);b=x
 for k in range(1,p):a,b=b,((2*k+1)*x*b-k*a)/(k+1)
 return b,a

def make_table():
 grid=np.linspace(-10,10,2001);cl=[];ch=[]
 for x in grid:
  a=arb(float(x));phi=(-a*a/2).exp()/(2*arb.pi()).sqrt()
  coef=[(1+(a/arb(2).sqrt()).erf())/2];he0=arb(1);he1=a
  for k in range(1,9):
   if k==1:he=he0
   elif k==2:he=he1
   else:he0,he1=he1,a*he1-(k-2)*he0;he=he1
   coef.append(((-1)**(k-1))*he*phi/math.factorial(k))
  cl.append([float(D(float(v.lower()))) for v in coef]);ch.append([float(U(float(v.upper()))) for v in coef])
 p=12;roots,_=roots_legendre(p);nodes=[];weights=[]
 for x in roots:
  lo=float(x-1e-10);hi=float(x+1e-10)
  flo=legendre(p,arb(lo))[0];fhi=legendre(p,arb(hi))[0]
  assert (flo>0 and fhi<0) or (flo<0 and fhi>0)
  positive=flo>0
  for _ in range(100):
   mid=(lo+hi)/2
   if mid==lo or mid==hi:break
   fm=legendre(p,arb(mid))[0]
   if fm>0:
    if positive:lo=mid
    else:hi=mid
   elif fm<0:
    if positive:hi=mid
    else:lo=mid
   else:break
  xball=arb(lo,hi-lo)
  pp,pm=legendre(p,xball);der=p*(xball*pp-pm)/(xball*xball-1)
  w=2/((1-xball*xball)*der*der)
  nodes.append(xball);weights.append(w)
 ql=[];qh=[];wl=[];wh=[]
 for left in np.arange(-10,10,.25):
  midpoint=arb(float(left+.125))
  for x,w in zip(nodes,weights):
   q=midpoint+arb(.125)*x
   v=arb(.125)*w*(-q*q/2).exp()/(2*arb.pi()).sqrt()
   ql.append(D(float(q.lower())));qh.append(U(float(q.upper())))
   wl.append(D(float(v.lower())));wh.append(U(float(v.upper())))
 # |f|<=100 on complex disks of radius 1/4 for probabilities and each
 # derivative integrand (sigma>=.2, sigma ratios<=4). Composite GL remainder:
 error=arb(20)*100*(arb(math.factorial(p))**4)/((2*p+1)*arb(math.factorial(2*p))**2)
 tail=2*(-arb(100)/2).exp()/(10*(2*arb.pi()).sqrt())
 err=float(U(float((error+20*tail).upper())))
 np.savez(CACHE,grid=grid,cl=cl,ch=ch,ql=ql,qh=qh,wl=wl,wh=wh,error=err)
 return err

class CDF:
 def __init__(self):
  if not CACHE.exists():make_table()
  z=np.load(CACHE);self.x0=z['grid'];self.cl=z['cl'];self.ch=z['ch'];self.ql=z['ql'];self.qh=z['qh'];self.wl=z['wl'];self.wh=z['wh'];self.error=float(z['error'])
  old,_=_validated_backend(256);self.grid=old.grid;self.phi_low=old.phi_low;self.phi_high=old.phi_high
 def interval(self,x):
  x=np.asarray(x);v=np.clip(x,-10,10)
  ix=np.clip(np.rint((v+10)*100).astype(int),0,2000)
  hl=D(v-self.x0[ix]);hh=U(v-self.x0[ix]);assert np.max(np.maximum(np.abs(hl),np.abs(hh)))<.006
  low=self.cl[ix,8].copy();high=self.ch[ix,8].copy()
  for k in range(7,-1,-1):
   a=low*hl;b=low*hh;c=high*hl;d=high*hh
   low=D(D(np.minimum(np.minimum(a,b),np.minimum(c,d)))+self.cl[ix,k])
   high=U(U(np.maximum(np.maximum(a,b),np.maximum(c,d)))+self.ch[ix,k])
  low=np.maximum(0,D(low-1e-19));high=np.minimum(1,U(high+1e-19))
  low=np.where(x<-10,0,low);high=np.where(x<-10,8e-24,high)
  low=np.where(x>10,D(1-8e-24),low);high=np.where(x>10,1,high)
  return low,high
