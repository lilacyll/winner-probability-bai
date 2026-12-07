"""Shared strict stopping decision; numerical proposals never authorize stopping."""
from __future__ import annotations
import math,time
import numpy as np
from flint import arb,ctx
from ..thresholds import RHO10_FORMULA_ID,rho10_beta_grid,rho10_certify_beta,chernoff_threshold
from .interval_bnb import certify,U
from .witnesses import SIG,propose_pair,objective_upper_all
ctx.prec=192
RULE_ID='fixed_rho10_v1'
SCHEDULE_ID='every_round_rho10_certified_v1'

def is_rho10(config):
    return config.raw['stopping'].get('check_schedule_mode')==SCHEDULE_ID

def center_error(n,mu,sums):
    error=arb(0)
    for a in range(5):
        avg=sums[a]/int(n[a])
        if avg < -1: avg=arb(-1)
        elif avg > 1: avg=arb(1)
        error+=int(n[a])*(arb(float(mu[a]))-avg)**2/(2*arb(float(SIG[a]))**2)
    return max(0.,float(U(float(error.upper()))))

def safe_boundary(beta,error):
    return float(U(float(((arb(beta).sqrt()+arb(error).sqrt())**2).upper())))

def corrected_beta(beta,n,mu,arms,rewards,t):
    sums=[arb(0) for _ in range(5)]
    for a,x in zip(arms[:t],rewards[:t]): sums[int(a)]+=arb(float(x))
    error=center_error(n,mu,sums)
    return safe_boundary(beta,error),error

def threshold_payload(n,mu,delta,sums):
    value=float(rho10_beta_grid(np.asarray(n)[None,:],delta)[0])
    lower=rho10_certify_beta(n,delta,value)
    upper=rho10_certify_beta(n,delta,value,True)
    error=center_error(n,mu,sums)
    return dict(threshold=safe_boundary(upper,error),certified=True,status='certified_fixed_rho10',formula_id=RHO10_FORMULA_ID,rho=10,precision_bits=192,beta_nominal=value,beta_lower=lower,beta_upper=upper,center_error_sq_upper=error)

class SequentialCertificate:
    def __init__(self):
        self.points=[]
        self.sums=[arb(0) for _ in range(5)]
        self.processed=[0]*5

    def _update(self,samples,n):
        for a in range(5):
            if len(samples[a])!=int(n[a]) or len(samples[a])<self.processed[a]:
                raise ValueError('Sample/count mismatch or backwards state')
            for x in samples[a][self.processed[a]:]: self.sums[a]+=arb(float(x))
            self.processed[a]=len(samples[a])

    def _witness_upper(self,n,mu):
        best={}
        for i,p in enumerate(self.points):
            q=float(objective_upper_all(n[None,:],mu[None,:],p['mu'])[0]);a=p['winner']
            if a not in best or q<best[a][0]: best[a]=(q,i)
        vals=sorted(best.values())
        return (vals[1][0],[vals[0][1],vals[1][1]]) if len(vals)>1 else (math.inf,[])

    def evaluate(self,n,mu,delta,samples,*,caps=(10000,100000,800000,4000000),checkpoint_callback=None):
        started=time.perf_counter();cpu=time.process_time()
        n=np.asarray(n,dtype=float);mu=np.asarray(mu,dtype=float)
        self._update(samples,n)
        threshold=threshold_payload(n,mu,delta,self.sums)
        upper,ids=self._witness_upper(n,mu)
        if upper>=threshold['beta_lower']:
            _,_,points=propose_pair(n,mu);self.points.extend(points)
            upper,ids=self._witness_upper(n,mu)
        t=int(sum(n));stop=False
        if upper<threshold['beta_lower']:
            statistic=dict(z_lower=0.,z_upper=upper,z=0.,certified=False,decision_certified=True,status='certified_noncross_witness',leader=None,boxes_evaluated=0,pinsker_can_authorize_crossing=False,crossing_authorized_by='none',lower_bound_kind='trivial_nonnegative',witness_points=[self.points[i] for i in ids])
        else:
            cert=None
            for cap in caps:
                if checkpoint_callback: checkpoint_callback(dict(rule_id=RULE_ID,t=t,next_cap=cap))
                cert=certify(n,mu,SIG,threshold['threshold'],cap=int(cap))
                if cert['certified']: break
            if not cert or not cert['certified']:
                raise RuntimeError(f'Unresolved rho10 certification at t={t}; cannot record false crossing')
            stop=True
            statistic=dict(z_lower=cert['lower'],z_upper=upper,z=cert['lower'],certified=True,decision_certified=True,status='certified',leader=cert['leader'],boxes_evaluated=cert['boxes'],pinsker_can_authorize_crossing=False,crossing_authorized_by='full_known_gaussian_bnb',lower_bound_kind='threshold_sublevel_certificate',certificate=cert)
        statistic['formula_id']='known_gaussian_interval_lagrange_bnb_v1'
        statistic['certificate_target_threshold']=threshold['threshold']
        statistic['certificate_target_variant']='tas_p_ours_certified'
        margin=float(statistic['z_lower']-threshold['threshold'])
        variants={'tas_p_ours_certified':dict(threshold=threshold,crossed=stop,margin=margin,claim='certified_fixed_rho10_threshold'),
          'tas_p_ours_common_chernoff':dict(threshold=chernoff_threshold(t,delta,5),crossed=None,margin=None,claim='not_evaluated_by_rho10_driver')}
        return dict(t=t,algorithm='tas_p_ours',delta=float(delta),statistic=statistic,threshold=threshold,crossed=stop,margin=margin,check_wall_seconds=time.perf_counter()-started,check_cpu_seconds=time.process_time()-cpu,boxes_evaluated=statistic['boxes_evaluated'],max_boxes_triggered=False,threshold_recorded=True,threshold_kind='scalar',threshold_scalar=threshold['threshold'],threshold_vector=None,threshold_formula_id=RHO10_FORMULA_ID,confidence_boundary_recorded=False,confidence_boundary_vector=None,confidence_boundary_formula_id=None,stopping_variants=variants,rule_id=RULE_ID)
