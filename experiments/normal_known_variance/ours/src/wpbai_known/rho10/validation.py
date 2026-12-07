"""Validation of current rho10 results, including full historical replay evidence."""
import json,math
from ..outcomes import uncapped_record_errors, first_passage_claim_errors
from pathlib import Path
import numpy as np,pandas as pd
from ..thresholds import RHO10_FORMULA_ID,rho10_beta_grid,rho10_certify_beta
from ..storage import sha256_file
from .engine import RULE_ID,corrected_beta
from .witnesses import SIG,probabilities
from .interval_bnb import D,U,sum_up

def validate_trial(trial_dir,config,immutable_source=None):
    root=Path(trial_dir);checks=[];immutable=Path(immutable_source) if immutable_source else root
    def record(name,valid,detail=''):
        checks.append(dict(name=name,passed=bool(valid),detail=str(detail)))
        if not valid:raise AssertionError(name+': '+str(detail))
    try:
        s=json.loads((root/'trial_summary.json').read_text(encoding='utf-8'))
        record('configuration_and_rule',s.get('config_hash')==config.config_hash and s.get('rule_id')==RULE_ID)
        errors=uncapped_record_errors(s)
        record('uncapped_record_invariants',not errors,errors)
        errors=first_passage_claim_errors(s,config.raw['stopping'])
        record('conditional_first_passage_claim',not errors,errors)
        df=pd.read_parquet(root/'round_metrics.parquet');cf=pd.read_csv(root/'round_metrics.csv.gz',float_precision='round_trip',low_memory=False)
        record('contiguous_trajectory',np.array_equal(df.t,np.arange(1,len(df)+1)))
        record('csv_parquet_rows',len(df)==len(cf))
        for col in ['t','observed_arm_t','reward','threshold_scalar','stopping_margin']:
            record('mirror_'+col,np.array_equal(df[col].to_numpy(dtype=float),cf[col].to_numpy(dtype=float),equal_nan=True))
        record('mirror_crossing',df.stopping_crossed.astype(object).fillna('NA').astype(str).tolist()==cf.stopping_crossed.astype(object).fillna('NA').astype(str).tolist())
        raw=[]
        for f in sorted((immutable/'raw_samples').glob('*.npz')):
            with np.load(f) as z:raw.append({k:z[k] for k in ['t','arm','reward']})
        if raw:
            for source,col in [('t','t'),('arm','observed_arm_t'),('reward','reward')]:record('raw_'+col,np.array_equal(np.concatenate([a[source] for a in raw]),df[col]))
        n=df[[f'n_{a}' for a in range(5)]].values.astype(float);mu=df[[f'mu_hat_{a}' for a in range(5)]].values
        for a in range(5):record('counts_'+str(a),np.array_equal(np.cumsum(df.observed_arm_t.values==a),n[:,a]))
        tau=s.get('tau_certified_rho10');end=int(tau) if tau is not None else len(df)
        evaluated=df[(df.t>=50)&(df.t<=end)]
        record('full_coverage',evaluated.stopping_crossed.notna().all())
        hits=evaluated[evaluated.stopping_crossed.fillna(False).astype(bool)].t.tolist()
        record('first_crossing',hits==([tau] if s['stopped'] else []))
        cs=pd.read_parquet(root/'stopping_checks.parquet');cc=pd.read_csv(root/'stopping_checks.csv.gz',float_precision='round_trip',low_memory=False)
        record('check_table_coverage',np.array_equal(cs.t,np.arange(50,end+1)))
        record('all_decisions_certified','statistic.decision_certified' in cs and cs['statistic.decision_certified'].eq(True).all())
        if s['stopped']:
            record('final_certificate_authorizes_stop','statistic.certified' in cs and cs['statistic.certified'].iloc[-1] == True)
        record('check_csv_parquet',len(cs)==len(cc) and np.array_equal(cs['threshold.threshold'],cc['threshold.threshold']) and cs.crossed.tolist()==cc.crossed.tolist())
        record('check_round_consistency',np.array_equal(cs['threshold.threshold'],evaluated.threshold_scalar) and cs.crossed.tolist()==evaluated.stopping_crossed.tolist())
        record('threshold_formula',set(cs['threshold.formula_id'])<={RHO10_FORMULA_ID})
        nominal=rho10_beta_grid(n[49:end],float(s['delta']))
        record('nominal_thresholds',np.allclose(cs['threshold.beta_nominal'],nominal,rtol=0,atol=1e-12))
        if s['stopped']:
            record('primary_time',s['tau_primary']==tau and s['primary_stopping_time']=='tau_certified_rho10')
            record('stop_counts',s['counts_at_stop']==n[tau-1].astype(int).tolist())
            lo=cs['statistic.z_lower'].iloc[-1];safe=cs['threshold.threshold'].iloc[-1]
            record('strict_lower_authorizes_stop',math.isfinite(lo) and lo>=safe)
            record('summary_stop_values',s['threshold_at_stop']==safe and s['z_lower_at_stop']==lo)
            upper=rho10_certify_beta(n[tau-1],s['delta'],nominal[-1],True)
            adjusted,e=corrected_beta(upper,n[tau-1],mu[tau-1],df.observed_arm_t.values,df.reward.values,tau)
            record('raw_mean_correction',adjusted==safe)
        if s.get('evaluation_mode')=='certified_historical_replay':
            record('post_stop_not_evaluated',df.loc[df.t>tau,'stopping_crossed'].isna().all())
            record('no_fabricated_online_time',s['tau_online_grid'] is None and s['tau_backtracked_block_exact'] is None)
            proof=root/'rho10_certificate';catalog=json.loads((proof/'witnesses.json').read_text(encoding='utf-8'))
            for point in catalog:
                b,l,h,valid=probabilities(np.array(point['mu']));record('witness_winner',valid and b==point['winner'])
            z=np.load(proof/'noncross.npz');tt=z['t'];record('noncross_times',np.array_equal(tt,np.arange(50,tau)))
            pp=np.array([[catalog[int(j)]['mu'] for j in pair] for pair in z['witness_ids']])
            winners=np.array([[catalog[int(j)]['winner'] for j in pair] for pair in z['witness_ids']]);record('different_winners',np.all(winners[:,0]!=winners[:,1]))
            diff=mu[tt-1,None,:]-pp;dist=np.maximum(np.abs(D(diff)),np.abs(U(diff)));den=D(2*D(SIG*SIG))
            q=sum_up(U(n[tt-1,None,:]*U(U(dist*dist)/den))).max(axis=1)
            record('noncross_objectives',np.all(q<=z['objective_upper']))
            record('noncross_boundaries',np.all(z['objective_upper']<z['beta_lower']))
            record('noncross_table_match',np.array_equal(z['beta_lower'],cs['threshold.beta_lower'].values[:-1]) and np.array_equal(z['objective_upper'],cs['statistic.z_upper'].values[:-1]))
            cert=json.loads((proof/'stop.json').read_text(encoding='utf-8'))
            record('stop_certificate_matches',cert['certificate']['certified'] and cert['certificate']['lower']==lo and cert['beta']==safe and cert['certificate']['leader']==s['recommendation'] and np.array_equal(cert['mu'],mu[tau-1]) and np.array_equal(cert['n'],n[tau-1]))
        for line in (root/'checksums.sha256').read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            digest,name=line.split(maxsplit=1);name=name.lstrip('* ')
            record('checksum:'+name,sha256_file(root/name if (root/name).exists() else immutable/name)==digest)
    except Exception as exc:
        record_error=dict(name='validation_exception',passed=False,detail=repr(exc));checks.append(record_error)
    return dict(passed=bool(checks) and all(c['passed'] for c in checks),checks=checks)


