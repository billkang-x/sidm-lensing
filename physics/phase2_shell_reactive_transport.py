"""Direct shell-temperature brackets and near-equilibrium mode timescales.

--seed computes an independent old-domain/old-wave baseline while the new
angular references are being built. Default runs the extended references.
"""
from dataclasses import asdict
import copy
import hashlib
import inspect
import json
from math import sqrt,pi
from pathlib import Path
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from threadpoolctl import threadpool_limits

from collision_operator_heat_benchmark import CollisionQuadrature
from mixture_angular_kernel import LabelledElasticAngularKernels
from mixture_collision_operator import PairBrackets,elastic_pair_brackets
from reactive_angular_kernel import ReactiveAngularKernel
from reactive_collision_operator import ReactionBracket,equilibrium_fraction,reaction_bracket,solve_reactive_equilibrium
from reactive_linear_transport import fourier_mode_rates
from microphysics_interface import C_KM_S,PC_TO_CM,SEC_PER_GYR

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'shell_reactive_transport_cache.json'
OUTPUT=ROOT/'phase2_shell_reactive_transport.json'
REFERENCE=1000.
PHYSICS=('collision_operator_heat_benchmark.py','mixture_collision_operator.py',
         'kinetic_angular_kernel.py','mixture_angular_kernel.py',
         'reactive_collision_operator.py','reactive_angular_kernel.py')

def sha(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def validate(data):
    if not data.get('all_passed',data.get('complete',False)):
        raise RuntimeError('input incomplete or failed')
    for group in ('source_sha256','input_sha256'):
        for name,value in data.get(group,{}).items():
            if sha(name)!=value:
                raise RuntimeError(f'stale input {name}')

def shells():
    data=json.loads((ROOT/'phase2_reactive_timescale_audit.json').read_text(encoding='utf-8'))
    validate(data)
    rows=next(p['rows'] for p in data['profiles'] if p['n_shells']==96)
    selected=[i for i,r in enumerate(rows) if r['chem_fast_vs_gravity_0p1'] and r['elastic_p3_Kn_below_0p1']]
    warmest=max(selected,key=lambda i:rows[i]['dispersion_km_s'])
    indices=sorted(set([selected[j] for j in (0,len(selected)//4,len(selected)//2,3*len(selected)//4,len(selected)-1)]+[warmest]))
    return [(i,rows[i]) for i in indices],(indices[0],selected[len(selected)//2],warmest)

def reference_payloads(tag):
    seed=tag=='seed'
    ename='kinetic_mixture_angular_reference.json' if seed else 'shell_elastic_angular_reference.json'
    rname='kinetic_reactive_angular_reference.json' if seed else 'shell_reactive_angular_reference.json'
    e=json.loads((ROOT/ename).read_text(encoding='utf-8'))
    r=json.loads((ROOT/rname).read_text(encoding='utf-8'))
    for data in (e,r):
        if not data.get('complete'):
            raise RuntimeError(f'{tag} angular reference incomplete')
        for name,value in data['signature']['source_sha256'].items():
            if sha(name)!=value:
                raise RuntimeError(f'stale angular source {name}')
        for name,value in data['signature'].get('seed_sha256',{}).items():
            if sha(name)!=value:
                raise RuntimeError(f'stale angular seed {name}')
    if tag=='coarse':
        e['rows']=[row for row in e['rows'] if row['velocity_relative_km_s'] in e['signature']['base_nodes']]
        r['rows']=[row for row in r['rows'] if row['epsilon_gev'] in r['signature']['base_nodes']]
    elif tag=='ell16':
        e=copy.deepcopy(e); r=copy.deepcopy(r)
        e['signature']['lmax']=r['signature']['lmax']=16
        for row in e['rows']:
            for part in row['sectors'].values():
                for field in ('t_real','t_imag'):
                    part[field]=part[field][:17]
        for row in r['rows']:
            for field in ('up_real','up_imag','down_real','down_imag'):
                row[field]=row[field][:17]
    return LabelledElasticAngularKernels(e),ReactiveAngularKernel(r),{ename:sha(ename),rname:sha(rname)}

def elastic_rule(angular,s,order,low=None,high=None):
    a=angular.sectors['gg']; left=a.speeds[0] if low is None else low
    right=a.speeds[-1] if high is None else high
    if not a.speeds[0]<=left<right<=a.speeds[-1]:
        raise ValueError('invalid retained elastic domain')
    edges=np.r_[np.log(left),a.logspeeds[(a.speeds>left)&(a.speeds<right)],np.log(right)]
    x,w=leggauss(order); half=np.diff(edges)/2; middle=(edges[:-1]+edges[1:])/2
    v=np.exp((middle[:,None]+half[:,None]*x).ravel()); g=v/s
    weight=(half[:,None]*np.broadcast_to(w,(len(half),order))).ravel()*g**3*np.exp(-g*g/4)/(2*sqrt(pi))
    return g,weight

def matrices(cache,tag,s,n,quad,order=4,low=None):
    elastic,reactive,hashes=reference_payloads(tag)
    settings={'tag':tag,'angular_sha256':hashes,'s':s,'n_heat':n,
              'quadrature':asdict(quad),'speed_order':order,'lower_ground_speed_km_s':low}
    key=json.dumps(settings,sort_keys=True)
    if key not in cache['entries']:
        start=time.perf_counter()
        pairs=elastic_pair_brackets(n,elastic.pair_kernels(s,REFERENCE),quad,
                                   elastic_rule(elastic,s,order,low=low))
        eta=reactive.gap/(2*reactive.kT(s))
        lower=None if low is None else reactive.model['mchi_gev']*(low/C_KM_S)**2/4-reactive.gap
        reaction=reaction_bracket(n,eta,reactive.kernel(s,REFERENCE,mapped_both=True),quadrature=quad,
            relative_speed_rule=reactive.relative_speed_rule(s,order=order,lower=lower))
        cache['entries'][key]={'settings':settings,'gg':pairs.gg.tolist(),'ee':pairs.ee.tolist(),
            'ge':pairs.ge.tolist(),'reaction':reaction.matrix.tolist(),
            'reaction_rate_integral':reaction.rate_integral,'seconds':time.perf_counter()-start}
        dump(CACHE,cache)
        print(f'matrices {tag} s={s:.8g} n={n} low={low} seconds={time.perf_counter()-start:.1f}',flush=True)
    row=cache['entries'][key]
    return (PairBrackets(n,*(np.array(row[k]) for k in ('gg','ee','ge'))),
            ReactionBracket(n,np.array(row['reaction']),row['reaction_rate_integral']))

def response(pair,reaction,s):
    # Same Hamiltonian across every reference variant.
    eta=2.5e-10/(30*(s/C_KM_S)**2); f=equilibrium_fraction(eta)
    return solve_reactive_equilibrium(pair,(1-f)**2*reaction.matrix,eta)

def difference(a,b):
    A=np.array(a['onsager_E_D']); B=np.array(b['onsager_E_D'])
    return {'L_EE_relative':float(A[0,0]/B[0,0]-1),
            'L_DD_relative':float(A[1,1]/B[1,1]-1),
            'L_ED_normalized_absolute':float(abs(A[0,1]-B[0,1])/sqrt(B[0,0]*B[1,1]))}

def magnitude(d):
    return max(abs(v) for v in d.values())

def main():
    fingerprint={'source_sha256':{n:sha(n) for n in PHYSICS}}
    cache=json.loads(CACHE.read_text(encoding='utf-8')) if CACHE.exists() else {}
    if cache.get('fingerprint')!=fingerprint:
        cache={'fingerprint':fingerprint,'entries':{}}
    calculation_sha=hashlib.sha256('\n'.join(inspect.getsource(globals()[name]) for name in
        ('reference_payloads','elastic_rule','matrices')).encode('utf-8')).hexdigest()
    if cache['entries'] and cache.get('calculation_functions_sha256')!=calculation_sha:
        raise RuntimeError('collision wrapper provenance missing or changed; run verified precompute/migration first')
    cache['calculation_functions_sha256']=calculation_sha
    chosen,six_indices=shells()
    if '--seed' in sys.argv:
        for i,shell in chosen:
            if i in six_indices:
                matrices(cache,'seed',shell['dispersion_km_s'],6,CollisionQuadrature(8,16,40,20))
        print('old-reference shell baseline complete',flush=True)
        return
    analytic=json.loads((ROOT/'phase2_linear_reactive_transport_audit.json').read_text(encoding='utf-8'))
    validate(analytic)
    _,angular,input_hashes=reference_payloads('extended')
    angular_quality={name:{key:max(row[key] for row in
        json.loads((ROOT/name).read_text(encoding='utf-8'))['rows']) for key in
        ('new_wave_max_unitarity_residual','new_wave_max_reciprocity_residual')}
        for name in input_hashes}
    rows=[]; baseline={}; basis_controls=[]
    for index,shell in chosen:
        s=shell['dispersion_km_s']
        n=6 if index in six_indices else 4
        quad=CollisionQuadrature(8,16,40,20) if n==6 else CollisionQuadrature(6,12,40,16)
        pair,reaction=matrices(cache,'extended',s,n,quad)
        answer=response(pair,reaction,s); baseline[index]=(pair,reaction,answer)
        frozen_operator=solve_reactive_equilibrium(pair,
            (1-answer['excited_fraction'])**2*reaction.matrix,answer['eta'],reaction_scale=0.)
        seq=[response(pair.restrict(j),reaction.restrict(j),s) for j in range(1,n+1)]
        if n==6:
            basis_controls.append({'shell_index':index,'four_to_six':difference(seq[-1],seq[3]),
                                   'five_to_six':difference(seq[-1],seq[4])})
        Ku=angular.dimensionless_rate(s,'up',REFERENCE,order=8,angular_order=32)*REFERENCE*s*1e5
        Kd=angular.dimensionless_rate(s,'down',REFERENCE,order=8,angular_order=32)*REFERENCE*s*1e5
        eta=answer['eta']; f=answer['excited_fraction']; p=f*(1-f)
        rho=shell['rho_g_cm3']; H=shell['H_gravity_pc']*PC_TO_CM
        D0=s*1e5/(rho*REFERENCE); lamT=2*rho*((1-f)*Ku+f*Kd)
        mode=fourier_mode_rates(answer['onsager_E_D'],eta,D0,1/H,lamT)
        cv=mode['equilibrium_cv_per_particle_kB']; lamU=mode['fixed_energy_chemical_rate_per_s']
        Dheat=D0*answer['conductivity_response_L_EE']/cv
        de=np.array(mode['pure_diffusion_eigenvalues_over_D0'])*D0
        tdyn=shell['t_dyn_gyr']*SEC_PER_GYR
        row={'shell_index':index,**shell,'response':answer,'n_heat':n,
             'reaction_off_same_source_response':frozen_operator,
             'reaction_conductivity_change_same_source':answer['conductivity_response_L_EE']/frozen_operator['conductivity_response_L_EE']-1,
             'response_basis_sequence':seq,'K_up_cm3_g_s':Ku,'K_down_cm3_g_s':Kd,
             'independent_angular_detailed_balance_relative_error':abs(Ku/Kd/np.exp(-2*eta)-1),
             'D0_cm2_s':D0,'D_heat_eq_cm2_s':Dheat,
             'tau_heat_H_gyr':H*H/Dheat/SEC_PER_GYR,
             'tau_chemical_U_new_gyr':1/lamU/SEC_PER_GYR,
             'tau_chemical_over_heat_H':Dheat/(H*H*lamU),
             'tau_heat_H_over_tdyn':H*H/Dheat/tdyn,
             'pure_coupled_diffusion_times_H_gyr':(H*H/de/SEC_PER_GYR).tolist(),
             'chemical_diffusion_length_over_H':float(sqrt(de[-1]/lamU)/H),
             'linear_common_Maxwell_modes_at_kH_1':mode}
        rows.append(row)
        print(f'shell {index}: tau_chem/t_heat={row["tau_chemical_over_heat_H"]:.6g} tau_heat/t_dyn={row["tau_heat_H_over_tdyn"]:.6g}',flush=True)
    warm=max(chosen,key=lambda item:item[1]['dispersion_km_s'])[0]
    warm_shell=next(sh for i,sh in chosen if i==warm); s=warm_shell['dispersion_km_s']
    full_pair,full_reaction,full_answer=baseline[warm]
    reference4=response(full_pair.restrict(4),full_reaction.restrict(4),s)
    controls=[]
    for tag,quad,order in (
        ('coarse',CollisionQuadrature(6,12,40,16),4),
        ('ell16',CollisionQuadrature(6,12,40,16),4),
        ('extended',CollisionQuadrature(8,16,48,24),8)):
        pp,rr=matrices(cache,tag,s,4,quad,order)
        controls.append({'control':tag,'difference_from_refined_grid_ell24':difference(response(pp,rr,s),reference4)})
    tail_controls=[]
    for low in (50.,75.):
        tp,tr=matrices(cache,'extended',s,6,CollisionQuadrature(8,16,40,20),low=low)
        cropped=PairBrackets(6,full_pair.gg-tp.gg,full_pair.ee-tp.ee,full_pair.ge-tp.ge)
        cr=ReactionBracket(6,full_reaction.matrix-tr.matrix,full_reaction.rate_integral-tr.rate_integral)
        tail_controls.append({'maximum_ground_speed_km_s':low,
            'cropped_minus_full_response':difference(response(cropped,cr,s),full_answer),
            'reaction_matrix_tail_relative_norm':float(np.linalg.norm(tr.matrix)/np.linalg.norm(full_reaction.matrix))})
    seed_controls=[]
    for index,sh in chosen:
        if index not in six_indices: continue
        pp,rr=matrices(cache,'seed',sh['dispersion_km_s'],6,CollisionQuadrature(8,16,40,20))
        seed_controls.append({'shell_index':index,'old16_50km_s_vs_new24_90km_s':difference(response(pp,rr,sh['dispersion_km_s']),baseline[index][2])})
    interpolation=[]
    by_index={r['shell_index']:r for r in rows}
    anchors=sorted(six_indices,key=lambda i:by_index[i]['dispersion_km_s'])
    for row in rows:
        if row['shell_index'] in six_indices: continue
        ss=row['dispersion_km_s']
        left,right=next((a,b) for a,b in zip(anchors,anchors[1:]) if by_index[a]['dispersion_km_s']<=ss<=by_index[b]['dispersion_km_s'])
        weight=np.log(ss/by_index[left]['dispersion_km_s'])/np.log(by_index[right]['dispersion_km_s']/by_index[left]['dispersion_km_s'])
        # Match the same four-mode basis so this isolates temperature sampling.
        lp,lr,_=baseline[left]; rp,rr,_=baseline[right]
        A=np.array(response(lp.restrict(4),lr.restrict(4),by_index[left]['dispersion_km_s'])['onsager_E_D'])
        B=np.array(response(rp.restrict(4),rr.restrict(4),by_index[right]['dispersion_km_s'])['onsager_E_D'])
        estimate=(1-weight)*A+weight*B
        interpolation.append({'shell_index':row['shell_index'],'anchor_indices':[left,right],
            'direct_vs_three_temperature_log_s_interpolation':difference(row['response'],{'onsager_E_D':estimate.tolist()})})
    checks={
        'independently_added_partial_waves_unitary_below_1e_8':max(r['new_wave_max_unitarity_residual'] for r in angular_quality.values())<1e-8,
        'independently_added_partial_waves_reciprocal_below_1e_8':max(r['new_wave_max_reciprocity_residual'] for r in angular_quality.values())<1e-8,
        'all_direct_responses_positive_and_momentum_conserving':all(r['response']['min_projected_eigenvalue']>0 and r['response']['total_momentum_null_relative_residual']<1e-12 for r in rows),
        'independent_angular_rates_in_detailed_balance':max(r['independent_angular_detailed_balance_relative_error'] for r in rows)<1e-7,
        'energy_flux_decomposition_closes':max(r['response']['energy_flux_decomposition_relative_residual'] for r in rows)<1e-12,
        'four_to_six_response_change_below_1e_3':max(magnitude(r['four_to_six']) for r in basis_controls)<1e-3,
        'five_to_six_response_change_below_1e_4':max(magnitude(r['five_to_six']) for r in basis_controls)<1e-4,
        'joint_quadrature_refinement_below_1e_5':magnitude(controls[-1]['difference_from_refined_grid_ell24'])<1e-5,
        'velocity_interpolation_refinement_below_5e_3':magnitude(controls[0]['difference_from_refined_grid_ell24'])<5e-3,
        'partial_wave_16_to_24_response_below_1e_3':magnitude(controls[1]['difference_from_refined_grid_ell24'])<1e-3,
        '75_to_90km_s_six_mode_tail_response_below_1e_5':magnitude(tail_controls[-1]['cropped_minus_full_response'])<1e-5,
        'both_common_Maxwell_moment_modes_decay':all(min(r['linear_common_Maxwell_modes_at_kH_1']['decay_rates_per_s'])>0 for r in rows),
    }
    payload={'benchmark':'actual_Jeans_shell_equilibrium_reactive_local_transport',
        'complete':True,'all_passed':all(checks.values()),'checks':{k:bool(v) for k,v in checks.items()},
        'reference_cm2_g':REFERENCE,'rows':rows,'basis_controls':basis_controls,
        'new_partial_wave_quality':angular_quality,
        'warmest_shell_controls':controls,'warmest_six_mode_tail_controls':tail_controls,
        'old_reference_controls':seed_controls,'temperature_interpolation_controls':interpolation,
        'source_sha256':{n:sha(n) for n in PHYSICS+('reactive_linear_transport.py','phase2_shell_reactive_transport.py')},
        'input_sha256':{**input_hashes,**{n:sha(n) for n in ('phase2_reactive_timescale_audit.json','phase2_linear_reactive_transport_audit.json')}},
        'runtime':{'BLAS_threads':1},
        'calculation_functions_sha256':calculation_sha,
        'limitations':['Directly sampled six representative shells, not a converged interpolated full halo profile.',
            'Four heat modes per species at all samples; six-mode controls at cold, middle and warmest temperatures.',
            'Finite ell<=24 and finite 90km/s support: refinement differences are empirical controls, not rigorous total error bounds.',
            'Two-field dispersion is a linear near-equilibrium common-Maxwell moment estimate, not the full kinetic spectrum.',
            'H means 1/k, not a 2*pi wavelength; spatial gradients shorter than H need separate scale and Kn checks.',
            'Conditional compressed-mass Jeans initial state; no radiation, self-gravity evolution, LMFP calibration or lens posterior.']}
    dump(OUTPUT,payload)
    print(json.dumps({'checks':payload['checks'],'all_passed':payload['all_passed'],
        'basis_controls':basis_controls,'controls':controls,'tails':tail_controls,'interpolation':interpolation},indent=2),flush=True)
    if not payload['all_passed']:
        raise RuntimeError('shell transport controls failed; inspect recorded results')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
