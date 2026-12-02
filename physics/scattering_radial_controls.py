"""Selected-node independent radial accuracy controls; no table mutation."""
from pathlib import Path
import hashlib,json,math,time
import numpy as np
from numpy.polynomial.legendre import leggauss,legval
from threadpoolctl import threadpool_limits
from nonborn_yukawa_scattering import _phase_shift,dimensionless_parameters
from two_state_yukawa_solver import TwoStateYukawaModel,solve_partial_wave
from two_state_elastic_transport import angular_moments
from microphysics_interface import C_KM_S

ROOT=Path(__file__).resolve().parent
CONTROLS={'default':{},'origin_half':{'x0':5e-5},'tolerance_tenth':{'tight':True},
          'matching_larger':{'x_match':60.,'qr_interval':.5}}
LMAX=24

def solve(model,kind,value,control):
    opt={k:v for k,v in control.items() if k!='tight'}
    if control.get('tight'):opt.update(rtol=2e-10,atol=2e-12)
    waves=[]
    if kind=='elastic':
        speed=value
        gg=[solve_partial_wave(model,speed,l,**opt) for l in range(LMAX+1)]
        ee=[solve_partial_wave(model,math.hypot(speed,model.threshold_relative_speed_km_s),l,**opt) for l in range(LMAX+1)]
        waves=gg+ee
        eta,kappa=dimensionless_parameters(model.mchi_gev,model.mediator_gev,model.alpha,speed)
        scalar={k:v for k,v in opt.items() if k in ('x0','x_match')};scalar.setdefault('x_match',40.)
        if control.get('tight'):scalar.update(rtol=3e-10,atol=1e-12)
        att,rep=[np.exp(2j*np.array([_phase_shift(eta,kappa,l,sign,**scalar) for l in range(LMAX+1)])) for sign in (True,False)]
        amps={'gg':np.array([w.s_matrix[0,0]-1 for w in gg]),'ee':np.array([w.s_matrix[1,1]-1 for w in ee]),
              'ge_direct':.5*(att+rep)-1,'ge_exchange':.5*(att-rep)}
    else:
        speed=2*C_KM_S*math.sqrt((value+model.pair_gap_gev)/model.mchi_gev)
        waves=[solve_partial_wave(model,speed,l,**opt) for l in range(LMAX+1)]
        scale=(model.mchi_gev**2*(value+model.pair_gap_gev)*value)**.25
        amps={d:np.array([w.s_matrix[i,j] for w in waves])/scale for d,i,j in (('up',1,0),('down',0,1))}
    return amps,{'max_unitarity_residual':max(w.unitarity_residual for w in waves),
       'max_reciprocity_residual':max(w.reciprocity_residual for w in waves),
       'max_matching_condition':max(w.matching_condition for w in waves),
       'rhs_evaluations':sum(w.n_rhs_evaluations for w in waves)}

def main():
    started=time.perf_counter();el=json.loads((ROOT/'refined_elastic_angular_l24.json').read_text())
    rx=json.loads((ROOT/'refined_reactive_angular_l24.json').read_text());m=TwoStateYukawaModel(**el['signature']['model'])
    def closest(payload,key,value):return min(payload['rows'],key=lambda r:abs(math.log(r[key]/value)))
    els=[closest(el,'velocity_relative_km_s',v) for v in (.1,3.007563194493686,6.,12.,30.)]
    rxs=[closest(rx,'epsilon_gev',v) for v in [rx['rows'][0]['epsilon_gev']]+[m.pair_gap_gev*q for q in (.001,.1,1.,10.,100.)]]
    records=[];mu,w=leggauss(96);ell=2*np.arange(LMAX+1)+1
    maxima={k:0. for k in CONTROLS if k!='default'};baseline_max=0.;unitarity_max=0.;reciprocity_max=0.
    for kind,rows,key in (('elastic',els,'velocity_relative_km_s'),('reaction',rxs,'epsilon_gev')):
        for row in rows:
            value=row[key];record={'kind':kind,'value':value,'controls':{}}
            for tag,control in CONTROLS.items():
                amps,diagnostics=solve(m,kind,value,control);comparisons={}
                if tag=='default':
                    baseline=amps
                    stored={k:np.array(a['t_real'])+1j*np.array(a['t_imag']) for k,a in row['sectors'].items()} if kind=='elastic' else {
                      d:np.array(row[d+'_real'])+1j*np.array(row[d+'_imag']) for d in ('up','down')}
                    record['default_vs_stored_max_relative_amplitude_norm_difference']=max(
                        float(np.linalg.norm(a-stored[k])/np.linalg.norm(stored[k])) for k,a in amps.items())
                    baseline_max=max(baseline_max,record['default_vs_stored_max_relative_amplitude_norm_difference'])
                else:
                    for channel,a in amps.items():
                        a0=baseline[channel];intensity0=abs(legval(mu,ell*a0))**2;intensity1=abs(legval(mu,ell*a))**2
                        denom=float(w@intensity0)
                        diff=abs(intensity1-intensity0)
                        metrics={'angular_intensity_L1_relative_to_total':float(w@diff/denom),
                          'total_relative_change':float(w@(intensity1-intensity0)/denom),
                          'viscosity_absolute_change_relative_to_total':float((w*(1-mu*mu))@(intensity1-intensity0)/denom)}
                        comparisons[channel]=metrics;maxima[tag]=max(maxima[tag],metrics['angular_intensity_L1_relative_to_total'])
                unitarity_max=max(unitarity_max,diagnostics['max_unitarity_residual']);reciprocity_max=max(reciprocity_max,diagnostics['max_reciprocity_residual'])
                record['controls'][tag]={'amplitudes':{k:{'real':a.real.tolist(),'imag':a.imag.tolist()} for k,a in amps.items()},
                     'diagnostics':diagnostics,'relative_changes':comparisons}
                print(json.dumps({'kind':kind,'value':value,'control':tag,'seconds':time.perf_counter()-started}),flush=True)
            records.append(record)
    numerical={'default_reproduces_stored_amplitudes_below_1e_10':baseline_max<1e-10,
      'unitarity_below_1e_7':unitarity_max<1e-7,'reciprocity_below_1e_7':reciprocity_max<1e-7}
    targets={k+'_selected_intensity_L1_below_1e_3':v<1e-3 for k,v in maxima.items()}
    out={'date':'2026-11-04','records':records,'scattering_lmax':LMAX,'controls':CONTROLS,
      'maximum_L1_relative_changes':maxima,'default_vs_stored_max_relative_amplitude_norm_difference':baseline_max,
      'all_numerical_checks_passed':all(numerical.values()),'numerical_checks':numerical,
      'refinement_targets':targets,'all_selected_refinement_targets_met':all(targets.values()),'seconds':time.perf_counter()-started,
      'production_calibrated':False,'scope':'Selected-node refinement, not an all-domain or ell>24 error bound.',
      'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('scattering_radial_controls.py','scattering_radial_controls_design.md',
         'refined_elastic_angular_l24.json','refined_reactive_angular_l24.json','two_state_yukawa_solver.py','nonborn_yukawa_scattering.py')}}
    (ROOT/'scattering_radial_controls.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k not in ('records','source_sha256','controls')},indent=2),flush=True)
    if not out['all_numerical_checks_passed']:raise SystemExit(1)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
