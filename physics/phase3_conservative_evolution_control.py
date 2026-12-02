"""Independent quasi-static evolution control with an unsymmetrized Newton solve.

Conduction shares the reference stencil and transport table. Hydrostatics uses
the audited full Jacobian, updates the external potential during Newton steps,
and preserves active-shell volumes/adiabats exactly. This is a numerical control,
not an independent microphysical calibration or a production halo history.
"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
from external_gravothermal_reference import load_profile
from external_local_gravothermal import initial_state,_luminosity
from phase3_hydrostatic_equilibrium_control import solve_equilibrium
from phase3_transport_calibration_scan import make_local_callback,DEFAULT_VELOCITY_SCALE
from external_transport_bridge import make_dimensionless_scale
from two_state_elastic_transport import TwoStateElasticTransport
from heat_transport_closure import TwoStateHeatMoments
from gravothermal_numerical_diagnostics import EvolutionTrace

ROOT=Path(__file__).resolve().parent
DESIGN=ROOT/'phase3_conservative_evolution_design.json'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def equilibrate(state, mass_norm, scale_norm, tolerance):
    profile=SimpleNamespace(radii=state.radii,density=state.density,mass=state.mass,
                            internal_energy=state.internal_energy,mass_norm=mass_norm,scale_norm=scale_norm)
    r,rho,pressure,history=solve_equilibrium(profile,tolerance=tolerance)
    u=1.5*pressure/rho
    adiabat=pressure/rho**(5./3.)
    return replace(state,radii=tuple(r),density=tuple(rho),internal_energy=tuple(u),adiabatic=tuple(adiabat)),history

def heat_rhs(state,callback):
    r,rho,mass,u=[np.asarray(getattr(state,k)) for k in ('radii','density','mass','internal_energy')]
    lum=_luminosity(r,rho,u,callback)
    rhs=np.zeros(len(r))
    rhs[:-1]=-np.diff(np.r_[0.,lum[:-1]])/np.diff(np.r_[0.,mass[:-1]])
    return rhs,lum

def advance(state,callback,dt,*,mass_norm,scale_norm,tolerance):
    rhs,_=heat_rhs(state,callback)
    energy=np.asarray(state.internal_energy)+dt*rhs
    if np.any(~np.isfinite(energy)) or np.any(energy<=0):
        raise ValueError('Non-positive conductive energy')
    heated=replace(state,internal_energy=tuple(energy))
    relaxed,history=equilibrate(heated,mass_norm,scale_norm,tolerance)
    lum=_luminosity(np.asarray(relaxed.radii),np.asarray(relaxed.density),np.asarray(relaxed.internal_energy),callback)
    return replace(relaxed,time=state.time+dt,step=state.step+1,luminosity=tuple(lum)),history

def freeze_design():
    if DESIGN.exists():
        raise FileExistsError('Preserve frozen design '+str(DESIGN))
    old=json.loads((ROOT/'phase3_transport_integrator_control_design.json').read_text())
    names=list(old['source_sha256'])+['phase3_hydrostatic_equilibrium_control.py','phase3_conservative_evolution_control.py']
    design=dict(schema='conservative-evolution-control-v1',shell_count=192,
        initial_state='independently equilibrated original profile; common to every candidate',
        save_times=[0.,.0001,.0003,.001],t_end=.001,epsilon=.001,hydrostatic_tolerance=1e-11,
        max_steps=10000,diagnostic_stride=100,velocity_scale_km_s=DEFAULT_VELOCITY_SCALE,c_lmfp=.7071067811865478,
        candidates=[dict(index=i,velocity_power=p,max_dt=dt) for i,(p,dt) in enumerate(
            ( (p,dt) for p in (3,5) for dt in (1e-6,5e-7,2.5e-7) ))],
        source_sha256={name:digest(ROOT/name) for name in names},production_calibrated=False,
        analysis_rule='Collect all six fixed candidates before computing paired model contrasts or refinement ratios. '
            'Retain failures. Initial equilibrium differs from the original eight-task cohort; do not attribute their '
            'difference solely to Newton versus LLT. No long-window claim or physical closure selection follows.')
    DESIGN.write_text(json.dumps(design,indent=2)+'\n')
    print(json.dumps(dict(design=str(DESIGN),sha256=digest(DESIGN))),flush=True)

def run(index):
    started=time.monotonic()
    design=json.loads(DESIGN.read_text())
    for name,expected in design['source_sha256'].items():
        if digest(ROOT/name)!=expected:
            raise ValueError('Frozen source mismatch: '+name)
    candidate=design['candidates'][index]
    output=ROOT/'conservative_evolution_results'/f'candidate_{index}.json'
    if output.exists():
        raise FileExistsError('Preserve result '+str(output))
    profile=load_profile(ROOT/'external_reference',design['shell_count'])
    table=TwoStateElasticTransport.from_dict(json.loads((ROOT/'two_state_heat_transport_reference.json').read_text()))
    moments=TwoStateHeatMoments(table)
    scale=make_dimensionless_scale(profile,moments,design['velocity_scale_km_s'],pivot_p=5)
    callback=make_local_callback(moments,scale,design['c_lmfp'],candidate['velocity_power'])
    start,initial_history=equilibrate(initial_state(profile),profile.mass_norm,profile.scale_norm,design['hydrostatic_tolerance'])
    start=replace(start,luminosity=tuple(_luminosity(np.asarray(start.radii),np.asarray(start.density),np.asarray(start.internal_energy),callback)))
    trace=EvolutionTrace(start,stride=design['diagnostic_stride'],max_dt=candidate['max_dt'])
    state=start
    states=[state]
    next_node=1
    max_force=initial_history[-1]['local_relative_residual_max']
    max_iterations=0
    while state.time<design['t_end']:
        if state.step>=design['max_steps']:
            raise RuntimeError('Maximum steps reached')
        rhs,_=heat_rhs(state,callback)
        rate=float(np.max(np.abs(rhs/np.asarray(state.internal_energy))))
        dt=min(candidate['max_dt'],design['save_times'][next_node]-state.time,
               design['epsilon']/rate if rate>0 else math.inf)
        old=state
        state,history=advance(old,callback,dt,mass_norm=profile.mass_norm,scale_norm=profile.scale_norm,
                              tolerance=design['hydrostatic_tolerance'])
        if state.time<=old.time:
            raise RuntimeError('Time failed to advance')
        max_force=max(max_force,history[-1]['local_relative_residual_max'])
        max_iterations=max(max_iterations,len(history)-1)
        trace(old,state)
        if state.time>=design['save_times'][next_node]:
            states.append(state)
            next_node+=1
    numerical=trace.finish(state)
    checks=dict(common_times=[s.time for s in states]==design['save_times'],mass_coordinates_unchanged=state.mass==start.mass,
        all_relaxed_force_residuals_below_target=max_force<design['hydrostatic_tolerance'],
        active_shell_mass_proxy_preserved=all(q['active_shell_density_volume_mass_drift_max']<1e-10 for q in numerical['samples']),
        all_sampled_states_positive_ordered=all(q['positive_and_ordered'] for q in numerical['samples']),
        timestep_cap_respected=numerical['dt_max']<=candidate['max_dt']*(1+1e-10))
    report=dict(status='completed' if all(checks.values()) else 'failed',all_checks_passed=all(checks.values()),checks=checks,
        candidate=candidate,design_sha256=digest(DESIGN),runtime_source_sha256=design['source_sha256'],
        initial_equilibrium_history=initial_history,max_force_residual_all_steps=max_force,
        max_newton_iterations_per_step=max_iterations,numerical_trace=numerical,elapsed_seconds=time.monotonic()-started,
        checkpoints=[dict(time=s.time,step=s.step,radii=s.radii,density=s.density,mass=s.mass,
                          internal_energy=s.internal_energy) for s in states],
        production_calibrated=False,long_window_convergence_established=False,
        scope='Conservative unsymmetrized hydrostatic control with updated Plummer mass; conduction stencil, '
              'transport input, fixed outer reservoir and initial mass-coordinate/density mismatch remain shared assumptions.')
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(index=index,status=report['status'],steps=state.step,elapsed_seconds=report['elapsed_seconds'],
                          central_density=state.density[0],max_force_residual=max_force)),flush=True)
    if not all(checks.values()):
        raise RuntimeError('Candidate checks failed')

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--index',type=int,choices=range(6))
    parser.add_argument('--run-all',action='store_true')
    args=parser.parse_args()
    if args.freeze:
        freeze_design()
    elif args.run_all:
        for index in range(6):
            run(index)
    elif args.index is not None:
        run(args.index)
    else:
        parser.error('Select --freeze, --index or --run-all')

if __name__=='__main__':
    main()
