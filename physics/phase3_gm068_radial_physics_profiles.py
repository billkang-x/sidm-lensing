"""Freeze and construct mass-conserving physical radial-displacement probes.

This first subunit contains no visibility likelihood, mass labels or fitted
radial modes. The following Fourier experiment requires its own contract.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
NAME='phase3_gm068_radial_physics_profiles_v1'
OUT=ROOT/'observation_products'/NAME
CENTRES=np.array([.125,.5,2.,8.,32.,128.])
AMPLITUDES=np.array([-.01,-.005,.005,.01])


def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def projected(r,dm,R):
    """Independent stable uniform-sphere cylindrical-volume subtraction."""
    def sphere(radius):
        safe=np.maximum(radius,1e-300)
        z=np.minimum(R[:,None]/safe[None,:],1.)
        u=np.sqrt(np.maximum(0,1-z*z))
        return radius[None,:]**3*z*z*(1+u+u*u)/(1+u)
    a,b=r[:-1],r[1:]
    volume=(b-a)*(a*a+a*b+b*b)
    fraction=(sphere(b)-sphere(a))/volume[None,:]
    return fraction@dm


def freeze():
    parent='phase3_gm068_elastic_compensation_v1'
    assert read(parent+'.json')['all_three_pairs_below_one']
    assert read(parent+'_audit.json')['all_checks_passed']
    physical=read('phase3_elastic_gm068_aperture_scale_v2.json')
    inputs=[parent+'.json',parent+'_audit.json','phase3_elastic_gm068_aperture_scale_v2.json',
        physical['artifact'],'phase3_gm068_radial_physics_information_plan.md']
    design=dict(name=NAME,strategic_step=3,created_utc=None,
        question='Which physical radial mass redistributions should be sent to the real-visibility response, beyond the compensated age pair?',
        background_age_tr0=40,centres_pc=CENTRES.tolist(),log_width=float(np.log(2)),
        amplitudes_log_radius=AMPLITUDES.tolist(),
        displacement='r_new=r*exp(a*b(r)); b=exp[-log(r/centre)^2/(2 log(2)^2)]*(1-(r/rwall)^2), normalized to unit nodal maximum; r=0 and fixed wall unchanged',
        shell_mass='Every uniform-density shell retains the same positive physical mass; density follows its new volume',
        projection_radii_pc=np.geomspace(.01,800.,321).tolist(),
        boundary_constraints='Strict shell ordering, fixed total mass and wall, positive volume and density',
        budget='One background, six directions, four predeclared amplitudes; no visibility or microparameter scan',
        finite_difference='Compare central projected-mass derivatives at h=.01 and .005; descriptive sensitivity, not a forward-operator pass',
        input_sha256={p:sha(ROOT/p) for p in inputs},
        source_sha256={Path(__file__).name:sha(Path(__file__))},
        step2_closed=True,project_complete=False,particle_mass_posterior_computed=False)
    path=ROOT/(NAME+'_design.json')
    if path.exists():assert read(path.name)==design
    else:save(path,design)
    return design


def run():
    design=freeze();path=ROOT/(NAME+'.json')
    if path.exists():raise ValueError('Preserve completed profile construction')
    physical=read('phase3_elastic_gm068_aperture_scale_v2.json')
    with np.load(ROOT/physical['artifact']) as z:
        i=int(np.flatnonzero(z['times']==40)[0]);r0=z['r'][i]*z['fitted_rs_pc'][i]
        dm=z['dm']*z['fitted_mass_unit_msun'][i]
    R=np.array(design['projection_radii_pc']);profiles=[r0];labels=['reference'];displacements=[]
    for centre in CENTRES:
        basis=np.zeros_like(r0);positive=r0>0
        basis[positive]=np.exp(-.5*(np.log(r0[positive]/centre)/np.log(2))**2)*(1-(r0[positive]/r0[-1])**2)
        basis/=basis.max();displacements.append(basis)
        for amp in AMPLITUDES:
            profiles.append(r0*np.exp(amp*basis));labels.append(f'R{centre:g}_a{amp:+g}')
    profiles=np.asarray(profiles);displacements=np.asarray(displacements)
    masses=np.array([projected(r,dm,R) for r in profiles]);derivatives=[];metrics=[]
    for j,centre in enumerate(CENTRES):
        block=masses[1+4*j:5+4*j]
        full=(block[3]-block[0])/.02;half=(block[2]-block[1])/.01
        derivatives.append(half)
        metrics.append(dict(centre_pc=float(centre),
            maximum_derivative_difference_over_peak=float(np.max(abs(full-half))/max(np.max(abs(half)),1e-30)),
            logR_equal_weight_relative_derivative_l2=float(np.linalg.norm(full-half)/np.linalg.norm(half))))
    densities=3*dm[None,:]/np.diff(profiles**3,axis=1)/(4*np.pi)
    checks=dict(all_shells_strictly_ordered=bool(np.all(np.diff(profiles,axis=1)>0)),
        fixed_origin=bool(np.all(profiles[:,0]==0)),fixed_wall=bool(np.all(profiles[:,-1]==r0[-1])),
        positive_fixed_shell_masses=bool(np.all(dm>0)),positive_finite_densities=bool(np.all(np.isfinite(densities)) and densities.min()>0),
        positive_monotone_projected_mass=bool(np.all(masses>0) and np.all(np.diff(masses,axis=1)>=-1e-7)),
        projected_mass_not_above_total=bool(np.max(masses)<=dm.sum()*(1+1e-12)),
        finite_profiles_and_responses=bool(np.isfinite(masses).all()),
        exact_registered_budget=len(profiles)==25,
        frozen_inputs=all(sha(ROOT/p)==h for p,h in design['input_sha256'].items()),
        source_unchanged=sha(Path(__file__))==design['source_sha256'][Path(__file__).name])
    OUT.mkdir(parents=True,exist_ok=True);artifact=OUT/'profiles.npz'
    np.savez_compressed(artifact,radius_edges_pc=profiles,shell_masses_msun=dm,density_msun_pc3=densities,
        projected_radii_pc=R,projected_mass_msun=masses,displacement_basis=displacements,
        derivative_projected_mass_per_log_displacement=np.asarray(derivatives),labels=np.asarray(labels))
    result=dict(name=NAME,created_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=sha(ROOT/(NAME+'_design.json')),artifact=artifact.relative_to(ROOT).as_posix(),artifact_sha256=sha(artifact),
        background_radius_pc=float(r0[-1]),total_mass_msun=float(dm.sum()),
        finite_difference_sensitivity=metrics,checks=checks,all_checks_passed=all(checks.values()),
        visibility_response_computed=False,radial_mode_selected=False,observed_preference_computed=False,
        interpretation='Physical mass-conserving probes for the next observational response only; no evolution law assigned',
        step2_closed=True,project_complete=False)
    save(path,result);print(json.dumps(result,indent=2),flush=True)
    assert result['all_checks_passed']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);a=p.parse_args()
    if a.action=='freeze':freeze()
    else:run()
