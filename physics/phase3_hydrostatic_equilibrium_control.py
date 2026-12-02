"""Independent static Newton control with exact volumes and an updated potential.

It diagnoses initialization/relaxation, not a new calibrated evolution model.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from external_gravothermal_reference import load_profile
from external_local_gravothermal import _hydrostatic_matrix, _relax_once

ROOT=Path(__file__).resolve().parent

def equilibrium_fields(r, r0, rho0, pressure0, mass, mass_norm, scale_norm):
    volume=r**3-np.r_[0.,r[:-1]**3]
    volume0=r0**3-np.r_[0.,r0[:-1]**3]
    if np.any(volume<=0):
        raise ValueError('crossed shells')
    ratio=volume0[:-1]/volume[:-1]
    rho,pressure=rho0.copy(),pressure0.copy()
    rho[:-1]*=ratio
    pressure[:-1]*=ratio**(5./3.)
    mhy=mass+mass_norm*r**3/(r**2+scale_norm**2)**1.5
    mhy[-1]=0.
    matrix,rhs=_hydrostatic_matrix(r,rho,pressure,mhy)
    widths=np.r_[r[1],r[2:]-r[:-2]]
    matrix+=np.diag(3*mass_norm*scale_norm**2*r[:-1]**2/(r[:-1]**2+scale_norm**2)**2.5
                    *(rho[:-1]+rho[1:])*widths)
    # Independent force residual, rather than relying on -rhs.
    pforce=4*r[:-1]**2*(pressure[1:]-pressure[:-1])
    gforce=mhy[:-1]*(rho[:-1]+rho[1:])*widths
    residual=pforce+gforce
    scale=np.abs(pforce)+np.abs(gforce)
    return rho,pressure,matrix,residual,scale

def solve_equilibrium(profile, *, tolerance=1e-10, max_iterations=50):
    r0,rho0,mass,u0=[np.asarray(getattr(profile,k)) for k in ('radii','density','mass','internal_energy')]
    pressure0=(2./3.)*rho0*u0
    r=r0.copy()
    history=[]
    for iteration in range(max_iterations+1):
        rho,pressure,matrix,residual,scale=equilibrium_fields(r,r0,rho0,pressure0,mass,profile.mass_norm,profile.scale_norm)
        local=float(np.max(np.abs(residual)/scale))
        weighted=float(np.sum(np.abs(residual))/np.sum(scale))
        history.append(dict(iteration=iteration,local_relative_residual_max=local,force_weighted_residual=weighted))
        if local<tolerance:
            return r,rho,pressure,history
        if iteration==max_iterations:
            break
        ab=np.zeros((3,len(r)-1))
        ab[0,1:]=np.diag(matrix,1)
        ab[1]=np.diag(matrix)
        ab[2,:-1]=np.diag(matrix,-1)
        delta=solve_banded((1,1),ab,-residual,check_finite=True)
        oldnorm=np.linalg.norm(residual/scale)
        alpha=1.
        accepted=False
        for _ in range(30):
            trial=r.copy()
            trial[:-1]+=alpha*delta
            if np.all(trial>0) and np.all(np.diff(trial)>0):
                _,_,_,trial_residual,_=equilibrium_fields(trial,r0,rho0,pressure0,mass,profile.mass_norm,profile.scale_norm)
                if np.linalg.norm(trial_residual/scale)<(1-1e-4*alpha)*oldnorm:
                    r=trial
                    history[-1]['accepted_damping']=alpha
                    accepted=True
                    break
            alpha*=.5
        if not accepted:
            raise RuntimeError('Newton line search failed')
    raise RuntimeError('static equilibrium did not converge')

def main():
    p=load_profile(ROOT/'external_reference',192)
    r0,rho0,mass,u0=[np.asarray(getattr(p,k)) for k in ('radii','density','mass','internal_energy')]
    pressure0=(2./3.)*rho0*u0
    r,rho,pressure,history=solve_equilibrium(p)
    proxy0=rho0*(r0**3-np.r_[0.,r0[:-1]**3])
    proxy=rho*(r**3-np.r_[0.,r[:-1]**3])
    mass_error=float(np.max(np.abs(proxy[:-1]/proxy0[:-1]-1)))
    entropy_error=float(np.max(np.abs((pressure/rho**(5./3.))[:-1]/(pressure0/rho0**(5./3.))[:-1]-1)))
    legacy=[]
    for passes in (10,20):
        rl,rhol,pl=r0.copy(),rho0.copy(),pressure0.copy()
        mhy=mass+p.mass_norm*r0**3/(r0**2+p.scale_norm**2)**1.5
        mhy[-1]=0.
        for _ in range(passes):
            rl,rhol,pl=_relax_once(rl,rhol,pl,mhy)
        # Evaluate true force using the legacy state itself, not remapped fields.
        current_mhy=mass+p.mass_norm*rl**3/(rl**2+p.scale_norm**2)**1.5
        widths=np.r_[rl[1],rl[2:]-rl[:-2]]
        pf=4*rl[:-1]**2*(pl[1:]-pl[:-1])
        gf=current_mhy[:-1]*(rhol[:-1]+rhol[1:])*widths
        legacy.append(dict(passes=passes,central_density=float(rhol[0]),
            true_local_relative_residual_max=float(np.max(np.abs(pf+gf)/(np.abs(pf)+np.abs(gf)))),
            active_shell_mass_proxy_drift_max=float(np.max(np.abs((rhol*(rl**3-np.r_[0.,rl[:-1]**3]))[:-1]/proxy0[:-1]-1)))))
    checks=dict(force_residual_below_target=history[-1]['local_relative_residual_max']<1e-10,
        active_shell_mass_preserved=mass_error<1e-13,active_shell_adiabat_preserved=entropy_error<1e-13,
        outer_radius_unchanged=bool(r[-1]==r0[-1]),positive_ordered=bool(np.all(np.diff(r)>0) and np.all(rho>0) and np.all(pressure>0)))
    report=dict(status='static_equilibrium_control_passed' if all(checks.values()) else 'failed',
        all_checks_passed=all(checks.values()),production_calibrated=False,checks=checks,
        iterations=len(history)-1,history=history,legacy_controls=legacy,
        active_shell_mass_proxy_drift_max=mass_error,active_shell_adiabat_drift_max=entropy_error,
        outer_reservoir_proxy_relative_change=float(proxy[-1]/proxy0[-1]-1),
        initial_central_density=float(rho0[0]),equilibrium_central_density=float(rho[0]),
        initialization_central_density_relative_change=float(rho[0]/rho0[0]-1),
        state=dict(radii=r.tolist(),density=rho.tolist(),pressure=pressure.tolist(),mass=mass.tolist()),
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
            ('phase3_hydrostatic_equilibrium_control.py','external_local_gravothermal.py')},
        scope='Static no-conduction control. The new equilibrium changes the supplied initial state and is not '
              'used to replace it in the frozen HPC cohort. It conserves active-shell volume mass proxies and '
              'adiabats but retains a fixed outer reservoir. It establishes solver consistency, not a halo formation history.')
    (ROOT/'phase3_hydrostatic_equilibrium_control.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['# 独立静水平衡数值控制','',
        '使用精确体积、绝热压力、更新后的 Plummer 包围质量和非对称三对角 Newton 求解；线搜索维持壳层次序。此实验不导热，结果不替换已冻结 HPC 初态。','',
        f"Newton 迭代 {len(history)-1} 次，最大局部力残差 {history[-1]['local_relative_residual_max']:.5g}；活动壳层质量代理漂移 {mass_error:.5g}，绝热量漂移 {entropy_error:.5g}。",'',
        f"初态中心密度 {rho0[0]:.10g}，静平衡控制 {rho[0]:.10g}（变化 {rho[0]/rho0[0]-1:.6g}）。该变化是离散初态调整，不是物理导热或冷却响应。",'',
        '| 旧弛豫次数 | 中心密度 | 更新外势下的最大局部力残差 | 活动壳层代理漂移 |','|---:|---:|---:|---:|']
    lines += [f"| {d['passes']} | {d['central_density']:.10g} | {d['true_local_relative_residual_max']:.6g} | {d['active_shell_mass_proxy_drift_max']:.6g} |" for d in legacy]
    lines += ['', '这是独立数值一致性证据。旧 10/20 次弛豫相近不能排除共同的外势/几何更新误差；仍须做导热长窗、边界和外部物理基准验证，不能把静态调整解释为微观信号。']
    (ROOT/'phase3_hydrostatic_equilibrium_control.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('state','history','source_sha256')}))
    if not all(checks.values()):
        raise SystemExit(1)

if __name__=='__main__':
    main()
