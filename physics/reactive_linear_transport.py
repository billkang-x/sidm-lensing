"""Linear, fixed-density energy/composition moment diagnostic near equilibrium.

This combines the equilibrium vector collision response with a common-Maxwell
chemical moment. It is not a full kinetic dispersion relation, a closure for
arbitrary abundances, or a self-gravitating/radiative evolution model.
"""
from math import sqrt
import numpy as np

from reactive_collision_operator import equilibrium_fraction


def thermodynamic_metric(eta):
    """Negative entropy Hessian in z=(delta e/kT0, delta f/sqrt(f0*xg0)).

    Its conjugate forces are (delta log T, sqrt(f0*xg0)*delta(mu_e-mu_g)/kT).
    The response L_E_D therefore acts on this metric, rather than on z itself.
    """
    f=equilibrium_fraction(eta)
    a=eta*sqrt(f*(1-f)); c=1.5
    return np.array([[1/c,-a/c],[-a/c,1+a*a/c]])


def fourier_mode_rates(response,eta,diffusivity_scale_cm2_s,wavenumber_cm_inv,fixed_T_chemical_rate_s):
    """Positive decay rates for a sinusoid in a homogeneous, motionless gas.

    dz/dt=-A z with A=[D0*k^2*L + diag(0,lambda_T)] G.
    lambda_U=lambda_T*cV_eq/(3/2). At small k the slow mode is
    D0*k^2*L_EE/cV_eq. The susceptibility G is required for both statements.
    """
    L=np.asarray(response,dtype=float)
    if (L.shape!=(2,2) or np.any(~np.isfinite(L))
            or not np.allclose(L,L.T,rtol=1e-11,atol=1e-13)
            or np.linalg.eigvalsh(L)[0]<=0):
        raise ValueError('finite symmetric positive Onsager response required')
    D=float(diffusivity_scale_cm2_s); k=float(wavenumber_cm_inv); lam=float(fixed_T_chemical_rate_s)
    if any(not np.isfinite(x) or x<0 for x in (D,k,lam)):
        raise ValueError('nonnegative finite diffusion scale, wavenumber and reaction rate required')
    G=thermodynamic_metric(eta)
    values,vectors=np.linalg.eigh(G)
    root=(vectors*np.sqrt(values))@vectors.T
    f=equilibrium_fraction(eta); cv=1.5+eta*eta*f*(1-f)
    mobility=D*k*k*L+np.diag([0.,lam])
    symmetric=root@mobility@root
    rates=np.linalg.eigvalsh(symmetric)
    if rates[0]<-1e-12*max(rates[-1],1e-300):
        raise RuntimeError('unstable linear thermodynamic mode')
    pure_diffusion=np.linalg.eigvalsh(root@L@root)
    reduced=D*k*k*L[0,0]/cv
    lamU=lam*cv/1.5
    return {'thermodynamic_metric':G.tolist(),
        'decay_matrix_per_s':(mobility@G).tolist(),
        'decay_rates_per_s':rates.tolist(),
        'pure_diffusion_eigenvalues_over_D0':pure_diffusion.tolist(),
        'equilibrium_cv_per_particle_kB':float(cv),
        'fixed_energy_chemical_rate_per_s':float(lamU),
        'fast_equilibrium_heat_decay_rate_per_s':float(reduced),
        'slow_over_fast_equilibrium_heat_rate_minus_one':float(rates[0]/reduced-1) if reduced>0 else None,
        'chemical_over_shortest_pure_diffusion_time':float(D*k*k*pure_diffusion[-1]/lamU) if lamU>0 else None}
