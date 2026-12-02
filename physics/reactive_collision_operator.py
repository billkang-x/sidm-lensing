"""Local equilibrium gg<->ee collision brackets with equal kinetic masses.

Independent reaction directions can be integrated in their own incoming
variables. A caller can instead map the reverse measure onto forward events;
the angular and measure mapping must then be audited separately.
"""
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.special import expit

from collision_operator_heat_benchmark import (
    CollisionQuadrature, heat_basis_polynomials, _source_vector,
    _normalized_laguerre, _normalized_legendre, _batch_vector_basis,
)
from mixture_collision_operator import PairBrackets, _weighted_gram, _positive_solve


def equilibrium_fraction(eta):
    if not np.isfinite(eta) or eta<0:
        raise ValueError('finite nonnegative delta/kT required')
    f=float(expit(-eta))
    if not 0<f<1:
        raise ValueError('equilibrium fraction underflows; use an explicitly controlled pure limit')
    return f


def reaction_speed_rule(eta, direction, order=32):
    """Common u=epsilon/kT Laguerre rule, without tail renormalization."""
    equilibrium_fraction(eta)
    if direction not in ('up','down') or not isinstance(order,int) or order<2:
        raise ValueError('up/down direction and integer order>=2 required')
    u,weight=_normalized_laguerre(order)
    if direction=='up':
        return 2*np.sqrt(u+2*eta),weight*np.sqrt((u+2*eta)/u)*np.exp(-2*eta)
    return 2*np.sqrt(u),weight


def outgoing_speed(g,eta,direction):
    if not np.isfinite(g) or g<=0 or not np.isfinite(eta) or eta<0 or direction not in ('up','down'):
        raise ValueError('finite positive incoming speed, nonnegative gap and up/down required')
    squared=g*g+(-8*eta if direction=='up' else 8*eta)
    if squared<0:
        raise ValueError('subthreshold excitation collision')
    return sqrt(squared)


@dataclass(frozen=True)
class ReactionBracket:
    n_heat: int
    matrix: np.ndarray
    rate_integral: float

    def __post_init__(self):
        if not isinstance(self.n_heat,int) or self.n_heat<0:
            raise ValueError('nonnegative heat dimension required')
        n=2*(self.n_heat+1)
        if (self.matrix.shape!=(n,n) or not np.all(np.isfinite(self.matrix))
                or not np.allclose(self.matrix,self.matrix.T,rtol=1e-11,atol=1e-13)
                or not np.isfinite(self.rate_integral) or self.rate_integral<0):
            raise ValueError('invalid finite symmetric reaction bracket')

    def restrict(self,n_heat):
        if not isinstance(n_heat,int) or not 0<=n_heat<=self.n_heat:
            raise ValueError('invalid heat restriction')
        old,new=self.n_heat+1,n_heat+1
        take=np.r_[np.arange(new),old+np.arange(new)]
        return ReactionBracket(n_heat,self.matrix[np.ix_(take,take)],self.rate_integral)


def reaction_bracket(n_heat,eta,kernel,*,direction='up',quadrature=None,relative_speed_rule=None):
    """One reaction direction, including 1/4 bracket and 1/3 vector average.

    Returns a matrix BEFORE population x_initial^2. The central kernel uses
    unit-solid-angle-average weights, just as the existing elastic benchmark.
    Rate_integral is <g K>, before population weights and reference units.
    """
    equilibrium_fraction(eta)
    if not isinstance(n_heat,int) or n_heat<0 or direction not in ('up','down'):
        raise ValueError('nonnegative heat dimension and up/down required')
    quad=quadrature or CollisionQuadrature()
    polys=(np.array([1.]),)+(heat_basis_polynomials(n_heat) if n_heat else ())
    v,wv=_normalized_laguerre(quad.radial_order)
    gn,wg=(reaction_speed_rule(eta,direction,quad.radial_order) if relative_speed_rule is None
           else (np.asarray(a,dtype=float) for a in relative_speed_rule))
    if (gn.ndim!=1 or gn.shape!=wg.shape or not len(gn) or np.any(~np.isfinite(gn))
            or np.any(gn<=0) or np.any(~np.isfinite(wg)) or np.any(wg<0)):
        raise ValueError('invalid unnormalized relative Maxwell quadrature')
    mu,wm=_normalized_legendre(quad.polar_order)
    om,ow=_normalized_legendre(quad.scattering_polar_order)
    phi=2*pi*np.arange(quad.azimuth_order)/quad.azimuth_order
    omu=np.repeat(om,len(phi)); ophi=np.tile(phi,len(om))
    aw=np.repeat(ow/len(phi),len(phi))
    unit=np.column_stack((np.sqrt(1-omu*omu)*np.cos(ophi),np.sqrt(1-omu*omu)*np.sin(ophi),omu))
    mag=np.repeat(np.sqrt(v),len(mu)); cmu=np.tile(mu,len(v))
    centers=np.column_stack((mag*np.sqrt(1-cmu*cmu),np.zeros_like(mag),mag*cmu))
    cw=np.repeat(wv,len(mu))*np.tile(wm,len(v))
    m=len(polys); matrix=np.zeros((2*m,2*m)); rate=0.
    for g,weight in zip(gn,wg):
        h=outgoing_speed(float(g),eta,direction)
        kval=np.asarray([kernel(float(g),float(x)) for x in om])
        if np.any(~np.isfinite(kval)) or np.any(kval<0):
            raise ValueError('finite nonnegative differential reaction kernel required')
        if not np.any(kval) or weight==0:
            continue
        incoming=np.array([0.,0.,float(g)])
        before=_batch_vector_basis(centers+.5*incoming,polys)+_batch_vector_basis(centers-.5*incoming,polys)
        out=h*unit
        after=(_batch_vector_basis(centers[:,None,:]+.5*out[None,:,:],polys)
               +_batch_vector_basis(centers[:,None,:]-.5*out[None,:,:],polys))
        before=np.broadcast_to(before[:,None,:,:],after.shape)
        delta=(np.concatenate((-before,after),axis=-2) if direction=='up'
               else np.concatenate((after,-before),axis=-2))
        matrix+=float(weight*g/12)*_weighted_gram(delta,cw,aw*np.repeat(kval,len(phi)))
        rate+=float(weight*g*np.dot(ow,kval))
    return ReactionBracket(n_heat,.5*(matrix+matrix.T),rate)


def chemical_moment_rate(up_rate,down_rate,eta):
    """Fixed-temperature moment counting check, not a full kinetic eigenrate."""
    f=equilibrium_fraction(eta); xg=1-f
    if any(not np.isfinite(k) or k<0 for k in (up_rate,down_rate)):
        raise ValueError('finite nonnegative direction rates required')
    return {'equilibrium_fraction':f,
            'scalar_dirichlet':(xg*xg*up_rate+f*f*down_rate)/(f*xg),
            'abundance_jacobian_rate':2*(xg*up_rate+f*down_rate),
            'canonical_geometric_rate':2*sqrt(up_rate*down_rate)}


def solve_reactive_equilibrium(pairs:PairBrackets,reaction_matrix,eta,*,reaction_scale=1.):
    """Solve the chemical-equilibrium energy source; reaction already weighted.

    Matrix is in the full species basis and includes both reaction directions
    and their equilibrium populations. reaction_scale=0 changes the operator
    while retaining the SAME energy source and force convention.
    """
    f=equilibrium_fraction(eta); xg=1-f
    if not np.isfinite(reaction_scale) or reaction_scale<0 or pairs.n_heat<1:
        raise ValueError('nonnegative reaction scale and at least one heat mode required')
    reaction=np.asarray(reaction_matrix,dtype=float)
    m=pairs.n_heat+1; n=pairs.n_heat
    if reaction.shape!=(2*m,2*m) or not np.all(np.isfinite(reaction)) or not np.allclose(reaction,reaction.T,rtol=1e-11,atol=1e-13):
        raise ValueError('finite symmetric reaction matrix in the same species basis required')
    tolerance=1e-11*max(float(np.linalg.norm(reaction)),1e-300)
    if np.linalg.eigvalsh(reaction)[0]<-tolerance:
        raise ValueError('reaction bracket is not positive semidefinite')
    full=pairs.full_matrix(f)+reaction_scale*reaction
    invariant=np.zeros(2*m); invariant[0]=invariant[m]=1.
    if np.linalg.norm(full@invariant)>1e-10*max(np.linalg.norm(full),1e-300):
        raise ValueError('reaction matrix violates total momentum conservation')
    project=np.zeros((2*m,1+2*n))
    project[0,0]=-sqrt(f/xg); project[m,0]=sqrt(xg/f)
    project[1:m,1:n+1]=np.eye(n)/sqrt(xg)
    project[m+1:,n+1:]=np.eye(n)/sqrt(f)
    matrix=project.T@full@project
    sh=_source_vector(heat_basis_polynomials(n))
    thermal=np.r_[0.,sqrt(xg)*sh,sqrt(f)*sh]
    diffusion=np.r_[1.,np.zeros(2*n)]
    energy=thermal+eta*sqrt(f*xg)*diffusion
    sources=np.column_stack((thermal,diffusion,energy))
    solution,eigen=_positive_solve(matrix,sources)
    response=sources.T@solution
    # j_E=j_T+eta sqrt(f*xg) j_D at zero energy-conjugate diffusion force.
    translational=float(thermal@solution[:,2])
    internal=float(eta*sqrt(f*xg)*diffusion@solution[:,2])
    cv=1.5+eta*eta*f*xg
    return {'eta':float(eta),'excited_fraction':f,'n_heat_per_species':n,
            'reaction_scale':float(reaction_scale),
            'equilibrium_cv_per_particle_kB':float(cv),
            'conductivity_response_L_EE':float(response[2,2]),
            'b_temperature_diffusivity_fixed_density_equilibrium':float(response[2,2]/cv),
            # b_energy uses the historical kinetic-cv normalization only.
            'b_energy_chemical_equilibrium':float((2/3)*response[2,2]),
            'b_translational_zero_reduced_diffusion_force':float((2/3)*response[0,0]),
            'b_zero_species_flux_diagnostic':float((2/3)*(response[0,0]-response[0,1]*response[1,0]/response[1,1])),
            'onsager_T_D':response[:2,:2].tolist(),
            'onsager_E_D':response[np.ix_([2,1],[2,1])].tolist(),
            'energy_response_translational_part':translational,
            'energy_response_internal_part':internal,
            'energy_flux_decomposition_relative_residual':float(abs((translational+internal)/response[2,2]-1)),
            'min_projected_eigenvalue':float(eigen[0]),
            'condition_number':float(eigen[-1]/eigen[0]),
            'total_momentum_null_relative_residual':float(np.linalg.norm(full@invariant)/max(np.linalg.norm(full),1e-300))}
