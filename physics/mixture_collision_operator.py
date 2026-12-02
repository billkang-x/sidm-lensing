"""Labelled equal-mass elastic binary-gas heat/diffusion collision bracket.

This is a local SMFP benchmark. gg/ee are elastic diagonal channels and ge
contains direct scattering plus internal-label exchange. The latter must be
mapped to the outgoing *species* axis, K_ge(mu)=K_direct(mu)+K_exchange(-mu).
The full momentum invariant is projected out analytically, without adding a
regularizer. Separate species heat bases and a normalized relative-current
mode then resolve reduced translational heat and composition diffusion.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt
from typing import Callable

import numpy as np

from collision_operator_heat_benchmark import (
    CollisionQuadrature, heat_basis_polynomials, _source_vector,
    _normalized_laguerre, _normalized_legendre, _batch_vector_basis,
)

CentralKernel = Callable[[float, float], float]


@dataclass(frozen=True)
class PairBrackets:
    """Unit-composition pair brackets with a common reference cross section.

    Each species uses [w, w P1,...,w Pn]. gg/ee contain the sum over two
    identical species; ge is ordered [g modes,e modes]. No x_a x_b weights
    have been inserted. The common 1/4 collision bracket is included.
    """
    n_heat: int
    gg: np.ndarray
    ee: np.ndarray
    ge: np.ndarray

    def __post_init__(self):
        if not isinstance(self.n_heat, int) or self.n_heat < 0:
            raise ValueError('nonnegative integer n_heat required')
        m = self.n_heat+1
        for name, shape in (('gg',(m,m)), ('ee',(m,m)), ('ge',(2*m,2*m))):
            value = getattr(self,name)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f'invalid finite pair matrix {name}')
            if not np.allclose(value,value.T,rtol=1e-11,atol=1e-13):
                raise ValueError(f'nonsymmetric pair matrix {name}')

    def restrict(self, n_heat: int):
        if not isinstance(n_heat,int) or not 0 <= n_heat <= self.n_heat:
            raise ValueError('invalid restricted heat dimension')
        m, n = self.n_heat+1, n_heat+1
        selected = np.r_[np.arange(n), m+np.arange(n)]
        return PairBrackets(n_heat,self.gg[:n,:n],self.ee[:n,:n],self.ge[np.ix_(selected,selected)])

    def full_matrix(self, excited_fraction: float):
        f = float(excited_fraction)
        if not np.isfinite(f) or not 0 <= f <= 1:
            raise ValueError('excited fraction must lie in [0,1]')
        m = self.n_heat+1
        matrix = 2*f*(1-f)*self.ge.copy()
        matrix[:m,:m] += (1-f)**2*self.gg
        matrix[m:,m:] += f*f*self.ee
        return matrix


def _weighted_gram(delta, center_weights, angular_weights):
    weighted = delta*np.sqrt(center_weights[:,None]*angular_weights[None,:])[:,:,None,None]
    gram = weighted.transpose(2,0,1,3).reshape(delta.shape[-2],-1)
    return gram@gram.T


def elastic_pair_brackets(n_heat: int, kernels: dict[str,CentralKernel] | None = None,
                          quadrature: CollisionQuadrature | None = None,
                          relative_speed_rule=None) -> PairBrackets:
    """Direct three-dimensional pair quadrature, independent of scalar moments.

    Kernels are central differential weights averaged over outgoing solid
    angle, e.g. K=1 for unit isotropic total cross section. The ge kernel must
    already follow the outgoing ground-state species. Relative-speed weights
    are the unnormalized all-Maxwell probabilities, also on a cropped domain.
    """
    if not isinstance(n_heat,int) or n_heat < 0:
        raise ValueError('nonnegative integer n_heat required')
    polys = (np.array([1.0]),)+(heat_basis_polynomials(n_heat) if n_heat else ())
    quad = quadrature or CollisionQuadrature()
    kernels = kernels or {key: lambda _g,_mu: 1.0 for key in ('gg','ee','ge')}
    if set(kernels) != {'gg','ee','ge'}:
        raise ValueError('exactly gg, ee and species-following ge kernels required')
    v, wv = _normalized_laguerre(quad.radial_order)
    if relative_speed_rule is None:
        gnodes, wg = 2*np.sqrt(v), wv
    else:
        gnodes, wg = (np.asarray(a,dtype=float) for a in relative_speed_rule)
        if (gnodes.ndim != 1 or wg.shape != gnodes.shape or not len(gnodes)
                or np.any(~np.isfinite(gnodes)) or np.any(gnodes<=0)
                or np.any(~np.isfinite(wg)) or np.any(wg<0)):
            raise ValueError('invalid relative-speed rule')
    mu, wm = _normalized_legendre(quad.polar_order)
    outmu, outwm = _normalized_legendre(quad.scattering_polar_order)
    phi = 2*pi*np.arange(quad.azimuth_order)/quad.azimuth_order
    omu = np.repeat(outmu,len(phi))
    ophi = np.tile(phi,len(outmu))
    angular_w = np.repeat(outwm/len(phi),len(phi))
    outunit = np.column_stack((np.sqrt(1-omu*omu)*np.cos(ophi),
                              np.sqrt(1-omu*omu)*np.sin(ophi),omu))
    mag = np.repeat(np.sqrt(v),len(mu))
    cmu = np.tile(mu,len(v))
    centers = np.column_stack((mag*np.sqrt(1-cmu*cmu),np.zeros_like(mag),mag*cmu))
    cw = np.repeat(wv,len(mu))*np.tile(wm,len(v))
    m = len(polys)
    matrices = {'gg':np.zeros((m,m)), 'ee':np.zeros((m,m)), 'ge':np.zeros((2*m,2*m))}
    for g, weight in zip(gnodes,wg):
        gi = np.array([0.,0.,g])
        before_g = _batch_vector_basis(centers+.5*gi,polys)
        before_e = _batch_vector_basis(centers-.5*gi,polys)
        outgoing = g*outunit
        dg = _batch_vector_basis(centers[:,None,:]+.5*outgoing[None,:,:],polys)-before_g[:,None,:,:]
        de = _batch_vector_basis(centers[:,None,:]-.5*outgoing[None,:,:],polys)-before_e[:,None,:,:]
        same = dg+de
        cross = np.concatenate((dg,de),axis=-2)
        for sector in ('gg','ee','ge'):
            kval = np.asarray([kernels[sector](float(g),float(x)) for x in outmu])
            if np.any(~np.isfinite(kval)) or np.any(kval<0):
                raise ValueError('central kernels must be finite and nonnegative')
            if not np.any(kval):
                continue
            aw = angular_w*np.repeat(kval,len(phi))
            matrices[sector] += float(weight*g/12)*_weighted_gram(cross if sector=='ge' else same,cw,aw)
    return PairBrackets(n_heat,**{k:.5*(a+a.T) for k,a in matrices.items()})


def _positive_solve(matrix, source):
    eigen = np.linalg.eigvalsh(matrix)
    if eigen[0] <= 1e-13*max(eigen[-1],1e-300):
        raise np.linalg.LinAlgError('collision matrix has an unremoved null/decoupled mode')
    return np.linalg.solve(matrix,source),eigen


def solve_elastic_mixture(pairs: PairBrackets, excited_fraction: float) -> dict:
    """Return the symmetric reduced heat/diffusion response and constrained b.

    X_T=w(x-5/2); X_D=d_a*w with d_g=-sqrt(f/(1-f)),
    d_e=sqrt((1-f)/f). The physical species current obeys
    J_e/(n*s)=sqrt(f*(1-f))*j_D. Response columns/rows are [T,D].
    b=(2/3)*L_TT is the same D=b*s/(rho*Sigma_ref) convention as the
    single-component audit. L_TT-L_TD^2/L_DD enforces zero species flux;
    L_TT alone holds the conjugate reduced diffusion force at zero.
    """
    f = float(excited_fraction)
    if not np.isfinite(f) or not 0 <= f <= 1:
        raise ValueError('excited fraction must lie in [0,1]')
    n = pairs.n_heat
    if n < 1:
        raise ValueError('at least one heat mode is required for heat/diffusion response')
    m = n+1
    source_h = _source_vector(heat_basis_polynomials(n))
    if f == 0 or f == 1:
        matrix = (pairs.gg if f==0 else pairs.ee)[1:,1:]
        solution,eigen = _positive_solve(matrix,source_h)
        b = (2/3)*float(source_h@solution)
        scalar = (2/3)*source_h[0]**2/matrix[0,0]
        return {'excited_fraction':f,'n_heat_per_species':n,'pure_endpoint':True,
                'b_zero_species_flux':b,'b_zero_reduced_diffusion_force':b,
                'b_scalar_first_sonine':float(scalar),'scalar_enhancement_zero_flux':float(b/scalar-1),
                'onsager_T_D':None,'min_projected_eigenvalue':float(eigen[0])}
    xg = 1-f
    projection = np.zeros((2*m,1+2*n))
    projection[0,0] = -sqrt(f/xg)
    projection[m,0] = sqrt(xg/f)
    projection[1:m,1:n+1] = np.eye(n)/sqrt(xg)
    projection[m+1:,n+1:] = np.eye(n)/sqrt(f)
    full = pairs.full_matrix(f)
    matrix = projection.T@full@projection
    thermal_source = np.r_[0.,sqrt(xg)*source_h,sqrt(f)*source_h]
    diffusion_source = np.r_[1.,np.zeros(2*n)]
    sources = np.column_stack((thermal_source,diffusion_source))
    solution,eigen = _positive_solve(matrix,sources)
    response = sources.T@solution
    schur = response[0,0]-response[0,1]*response[1,0]/response[1,1]
    heat_solution,_ = _positive_solve(matrix[1:,1:],thermal_source[1:])
    constrained_direct = float(thermal_source[1:]@heat_solution)
    common_first = np.zeros(1+2*n)
    common_first[1],common_first[1+n] = sqrt(xg),sqrt(f)
    scalar = (2/3)*float(thermal_source@common_first)**2/float(common_first@matrix@common_first)
    invariant = np.zeros(2*m)
    invariant[0]=invariant[m]=1
    return {
        'excited_fraction':f,'n_heat_per_species':n,'pure_endpoint':False,
        'b_zero_species_flux':float((2/3)*schur),
        'b_zero_reduced_diffusion_force':float((2/3)*response[0,0]),
        'b_scalar_first_sonine':float(scalar),
        'scalar_enhancement_zero_flux':float((2/3)*schur/scalar-1),
        'onsager_T_D':response.tolist(),
        'heat_diffusion_correlation':float(response[0,1]/sqrt(response[0,0]*response[1,1])),
        'zero_flux_schur_vs_direct_relative_error':float(abs(schur/constrained_direct-1)),
        'total_momentum_null_relative_residual':float(np.linalg.norm(full@invariant)/max(np.linalg.norm(full),1e-300)),
        'min_projected_eigenvalue':float(eigen[0]),
        'condition_number':float(eigen[-1]/eigen[0]),
    }


def energy_current_response(response, excited_fraction: float, delta_over_kT: float):
    """Basis/force covariance, not an extra radiative-loss term.

    q_E/(n*kT*s)=j_T+(delta/kT)*sqrt(f*(1-f))*j_D.
    Conjugate forces transform oppositely, so the Onsager matrix is R.T L R.
    Internal label exchange conserves the number of each state per pair.
    """
    f = float(excited_fraction)
    eta = float(delta_over_kT)
    a = np.asarray(response,dtype=float)
    if a.shape!=(2,2) or not np.all(np.isfinite(a)) or not 0<f<1 or not np.isfinite(eta):
        raise ValueError('finite 2x2 response, interior fraction and finite energy gap required')
    transform = np.array([[1.,0.],[eta*sqrt(f*(1-f)),1.]])
    return transform.T@a@transform
