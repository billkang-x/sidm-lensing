"""Binary-event primitives for a same-Hamiltonian spatial kinetic benchmark.

These utilities contain no fluid conductivity or phenomenological collision
rate. Angular laws preserve the reference convention: labelled particles,
positive interpolation of intensities, and separately calculated up/down
amplitudes. They are not a DSMC time integrator or an LMFP calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial.legendre import legval

from microphysics_interface import C_KM_S


@dataclass(frozen=True)
class AngularLaw:
    # Each component is prefactor * |sum_l coefficients_l P_l(mu)|^2.
    components: tuple

    @property
    def total_cm2_g(self):
        return float(sum(weight*np.sum(abs(coefficients)**2/(2*np.arange(len(coefficients))+1))
            for weight,coefficients in self.components))

    @property
    def upper_bound_cm2_g(self):
        # |P_l(mu)| <= 1. The positive interpolation keeps this a valid
        # rejection bound without empirical maxima or clipped probabilities.
        return float(sum(weight*np.sum(abs(coefficients))**2
            for weight,coefficients in self.components))

    def weight_cm2_g(self,mu):
        mu=np.asarray(mu,dtype=float)
        if np.any(~np.isfinite(mu)) or np.any(abs(mu)>1):
            raise ValueError('scattering cosine must be in [-1,1]')
        return sum(weight*abs(legval(mu,coefficients))**2
            for weight,coefficients in self.components)

    def sample_cosines(self,rng,count):
        if not isinstance(count,int) or count<0:
            raise ValueError('nonnegative integer sample count required')
        if count==0:
            return np.empty(0)
        bound=self.upper_bound_cm2_g; total=self.total_cm2_g
        if not math.isfinite(bound) or bound<=0 or total<=0:
            raise ValueError('cannot sample a zero or nonfinite channel')
        accepted=[]; remaining=count
        while remaining:
            batch=min(1000000,max(64,math.ceil(1.1*remaining*bound/total)))
            cosine=rng.uniform(-1,1,batch)
            weight=self.weight_cm2_g(cosine)
            if np.max(weight)>bound*(1+2e-13):
                raise RuntimeError('angular rejection bound was exceeded')
            keep=cosine[rng.random(batch)*bound<weight][:remaining]
            accepted.append(keep);remaining-=len(keep)
        return np.concatenate(accepted)


def _interpolated_components(nodes,amplitudes,factors,x,reflect=False):
    if not np.isfinite(x) or not nodes[0]<=x<=nodes[-1]:
        raise ValueError('incoming collision is outside the retained angular support; no extrapolation')
    i=int(np.clip(np.searchsorted(nodes,x,side='right')-1,0,len(nodes)-2))
    w=(math.log(x)-math.log(nodes[i]))/(math.log(nodes[i+1])-math.log(nodes[i]))
    result=[]
    for index,part in ((i,1-w),(i+1,w)):
        ell=np.arange(amplitudes.shape[1])
        coefficients=(2*ell+1)*amplitudes[index]
        if reflect:
            coefficients=coefficients*(-1.)**ell
        result.append((float(part*factors[index]),coefficients))
    return tuple(result)


def elastic_law(kernels,speed_km_s,pair):
    if pair not in ('gg','ee','ge'):
        raise ValueError('unknown elastic pair')
    components=[]
    sectors=(('ge_direct',False),('ge_exchange',True)) if pair=='ge' else ((pair,False),)
    for name,reflect in sectors:
        kernel=kernels.sectors[name]
        components.extend(_interpolated_components(kernel.speeds,kernel.amplitudes,
            kernel.factors,speed_km_s,reflect))
    return AngularLaw(tuple(components))


def reactive_law(kernel,speed_km_s,direction):
    if direction not in ('up','down') or not np.isfinite(speed_km_s) or speed_km_s<=0:
        raise ValueError('positive speed and up/down direction required')
    incoming_energy=kernel.model['mchi_gev']*(speed_km_s/C_KM_S)**2/4
    epsilon=incoming_energy-(kernel.gap if direction=='up' else 0.)
    if direction=='up' and epsilon<=0:
        return AngularLaw(())
    # Subthreshold excitation is exactly zero. Small positive common energy
    # outside the stored table is unresolved and must fail, not be zeroed.
    flux=math.sqrt(epsilon/(epsilon+kernel.gap))
    factor=kernel.factor*(flux if direction=='up' else 1/flux)
    return AngularLaw(_interpolated_components(kernel.epsilon,kernel.amplitudes[direction],
        np.full(len(kernel.epsilon),factor),epsilon))


def collision_channels(elastic,reactive,speed_km_s,species):
    if len(species)!=2 or any(s not in (0,1) for s in species):
        raise ValueError('species must contain two g=0/e=1 labels')
    pair='gg' if species[0]==species[1]==0 else 'ee' if species[0]==species[1]==1 else 'ge'
    result={'elastic':elastic_law(elastic,speed_km_s,pair)}
    if pair!='ge':
        direction='up' if pair=='gg' else 'down'
        law=reactive_law(reactive,speed_km_s,direction)
        if law.total_cm2_g>0:
            result[direction]=law
    return result


def scatter_pair(velocities,species,channel,cosine,azimuth,delta_over_m_c2_km2_s2):
    """Exact equal-mass momentum and kinetic+excitation energy update.

    The tiny excitation rest-mass correction to the inertial particle mass
    is neglected, consistently with the reference nonrelativistic solver.
    """
    v=np.asarray(velocities,dtype=float); labels=np.asarray(species)
    if v.shape!=(2,3) or np.any(~np.isfinite(v)) or labels.shape!=(2,) or np.any((labels!=0)&(labels!=1)):
        raise ValueError('two finite velocities and two supported labels required')
    labels=labels.astype(int)
    if (not np.isfinite(cosine) or abs(cosine)>1 or not np.isfinite(azimuth)
            or not np.isfinite(delta_over_m_c2_km2_s2) or delta_over_m_c2_km2_s2<0):
        raise ValueError('invalid scattering geometry or excitation energy')
    relative=v[0]-v[1]; g=float(np.linalg.norm(relative))
    if g<=0:
        raise ValueError('zero-relative-speed directional event requires a separate rate limit')
    if channel=='elastic':
        g2=g*g
    elif channel=='up' and np.all(labels==0):
        g2=g*g-8*delta_over_m_c2_km2_s2;labels=np.ones(2,dtype=int)
        if g2<0:
            raise ValueError('excitation threshold is closed')
    elif channel=='down' and np.all(labels==1):
        g2=g*g+8*delta_over_m_c2_km2_s2;labels=np.zeros(2,dtype=int)
    else:
        raise ValueError('channel incompatible with incoming species')
    axis=relative/g
    seed=np.eye(3)[int(np.argmin(abs(axis)))]
    e1=np.cross(axis,seed);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    outgoing=math.sqrt(g2)*(cosine*axis+math.sqrt(max(0.,1-cosine*cosine))*(
        math.cos(azimuth)*e1+math.sin(azimuth)*e2))
    center=(v[0]+v[1])/2
    return np.array([center+outgoing/2,center-outgoing/2]),labels


def pair_energy(velocities,species,delta_over_m_c2_km2_s2):
    return .5*float(np.sum(np.asarray(velocities)**2))+delta_over_m_c2_km2_s2*sum(species)
