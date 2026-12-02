"""Positive common-energy interpolation of independent reaction intensities."""
import json
from math import pi,sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legval,leggauss

from microphysics_interface import C_KM_S,GEV2_TO_CM2,GEV_TO_G


class ReactiveAngularKernel:
    def __init__(self,payload):
        if payload.get('schema')!='reactive_flux_regularized_amplitudes_v1' or not payload.get('complete'):
            raise ValueError('a complete supported reactive amplitude reference is required')
        self.signature=payload['signature']; self.model=self.signature['model']
        self.epsilon=np.array([r['epsilon_gev'] for r in payload['rows']])
        if len(self.epsilon)<4 or np.any(~np.isfinite(self.epsilon)) or np.any(self.epsilon<=0) or np.any(np.diff(self.epsilon)<=0):
            raise ValueError('strictly increasing positive common energies required')
        self.logepsilon=np.log(self.epsilon)
        self.amplitudes={d:np.array([np.asarray(r[d+'_real'])+1j*np.asarray(r[d+'_imag']) for r in payload['rows']]) for d in ('up','down')}
        for amplitudes in self.amplitudes.values():
            if amplitudes.shape!=(len(self.epsilon),self.signature['lmax']+1) or np.any(~np.isfinite(amplitudes)):
                raise ValueError('invalid reaction amplitude shape/values')
        self.factor=pi*GEV2_TO_CM2/(self.model['mchi_gev']*GEV_TO_G)
        self._angular_cache={}

    @classmethod
    def from_file(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    @property
    def gap(self):
        return 2*self.model['single_particle_splitting_gev']

    def kT(self,s):
        if not np.isfinite(s) or s<=0:
            raise ValueError('finite positive one-particle dispersion required')
        return self.model['mchi_gev']*(s/C_KM_S)**2

    def angular_rows(self,mu,direction):
        if direction not in ('up','down') or not np.isfinite(mu) or not -1<=mu<=1:
            raise ValueError('up/down and scattering cosine in [-1,1] required')
        key=(float(mu),direction)
        if key not in self._angular_cache:
            coefficients=(2*np.arange(self.signature['lmax']+1)+1)*self.amplitudes[direction]
            self._angular_cache[key]=self.factor*abs(legval(mu,coefficients.T))**2
        return self._angular_cache[key]

    def invariant_weight(self,epsilon,mu,direction):
        if not np.isfinite(epsilon) or not self.epsilon[0]<=epsilon<=self.epsilon[-1]:
            raise ValueError('common energy outside retained reaction angular reference; no extrapolation')
        return float(np.interp(np.log(epsilon),self.logepsilon,self.angular_rows(mu,direction)))

    def cross_section_weight(self,epsilon,mu,direction):
        value=self.invariant_weight(epsilon,mu,direction)
        flux=sqrt(epsilon/(epsilon+self.gap))
        return value*(flux if direction=='up' else 1/flux)

    def kernel(self,s,reference_cm2_g=1000.,*,direction='up',mapped_both=False):
        """Optional reverse mapping uses its independently computed intensity.

        At chemical equilibrium, map reverse events onto forward events:
        K_eff=K_up+(h/g)^2 K_down. Population factor x_g^2 is NOT included.
        This is not setting the two amplitudes equal.
        """
        kt=self.kT(s)
        if direction not in ('up','down') or not np.isfinite(reference_cm2_g) or reference_cm2_g<=0 or (mapped_both and direction!='up'):
            raise ValueError('invalid direction/reference or reverse-only mapped combination')
        def value(g,mu):
            eps=kt*g*g/4-(self.gap if direction=='up' else 0.)
            first=self.cross_section_weight(eps,mu,direction)
            if mapped_both:
                first+=(eps/(eps+self.gap))*self.cross_section_weight(eps,mu,'down')
            return first/reference_cm2_g
        return value

    def relative_speed_rule(self,s,direction='up',order=4,*,stride=1,lower=None,upper=None):
        if direction not in ('up','down') or not isinstance(order,int) or order<2 or not isinstance(stride,int) or stride<1:
            raise ValueError('invalid reaction quadrature settings')
        kt=self.kT(s)
        low=self.epsilon[0] if lower is None else float(lower)
        high=self.epsilon[-1] if upper is None else float(upper)
        if not self.epsilon[0]<=low<high<=self.epsilon[-1]:
            raise ValueError('cropped common domain must be within the reference')
        edges=self.logepsilon[::stride]
        edges=np.r_[np.log(low),edges[(edges>np.log(low))&(edges<np.log(high))],np.log(high)]
        x,w=leggauss(order)
        half=(edges[1:]-edges[:-1])/2; mid=(edges[1:]+edges[:-1])/2
        eps=np.exp((mid[:,None]+half[:,None]*x).ravel())
        dlog=(half[:,None]*np.broadcast_to(w,(len(half),order))).ravel()
        q=(eps+(self.gap if direction=='up' else 0.))/kt
        weight=dlog*(eps/kt)*2*np.sqrt(q)*np.exp(-q)/sqrt(pi)
        return 2*np.sqrt(q),weight

    def dimensionless_rate(self,s,direction='up',reference_cm2_g=1000.,order=12,angular_order=40):
        g,w=self.relative_speed_rule(s,direction,order)
        mu,wm=leggauss(angular_order)
        kernel=self.kernel(s,reference_cm2_g,direction=direction)
        return float(sum(wg*gi*.5*sum(wj*kernel(float(gi),float(mj)) for mj,wj in zip(mu,wm)) for gi,wg in zip(g,w)))
