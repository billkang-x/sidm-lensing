"""Explicit elastic scalar LMFP/SMFP closure; not a mixture kinetic calibration.

q = -rho D grad(u), u = 3 s**2/2.  For cross sections per mass,
D_SMFP = b s/(rho Sigma_5), D_LMFP = a C rho Sigma_p s H**2,
H**2 = s**2/(4 pi G rho), a=4/sqrt(pi).
The harmonic interpolation follows Koda--Shapiro (2011), Eq. (3).
p=3 follows Outmezguine et al. (2023), Eq. (7); p=5 is a distinct
empirical alternative motivated by Yang--Yu (2022), Eq. (4.1).
Neither choice has been calibrated for our labelled, inelastic mixture.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammainc, gammaincc

from microphysics_interface import G_CGS, C_KM_S, GEV2_TO_CM2, GEV_TO_G
from two_state_elastic_transport import ThermalElasticMoment, TwoStateElasticTransport

A_MAXWELL=4/math.sqrt(math.pi)
B_CHAPMAN_ENSKOG=25*math.sqrt(math.pi)/32


@dataclass(frozen=True)
class HeatTransportParameters:
    mode: str = 'legacy_smfp'
    b_smfp: float = B_CHAPMAN_ENSKOG
    c_lmfp: float = 0.6
    lmfp_velocity_power: int = 3

    def __post_init__(self):
        if self.mode not in {'legacy_smfp','smfp','lmfp_smfp'}:
            raise ValueError('unknown heat transport mode')
        if any(not math.isfinite(v) or v<=0 for v in (self.b_smfp,self.c_lmfp)):
            raise ValueError('heat transport coefficients must be finite and positive')
        if self.lmfp_velocity_power not in (3,5):
            raise ValueError('LMFP velocity power must be 3 or 5')


@dataclass(frozen=True)
class ShellTransportCrossSections:
    smfp_cm2_g: tuple[float,...]
    lmfp_cm2_g: tuple[float,...]


def diffusivities_cm2_s(densities: Sequence[float], energies: Sequence[float],
                       cross_sections: ShellTransportCrossSections,
                       parameters: HeatTransportParameters) -> tuple[float,...]:
    """Return one vector shared by the FV heat step and its positivity bound."""
    n=len(densities)
    if any(len(v)!=n for v in (energies,cross_sections.smfp_cm2_g,cross_sections.lmfp_cm2_g)):
        raise ValueError('all heat transport arrays must match shell count')
    result=[]
    for rho,u,sigma5,sigmap in zip(densities,energies,cross_sections.smfp_cm2_g,cross_sections.lmfp_cm2_g):
        if any(not math.isfinite(v) or v<=0 for v in (rho,u)):
            raise ValueError('heat transport needs positive finite density and energy')
        if any(not math.isfinite(v) or v<0 for v in (sigma5,sigmap)):
            raise ValueError('cross sections must be finite and nonnegative')
        if parameters.mode!='lmfp_smfp' and sigma5==0:
            raise ValueError('SMFP-only closure has no collisionless limit')
        if parameters.mode=='lmfp_smfp' and (sigma5==0 or sigmap==0):
            if sigma5!=sigmap:
                raise ValueError('inconsistent zero moments for a common collision kernel')
            result.append(0.0)
            continue
        s=math.sqrt(2*u/3)
        b=1/3 if parameters.mode=='legacy_smfp' else parameters.b_smfp
        smfp=b*s/(rho*sigma5)
        if parameters.mode=='lmfp_smfp':
            lmfp=A_MAXWELL*parameters.c_lmfp*sigmap*s**3/(4*math.pi*G_CGS)
            # Stable parallel sum, including widely separated positive scales.
            low,high=sorted((smfp,lmfp))
            result.append(low/(1+low/high))
        else:
            result.append(smfp)
    if any(not math.isfinite(d) or d<0 for d in result):
        raise ValueError('non-finite heat diffusivity')
    return tuple(result)


class TwoStateHeatMoments:
    """Independent public-table quadrature of normalized p=3/5 moments.

    Sigma_p=(3/2)<(sigma_V/m) v_rel**p>/<v_rel**p>.
    Pair weights are (1-f)^2, f^2, 2 f(1-f). These weights are a
    scalar ansatz, not an inversion of the species collision operator.
    """
    def __init__(self, table: TwoStateElasticTransport, quadrature_order: int|None=None):
        self.table=table
        x,w=leggauss(quadrature_order or table.quadrature_order)
        logs=np.log([r.velocity_relative_km_s for r in table.rows])
        left,right=logs[:-1,None],logs[1:,None]
        nodes=(left+right)/2+(right-left)*x/2
        self.v=np.exp(nodes.ravel())
        self.weights=((right-left)/2*np.broadcast_to(w,nodes.shape)).ravel()
        self.sigma=np.array([table.viscosity_at_relative_speed(float(v)) for v in self.v])

    def evaluate(self,s: float,f: float,p: int) -> ThermalElasticMoment:
        if not math.isfinite(s) or s<=0 or not math.isfinite(f) or not 0<=f<=1 or p not in (3,5):
            raise ValueError('positive dispersion, physical population and p=3/5 required')
        denominator=2**(p+2)*s**(p+3)*math.gamma((p+3)/2)
        weight=self.weights*self.v**(p+3)*np.exp(-0.25*(self.v/s)**2)
        gg,ee,ge=(float(v) for v in 1.5*np.sum(weight[:,None]*self.sigma,axis=0)/denominator)
        mixture=(1-f)**2*gg+f*f*ee+2*f*(1-f)*ge
        model=self.table.model
        coefficient=6*math.pi*(self.table.lmax+1)**2*GEV2_TO_CM2*C_KM_S**2/((0.5*model.mchi_gev)**2*model.mchi_gev*GEV_TO_G)
        lo=(self.table.rows[0].velocity_relative_km_s/(2*s))**2
        hi=(self.table.rows[-1].velocity_relative_km_s/(2*s))**2
        shape=(p+1)/2
        bound=coefficient*(float(gammainc(shape,lo))+float(gammaincc(shape,hi)))/(2*(p+1)*s*s)
        if model.alpha==0:
            bound=0.0
        return ThermalElasticMoment(s,f,gg,ee,ge,mixture,bound)
