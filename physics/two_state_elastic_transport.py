"""Elastic angular and Maxwell transport moments of a labelled two-state model.

The gg/ee block is the existing radial Hamiltonian. To specify the missing
mixed sector we ADD the four-state completion
    H = delta*(n_e1+n_e2) - Y(r)*sigma_x(1)*sigma_x(2).
Thus ge/eg has attractive and repulsive Yukawa eigenchannels. This choice
is explicit; it is not implied uniquely by a two-by-two gg/ee potential.
Particles are labelled/distinguishable, with no spin/exchange projection.

The population-weighted elastic v^7 moment is a scalar transport closure.
It is not a derivation of a multi-component Boltzmann conductivity and does
not include the stress relaxation produced by inelastic collisions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy.interpolate import PchipInterpolator
from scipy.special import gammainc, gammaincc

from microphysics_interface import C_KM_S, GEV2_TO_CM2, GEV_TO_G
from nonborn_yukawa_scattering import phase_shifts
from two_state_yukawa_solver import TwoStateYukawaModel, two_state_scattering

CONVENTION="labelled_distinguishable_sigma_x_pair_completion_v1"


@dataclass(frozen=True)
class AngularMoments:
    total_cm2_g: float
    transfer_cm2_g: float
    viscosity_cm2_g: float


def angular_moments(amplitudes: Sequence[complex], mchi_gev: float, incoming_speed_km_s: float) -> AngularMoments:
    """t_l=S_fi,l-delta_fi, with flux normalized S and incoming momentum.

    The difference formulas work for complex absorbing diagonal S as well
    as unit-modulus elastic eigenchannels. Missing higher waves are set to
    zero: convergence in the truncation must be checked separately.
    For inelastic amplitudes these are angular diagnostics, not full
    momentum/energy transport cross sections with unequal outgoing speeds.
    """
    if mchi_gev <= 0.0 or incoming_speed_km_s <= 0.0 or not len(amplitudes):
        raise ValueError("positive mass/speed and nonempty amplitudes required")
    t=np.asarray(amplitudes,dtype=complex)
    if not np.all(np.isfinite(t)):
        raise ValueError("amplitudes must be finite")
    padded=np.pad(t,(0,2))
    ell=np.arange(len(t))
    k=0.5*mchi_gev*incoming_speed_km_s/C_KM_S
    factor=math.pi*GEV2_TO_CM2/(k*k*mchi_gev*GEV_TO_G)
    total=np.sum((2*ell+1)*np.abs(t)**2)
    transfer=np.sum((ell+1)*np.abs(padded[1:-1]-t)**2)
    viscosity=np.sum((ell+1)*(ell+2)/(2*ell+3)*np.abs(padded[2:]-t)**2)
    return AngularMoments(*(float(x*factor) for x in (total,transfer,viscosity)))


def angular_moments_quadrature(amplitudes: Sequence[complex], mchi_gev: float, incoming_speed_km_s: float, n: int=96) -> AngularMoments:
    """Independent direct angular integration of the partial-wave amplitude."""
    x,w=leggauss(n)
    t=np.asarray(amplitudes,dtype=complex)
    intensity=np.abs(legval(x,(2*np.arange(len(t))+1)*t))**2
    k=0.5*mchi_gev*incoming_speed_km_s/C_KM_S
    factor=0.5*math.pi*GEV2_TO_CM2/(k*k*mchi_gev*GEV_TO_G)
    return AngularMoments(*(float(factor*np.sum(w*intensity*weight)) for weight in (np.ones_like(x),1-x,1-x*x)))


@dataclass(frozen=True)
class ElasticTransportRow:
    velocity_relative_km_s: float
    gg: AngularMoments
    ee: AngularMoments
    ge_direct: AngularMoments
    ge_exchange: AngularMoments
    ge_inclusive: AngularMoments
    max_unitarity_residual: float
    maximum_last_two_wave_fraction: float


def elastic_transport_row(model: TwoStateYukawaModel, speed: float, lmax: int=16, **solver_options) -> ElasticTransportRow:
    """All sectors at the SAME incoming relative speed, not total energy."""
    if model.alpha == 0.0:
        z=AngularMoments(0.0,0.0,0.0)
        return ElasticTransportRow(speed,z,z,z,z,z,0.0,0.0)
    ground=two_state_scattering(model,speed,lmax=lmax,**solver_options)
    ee_ground_speed=math.hypot(speed,model.threshold_relative_speed_km_s)
    excited=two_state_scattering(model,ee_ground_speed,lmax=lmax,**solver_options)
    gg=np.array([wave.s_matrix[0,0]-1 for wave in ground.partial_waves])
    ee=np.array([wave.s_matrix[1,1]-1 for wave in excited.partial_waves])
    controls={k:v for k,v in solver_options.items() if k in {"x0","x_match"}}
    controls.setdefault("x_match",40.0)
    attractive=np.exp(2j*np.array(phase_shifts(model.mchi_gev,model.mediator_gev,model.alpha,speed,attractive=True,lmax=lmax,**controls)[:lmax+1]))
    repulsive=np.exp(2j*np.array(phase_shifts(model.mchi_gev,model.mediator_gev,model.alpha,speed,attractive=False,lmax=lmax,**controls)[:lmax+1]))
    direct=0.5*(attractive+repulsive)-1.0
    exchange=0.5*(attractive-repulsive)
    moments=[angular_moments(t,model.mchi_gev,speed) for t in (gg,ee,direct,exchange)]
    inclusive=AngularMoments(*(getattr(moments[2],key)+getattr(moments[3],key) for key in AngularMoments.__dataclass_fields__))
    weights=2*np.arange(lmax+1)+1
    tails=[]
    for a in (gg,ee,direct,exchange):
        terms=weights*np.abs(a)**2
        tails.append(float(sum(terms[-2:])/max(sum(terms),1.0e-300)))
    return ElasticTransportRow(speed,*moments,inclusive,max(ground.max_unitarity_residual,excited.max_unitarity_residual),max(tails))


@dataclass(frozen=True)
class ThermalElasticMoment:
    dispersion_1d_km_s: float
    excited_fraction: float
    gg_effective_cm2_g: float
    ee_effective_cm2_g: float
    ge_effective_cm2_g: float
    mixture_effective_cm2_g: float
    omitted_domain_bound_cm2_g: float


class TwoStateElasticTransport:
    """PCHIP(log v) sigma_V table; no extrapolation or tail renormalization."""
    def __init__(self, model: TwoStateYukawaModel, rows: Sequence[ElasticTransportRow], lmax: int, quadrature_order: int=12):
        self.model=model
        self.rows=tuple(rows)
        self.lmax=lmax
        self.quadrature_order=quadrature_order
        speeds=np.array([r.velocity_relative_km_s for r in rows])
        if len(speeds)<2 or np.any(~np.isfinite(speeds)) or np.any(speeds<=0) or np.any(np.diff(speeds)<=0):
            raise ValueError("at least two finite, increasing positive speed nodes required")
        if not isinstance(lmax,int) or lmax<0 or quadrature_order<2:
            raise ValueError("invalid angular or quadrature truncation")
        values=np.array([[getattr(r,name).viscosity_cm2_g for name in ("gg","ee","ge_inclusive")] for r in rows])
        if not np.all(np.isfinite(values)) or np.any(values<0):
            raise ValueError("elastic moments must be finite and non-negative")
        self._logspeeds=np.log(speeds)
        self._interpolator=PchipInterpolator(self._logspeeds,values,axis=0,extrapolate=False)
        x,w=leggauss(quadrature_order)
        left,right=self._logspeeds[:-1],self._logspeeds[1:]
        lognodes=0.5*(left[:,None]+right[:,None])+0.5*(right-left)[:,None]*x
        self._v=np.exp(lognodes.ravel())
        self._weights=(0.5*(right-left)[:,None]*np.broadcast_to(w,lognodes.shape)).ravel()
        self._sigma=self._interpolator(lognodes.ravel())

    def viscosity_at_relative_speed(self, speed: float) -> tuple[float,float,float]:
        if not math.isfinite(speed) or not self.rows[0].velocity_relative_km_s<=speed<=self.rows[-1].velocity_relative_km_s:
            raise ValueError("relative speed outside elastic transport table")
        return tuple(float(v) for v in self._interpolator(math.log(speed)))

    def evaluate(self, dispersion_1d_km_s: float, excited_fraction: float) -> ThermalElasticMoment:
        s=dispersion_1d_km_s
        f=excited_fraction
        if not math.isfinite(s) or s<=0 or not math.isfinite(f) or not 0<=f<=1:
            raise ValueError("positive finite dispersion and fraction in [0,1] required")
        # v^7 dv = v^8 dlog(v). Analytic all-speed denominator = 768*s^8.
        weight=self._weights*self._v**8*np.exp(-0.25*(self._v/s)**2)
        effective=1.5*np.sum(weight[:,None]*self._sigma,axis=0)/(768*s**8)
        gg,ee,ge=(float(x) for x in effective)
        mixture=(1-f)**2*gg+f*f*ee+2*f*(1-f)*ge
        # |S_ii-1|^2 + sum_j!=i |S_ji|^2 <= 4 for a unitary S.
        # This bounds omitted speed intervals ONLY for retained ell<=lmax.
        mu=0.5*self.model.mchi_gev
        coefficient=6*math.pi*(self.lmax+1)**2*GEV2_TO_CM2*C_KM_S**2/(mu**2*self.model.mchi_gev*GEV_TO_G)
        lo=(self.rows[0].velocity_relative_km_s/(2*s))**2
        hi=(self.rows[-1].velocity_relative_km_s/(2*s))**2
        bound=coefficient*(float(gammainc(3,lo))+float(gammaincc(3,hi)))/(12*s*s)
        if self.model.alpha == 0:
            bound=0.0
        return ThermalElasticMoment(s,f,gg,ee,ge,mixture,bound)

    def to_dict(self) -> dict:
        return {"schema":"two_state_elastic_transport_v1","convention":CONVENTION,"model":asdict(self.model),"lmax":self.lmax,"quadrature_order":self.quadrature_order,"rows":[asdict(row) for row in self.rows],"closure":"elastic-only scalar v7 moment; not full mixture Boltzmann transport","omitted_domain_bound":"retained partial waves only; not a bound on missing higher waves"}

    @classmethod
    def from_dict(cls,payload: dict) -> TwoStateElasticTransport:
        if payload.get("schema")!="two_state_elastic_transport_v1" or payload.get("convention")!=CONVENTION:
            raise ValueError("unsupported elastic table schema or particle convention")
        rows=[]
        for raw in payload["rows"]:
            row=dict(raw)
            for key in ("gg","ee","ge_direct","ge_exchange","ge_inclusive"):
                row[key]=AngularMoments(**row[key])
            rows.append(ElasticTransportRow(**row))
        return cls(TwoStateYukawaModel(**payload["model"]),rows,payload["lmax"],payload["quadrature_order"])
