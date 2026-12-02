"""Measurement averaging controls for UV FITS IFs.

Uniform rectangular passbands are a controlled approximation. Actual channel
flags/passband weights must be recovered before using it for GM068 inference.
"""
import math
from typing import Callable
import numpy as np

def frequency_averaged_visibility(predictor: Callable[[float,float,float,float],complex],
        uvw_seconds,frequency_hz,bandwidth_hz,*,quadrature_nodes=24):
    """Average V(nu,u(nu),v(nu),w(nu)) over a uniform full-width passband.

    predictor arguments are (frequency_Hz,u_wavelengths,v_wavelengths,w_wavelengths).
    The UV FITS delay coordinates remain fixed during this frequency integral.
    """
    coords=tuple(float(x) for x in uvw_seconds)
    if (len(coords)!=3 or not all(math.isfinite(x) for x in coords)
        or not math.isfinite(frequency_hz) or frequency_hz<=0
        or not math.isfinite(bandwidth_hz) or bandwidth_hz<0
        or frequency_hz-bandwidth_hz/2<=0
        or not isinstance(quadrature_nodes,int) or quadrature_nodes<2):
        raise ValueError('Invalid averaging coordinates, frequency or quadrature')
    if bandwidth_hz==0:
        frequencies,weights=np.array([frequency_hz]),np.array([1.])
    else:
        nodes,weights=np.polynomial.legendre.leggauss(quadrature_nodes)
        frequencies=frequency_hz+.5*bandwidth_hz*nodes
        weights=weights/2
    value=0j
    for freq,weight in zip(frequencies,weights):
        sample=complex(predictor(float(freq),*(float(freq)*c for c in coords)))
        if not (math.isfinite(sample.real) and math.isfinite(sample.imag)):
            raise ValueError('Non-finite visibility prediction')
        value+=float(weight)*sample
    return value

def flat_spectrum_point_visibility(l,m,*,flux=1.):
    """A point in direction-cosine coordinates, including the w phase."""
    if not all(math.isfinite(x) for x in (l,m,flux)) or l*l+m*m>=1 or flux<=0:
        raise ValueError('Invalid point source')
    # Stable n-1 for small astronomical offsets.
    nminus1=-(l*l+m*m)/(1+math.sqrt(1-l*l-m*m))
    def predictor(frequency_hz,u,v,w):
        phase=-2*math.pi*(u*l+v*m+w*nminus1)
        return flux*complex(math.cos(phase),math.sin(phase))
    return predictor

def analytic_averaged_point_visibility(uvw_seconds,frequency_hz,bandwidth_hz,l,m,*,flux=1.):
    predictor=flat_spectrum_point_visibility(l,m,flux=flux)
    coords=tuple(uvw_seconds)
    nminus1=-(l*l+m*m)/(1+math.sqrt(1-l*l-m*m))
    delay=coords[0]*l+coords[1]*m+coords[2]*nminus1
    center=predictor(frequency_hz,*(frequency_hz*c for c in coords))
    return center*float(np.sinc(bandwidth_hz*delay))
