"""Bounded positive interpolation of retained differential gg scattering.

This is an elastic-only control, not a full two-state collision operator.
The angular differential cross section is interpolated linearly in log speed
between independently recomputed complex partial-wave amplitudes.  Squared
amplitudes are interpolated, rather than interpolating S and then treating it
as a newly unitary scattering matrix.  Values outside the stored domain fail.
"""
from __future__ import annotations

import json
from math import gamma, pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legval, leggauss

from microphysics_interface import C_KM_S, GEV2_TO_CM2, GEV_TO_G


class ElasticGGAngularKernel:
    def __init__(self, payload: dict):
        if payload.get("schema") != "elastic_partial_wave_kernel_v1" or not payload.get("complete"):
            raise ValueError("a complete supported elastic partial-wave kernel is required")
        rows = payload["rows"]
        self.speeds = np.asarray([r["velocity_relative_km_s"] for r in rows], dtype=float)
        self.logspeeds = np.log(self.speeds)
        if len(rows) < 2 or np.any(np.diff(self.speeds) <= 0.0):
            raise ValueError("angular speed nodes must increase")
        self.amplitudes = np.asarray([np.array(r["t_real"]) + 1j*np.array(r["t_imag"]) for r in rows])
        self.lmax = int(payload["signature"]["lmax"])
        self.model = payload["signature"]["model"]
        mass = self.model["mchi_gev"]
        k = 0.5*mass*self.speeds/C_KM_S
        # Average over outgoing solid angle of K=4pi (dSigma/dOmega)/Sigma_ref
        # gives Sigma_total/Sigma_ref.  Use cross section per particle mass.
        self.factors = pi*GEV2_TO_CM2/(k*k*mass*GEV_TO_G)
        self._angular_rows: dict[float, np.ndarray] = {}

    @classmethod
    def from_file(cls, path: str | Path) -> ElasticGGAngularKernel:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def angular_rows(self, mu: float) -> np.ndarray:
        if not np.isfinite(mu) or not -1.0 <= mu <= 1.0:
            raise ValueError("scattering cosine must be in [-1,1]")
        if mu not in self._angular_rows:
            coefficient = (2*np.arange(self.amplitudes.shape[1])+1)*self.amplitudes
            intensity = np.abs(legval(mu, coefficient.T))**2
            self._angular_rows[mu] = self.factors*intensity
        return self._angular_rows[mu]

    def weight_cm2_g(self, speed_km_s: float, mu: float) -> float:
        if not np.isfinite(speed_km_s) or not self.speeds[0] <= speed_km_s <= self.speeds[-1]:
            raise ValueError("speed outside retained differential kernel; no extrapolation")
        return float(np.interp(np.log(speed_km_s), self.logspeeds, self.angular_rows(mu)))

    def dimensionless(self, dispersion_km_s: float, reference_cm2_g: float = 1000.0):
        if not np.isfinite(dispersion_km_s) or dispersion_km_s <= 0.0 or reference_cm2_g <= 0.0:
            raise ValueError("positive dispersion and reference cross section required")
        return lambda g, mu, _phi: self.weight_cm2_g(g*dispersion_km_s, mu)/reference_cm2_g

    def relative_speed_rule(self, dispersion_km_s: float, order: int = 4,
                            stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Integrate each stored log-speed interval without tail renormalization."""
        if order < 2 or stride < 1 or dispersion_km_s <= 0:
            raise ValueError("positive dispersion/stride and order>=2 required")
        x, w = leggauss(order)
        nodes = self.logspeeds[::stride]
        if nodes[-1] != self.logspeeds[-1]:
            nodes = np.append(nodes, self.logspeeds[-1])
        left, right = nodes[:-1, None], nodes[1:, None]
        logs = 0.5*(left+right) + 0.5*(right-left)*x
        v = np.exp(logs.ravel())
        # Force endpoint roundoff inside the retained table only; no physical
        # values outside the domain are sampled by a Gauss rule.
        v = np.clip(v, self.speeds[0], self.speeds[-1])
        g = v/dispersion_km_s
        dlog = (0.5*(right-left)*np.broadcast_to(w, logs.shape)).ravel()
        weight = dlog*g**3*np.exp(-g*g/4)/(2*sqrt(pi))
        return g, weight

    def normalized_viscosity_moment(self, dispersion_km_s: float, power: int,
                                    order: int = 12, angular_order: int = 48) -> float:
        g, wg = self.relative_speed_rule(dispersion_km_s, order)
        mu, wm = leggauss(angular_order)
        sigv = np.zeros_like(g)
        for cosine, weight in zip(mu, wm):
            sigv += 0.5*weight*(1-cosine*cosine)*np.interp(
                np.log(g*dispersion_km_s), self.logspeeds, self.angular_rows(float(cosine)))
        denominator = 2**(power+1)*gamma((power+3)/2)/sqrt(pi)
        return 1.5*float(np.sum(wg*sigv*g**power))/denominator
