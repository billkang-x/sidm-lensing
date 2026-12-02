"""Spherical NFW profile and aperture-mass interface for phase two.

The profile is an observable-to-halo bridge, not a gravothermal solver. It
fits the two B1938 aperture masses with a projected NFW model, exposes the
resulting density and enclosed projected mass, and provides local elastic
relaxation diagnostics that can be fed by ``microphysics_interface``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from microphysics_interface import MSUN_TO_G, PC_TO_CM, SEC_PER_GYR


G_PC_KMS2_MSUN = 4.300917270e-3


def _g_projected_nfw(x: float) -> float:
    """Dimensionless projected-mass function g(x) for an NFW profile."""
    if x <= 0:
        raise ValueError("x must be positive")
    if abs(x - 1.0) < 1.0e-8:
        return 1.0 + math.log(0.5)
    if x < 1.0:
        root = math.sqrt((1.0 - x) / (1.0 + x))
        return math.log(x / 2.0) + 2.0 * math.atanh(root) / math.sqrt(1.0 - x * x)
    root = math.sqrt((x - 1.0) / (1.0 + x))
    return math.log(x / 2.0) + 2.0 * math.atan(root) / math.sqrt(x * x - 1.0)


def _f_spherical_nfw(x: float) -> float:
    if x <= 0:
        raise ValueError("x must be positive")
    return math.log1p(x) - x / (1.0 + x)


@dataclass(frozen=True)
class NFWProfile:
    """NFW profile with radius in pc and density in Msun/pc^3."""

    rs_pc: float
    rho_s_msun_pc3: float

    def __post_init__(self) -> None:
        if self.rs_pc <= 0 or self.rho_s_msun_pc3 <= 0:
            raise ValueError("rs and rho_s must be positive")

    def density_msun_pc3(self, r_pc: float) -> float:
        if r_pc <= 0:
            raise ValueError("r must be positive")
        x = r_pc / self.rs_pc
        return self.rho_s_msun_pc3 / (x * (1.0 + x) ** 2)

    def spherical_mass_msun(self, r_pc: float) -> float:
        if r_pc <= 0:
            raise ValueError("r must be positive")
        x = r_pc / self.rs_pc
        return 4.0 * math.pi * self.rho_s_msun_pc3 * self.rs_pc**3 * _f_spherical_nfw(x)

    def projected_mass_msun(self, R_pc: float) -> float:
        if R_pc <= 0:
            raise ValueError("R must be positive")
        x = R_pc / self.rs_pc
        return 4.0 * math.pi * self.rho_s_msun_pc3 * self.rs_pc**3 * _g_projected_nfw(x)

    def mean_density_msun_pc3(self, r_pc: float) -> float:
        return self.spherical_mass_msun(r_pc) / ((4.0 / 3.0) * math.pi * r_pc**3)

    def r_delta_pc(self, rho_reference_msun_pc3: float, delta: float = 200.0) -> float:
        """Solve mean density = delta*rho_reference by log-space bisection."""
        if rho_reference_msun_pc3 <= 0 or delta <= 0:
            raise ValueError("reference density and delta must be positive")
        target = delta * rho_reference_msun_pc3
        lo, hi = self.rs_pc * 1.0e-6, self.rs_pc * 1.0e8
        for _ in range(160):
            mid = math.sqrt(lo * hi)
            if self.mean_density_msun_pc3(mid) > target:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    def local_relaxation_time_gyr(
        self,
        r_pc: float,
        sigma_over_m: Callable[[float], float],
        v_km_s: float,
    ) -> float:
        """Local elastic scattering time 1/(rho*(sigma/m)*v)."""
        if v_km_s <= 0:
            raise ValueError("v must be positive")
        rho_g_cm3 = self.density_msun_pc3(r_pc) * MSUN_TO_G / (PC_TO_CM**3)
        rate_s = rho_g_cm3 * sigma_over_m(v_km_s) * v_km_s * 1.0e5
        return 1.0 / rate_s / SEC_PER_GYR


def fit_nfw_from_projected_masses(
    R1_pc: float,
    M1_msun: float,
    R2_pc: float,
    M2_msun: float,
) -> NFWProfile:
    """Fit rs and rho_s to two projected aperture masses."""
    if not (0 < R1_pc < R2_pc and M1_msun > 0 and M2_msun > 0):
        raise ValueError("radii and masses must be positive with R1<R2")
    ratio_target = M1_msun / M2_msun

    def ratio(rs_pc: float) -> float:
        return _g_projected_nfw(R1_pc / rs_pc) / _g_projected_nfw(R2_pc / rs_pc)

    lo, hi = min(R1_pc, R2_pc) * 1.0e-5, max(R1_pc, R2_pc) * 1.0e5
    f_lo, f_hi = ratio(lo) - ratio_target, ratio(hi) - ratio_target
    if f_lo * f_hi > 0:
        raise ValueError("aperture-mass ratio is outside the NFW bracketing range")
    for _ in range(180):
        mid = math.sqrt(lo * hi)
        f_mid = ratio(mid) - ratio_target
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    rs = math.sqrt(lo * hi)
    rho_s = M1_msun / (4.0 * math.pi * rs**3 * _g_projected_nfw(R1_pc / rs))
    return NFWProfile(rs_pc=rs, rho_s_msun_pc3=rho_s)

