"""Pre-evolution shell diagnostics for the B1938 NFW initial condition.

This module deliberately stops before updating rho(r,t). It computes the
192-shell elastic optical-depth and cooling-time controls that a gravothermal
solver must consume. Keeping this stage explicit prevents a local collision
time from being mislabeled as a global collapse time.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from halo_profile_interface import G_PC_KMS2_MSUN, NFWProfile
from microphysics_interface import (
    MSUN_TO_G,
    PC_TO_CM,
    cooling_time_gyr_from_qcool,
    sigma_eff_elastic,
    YukawaVelocityModel,
)


def logspace(lo: float, hi: float, n: int) -> list[float]:
    return [10.0 ** (math.log10(lo) + i * (math.log10(hi) - math.log10(lo)) / (n - 1)) for i in range(n)]


@dataclass(frozen=True)
class ShellDiagnostic:
    r_pc: float
    rho_msun_pc3: float
    mass_msun: float
    vcirc_km_s: float
    v0_km_s: float
    sigma_eff_cm2_g: float
    t_relax_gyr: float
    optical_depth_at_age: float
    t_cool_gyr: float


def compute_shell_diagnostics(
    profile: NFWProfile,
    model: YukawaVelocityModel,
    r_min_pc: float,
    r_max_pc: float,
    n_shells: int,
    age_gyr: float,
    v_star_km_s: float,
    epsilon_emit: float,
    qcool: Callable[[float], float] | None = None,
) -> list[ShellDiagnostic]:
    """Compute elastic and cooling controls on a logarithmic shell grid."""
    if r_min_pc <= 0 or r_max_pc <= r_min_pc or n_shells < 2 or age_gyr <= 0:
        raise ValueError("invalid shell range, count, or age")
    radii = logspace(r_min_pc, r_max_pc, n_shells)
    if qcool is None:
        qcool = lambda v: (epsilon_emit * model.sigma_over_m(v) / 2.0) if v >= v_star_km_s else 0.0
    shells: list[ShellDiagnostic] = []
    for r_pc in radii:
        mass = profile.spherical_mass_msun(r_pc)
        vcirc = math.sqrt(G_PC_KMS2_MSUN * mass / r_pc)
        v0 = max(vcirc / math.sqrt(2.0), 1.0e-5)
        sigma_eff = sigma_eff_elastic(model, v0)
        t_relax = profile.local_relaxation_time_gyr(r_pc, model.sigma_over_m, max(v0, 1.0e-5))
        tcool = cooling_time_gyr_from_qcool(
            profile.density_msun_pc3(r_pc) * MSUN_TO_G / (PC_TO_CM**3),
            v0,
            qcool,
        )
        shells.append(
            ShellDiagnostic(
                r_pc=r_pc,
                rho_msun_pc3=profile.density_msun_pc3(r_pc),
                mass_msun=mass,
                vcirc_km_s=vcirc,
                v0_km_s=v0,
                sigma_eff_cm2_g=sigma_eff,
                t_relax_gyr=t_relax,
                optical_depth_at_age=age_gyr / t_relax,
                t_cool_gyr=tcool,
            )
        )
    return shells
