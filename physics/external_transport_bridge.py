"""Dimensionless transport-law bridge for the external gravothermal profile.

This module compares constitutive diffusivity shapes only.  It does not run a
halo evolution or identify the external phenomenological conductivity with the
local particle model.  The physical scale is chosen so that one local
viscosity moment matches the external ``sigma_hat`` at a pivot shell; an
overall luminosity normalization is then profiled out in the shape fit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

from external_gravothermal_reference import ReferenceProfile
from heat_transport_closure import A_MAXWELL, B_CHAPMAN_ENSKOG, TwoStateHeatMoments
from microphysics_interface import G_CGS, KM_S_TO_CM_S, PC_TO_CM
from two_state_elastic_transport import TwoStateElasticTransport


@dataclass(frozen=True)
class ExternalTransportLaw:
    a: float = 2.257
    b: float = 1.385
    c: float = 0.753
    sigma_hat: float = 0.5

    def diffusivity(self, rho: float, speed: float) -> float:
        denominator = self.a * self.c * self.sigma_hat**2 * rho * speed**2 + self.b
        return self.a * self.b * self.c * self.sigma_hat * speed**3 / denominator


@dataclass(frozen=True)
class DimensionlessScale:
    velocity_scale_km_s: float
    radius_scale_pc: float
    density_scale_g_cm3: float
    column_scale_g_cm2: float
    pivot_sigma_cm2_g: float
    pivot_shell: int


def external_speed(profile: ReferenceProfile) -> tuple[float, ...]:
    return tuple(math.sqrt(2.0 * u / 3.0) for u in profile.internal_energy)


def external_diffusivity(profile: ReferenceProfile, law: ExternalTransportLaw) -> tuple[float, ...]:
    return tuple(law.diffusivity(rho, speed) for rho, speed in zip(profile.density, external_speed(profile)))


def source_luminosity(profile: ReferenceProfile, law: ExternalTransportLaw) -> tuple[float, ...]:
    """Reproduce the source-code conductivity expression from the profile."""
    speed = external_speed(profile)
    result = [0.0] * profile.shell_count
    for index in range(profile.shell_count - 1):
        if index == 0:
            gradient = (profile.internal_energy[1] - profile.internal_energy[0]) / profile.radii[1]
            radius_factor = profile.radii[0] ** 2
        else:
            gradient = (profile.internal_energy[index + 1] - profile.internal_energy[index]) / (
                profile.radii[index + 1] - profile.radii[index - 1]
            )
            radius_factor = profile.radii[index] ** 2
        term = law.diffusivity(profile.density[index], speed[index]) * profile.density[index]
        term += law.diffusivity(profile.density[index + 1], speed[index + 1]) * profile.density[index + 1]
        result[index] = -radius_factor * gradient * term
    return tuple(result)


def _pivot_sigma(moments: TwoStateHeatMoments, speed_km_s: float, p: int) -> float:
    return moments.evaluate(speed_km_s, 0.0, p).mixture_effective_cm2_g


def make_dimensionless_scale(
    profile: ReferenceProfile,
    moments: TwoStateHeatMoments,
    velocity_scale_km_s: float,
    *,
    pivot_fraction: float = 0.5,
    pivot_p: int = 5,
) -> DimensionlessScale:
    if not math.isfinite(velocity_scale_km_s) or velocity_scale_km_s <= 0.0:
        raise ValueError("velocity scale must be positive and finite")
    if not 0.0 < pivot_fraction < 1.0 or pivot_p not in (3, 5):
        raise ValueError("invalid pivot configuration")
    mass_fraction = tuple(value / profile.mass[-1] for value in profile.mass)
    pivot_shell = min(range(profile.shell_count), key=lambda index: abs(mass_fraction[index] - pivot_fraction))
    speed_phys = velocity_scale_km_s * external_speed(profile)[pivot_shell]
    pivot_sigma = _pivot_sigma(moments, speed_phys, pivot_p)
    column = 0.5 / pivot_sigma
    velocity_cgs = velocity_scale_km_s * KM_S_TO_CM_S
    radius_cm = velocity_cgs**2 / (4.0 * math.pi * G_CGS * column)
    radius_pc = radius_cm / PC_TO_CM
    density = column / radius_cm
    return DimensionlessScale(
        velocity_scale_km_s=velocity_scale_km_s,
        radius_scale_pc=radius_pc,
        density_scale_g_cm3=density,
        column_scale_g_cm2=column,
        pivot_sigma_cm2_g=pivot_sigma,
        pivot_shell=pivot_shell,
    )


def local_dimensionless_diffusivity(
    profile: ReferenceProfile,
    table: TwoStateElasticTransport,
    moments: TwoStateHeatMoments,
    scale: DimensionlessScale,
    *,
    c_lmfp: float,
    velocity_power: int,
    b_smfp: float = B_CHAPMAN_ENSKOG,
) -> tuple[float, ...]:
    if not math.isfinite(c_lmfp) or c_lmfp <= 0.0 or velocity_power not in (3, 5):
        raise ValueError("invalid local closure parameters")
    result = []
    for rho_norm, speed_norm in zip(profile.density, external_speed(profile)):
        speed_phys = scale.velocity_scale_km_s * speed_norm
        speed_cgs = speed_phys * KM_S_TO_CM_S
        rho_phys = rho_norm * scale.density_scale_g_cm3
        p3 = _pivot_sigma(moments, speed_phys, 3)
        p5 = _pivot_sigma(moments, speed_phys, 5)
        sigma_lmfp = p3 if velocity_power == 3 else p5
        smfp = b_smfp * speed_cgs / (rho_phys * p5)
        lmfp = A_MAXWELL * c_lmfp * sigma_lmfp * speed_cgs**3 / (4.0 * math.pi * G_CGS)
        physical = smfp * lmfp / (smfp + lmfp)
        dimensionless = physical / (scale.radius_scale_pc * PC_TO_CM * speed_cgs / speed_norm)
        result.append(dimensionless)
    return tuple(result)


def profiled_log_shape_residual(
    reference: Sequence[float], local: Sequence[float], mass_fraction: Sequence[float], *, inner_max: float = 0.05
) -> dict[str, float]:
    if len(reference) != len(local) or len(reference) != len(mass_fraction):
        raise ValueError("shape arrays must have equal lengths")
    if any(value <= 0.0 for value in tuple(reference) + tuple(local)):
        raise ValueError("shape arrays must be positive")
    log_ratios = tuple(math.log(a / b) for a, b in zip(reference, local))
    offset = sum(log_ratios) / len(log_ratios)
    corrected = tuple(value - offset for value in log_ratios)
    inner = tuple(value for value, fraction in zip(corrected, mass_fraction) if fraction <= inner_max)
    outer = tuple(value for value, fraction in zip(corrected, mass_fraction) if fraction > inner_max)
    rms = lambda values: math.sqrt(sum(value * value for value in values) / len(values))
    return {
        "profiled_log_normalization": offset,
        "all_log_rms": rms(corrected),
        "inner_log_rms": rms(inner),
        "outer_log_rms": rms(outer),
        "all_max_abs_log": max(abs(value) for value in corrected),
    }
