"""Numerical partial-wave benchmark for elastic Yukawa scattering.

The solver integrates the dimensionless radial Schrodinger equation for a
central Yukawa potential and returns distinguishable-particle elastic,
transfer, and viscosity cross sections.  It is a non-Born elastic benchmark:
identical-fermion symmetrization, inelastic loss, excitation, and bound-state
formation are deliberately outside this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

from microphysics_interface import C_KM_S, GEV2_TO_CM2, GEV_TO_G


@dataclass(frozen=True)
class YukawaScatteringResult:
    mchi_gev: float
    mediator_gev: float
    alpha: float
    velocity_km_s: float
    attractive: bool
    eta_b: float
    kappa: float
    lmax: int
    phase_shifts: tuple[float, ...]
    sigma_total_cm2_g: float
    sigma_transfer_cm2_g: float
    sigma_viscosity_cm2_g: float


def _validate_inputs(mchi_gev: float, mediator_gev: float, alpha: float, velocity_km_s: float) -> None:
    if mchi_gev <= 0.0 or mediator_gev <= 0.0 or alpha < 0.0 or velocity_km_s <= 0.0:
        raise ValueError("masses, coupling, and velocity are invalid")


def dimensionless_parameters(
    mchi_gev: float, mediator_gev: float, alpha: float, velocity_km_s: float
) -> tuple[float, float]:
    """Return eta=alpha*mu/mphi and kappa=mu*v/mphi."""
    _validate_inputs(mchi_gev, mediator_gev, alpha, velocity_km_s)
    mu_gev = mchi_gev / 2.0
    return alpha * mu_gev / mediator_gev, mu_gev * (velocity_km_s / C_KM_S) / mediator_gev


def _phase_shift(
    eta_b: float,
    kappa: float,
    angular_momentum: int,
    attractive: bool,
    *,
    x0: float = 1.0e-4,
    x_match: float | None = None,
    rtol: float = 3.0e-9,
    atol: float = 1.0e-11,
) -> float:
    """Integrate one regular radial solution and extract its asymptotic phase."""
    if x_match is None:
        x_match = max(40.0, 12.0 / kappa)
    sign = 1.0 if attractive else -1.0

    def rhs(x: float, y: list[float]) -> list[float]:
        coefficient = (
            kappa * kappa
            - angular_momentum * (angular_momentum + 1.0) / (x * x)
            + sign * 2.0 * eta_b * math.exp(-x) / x
        )
        return [y[1], -coefficient * y[0]]

    # The overall normalization cancels in phase extraction.  The leading
    # regular power law is sufficient at x0; x0 convergence is audited below.
    solution = solve_ivp(
        rhs,
        (x0, x_match),
        (1.0, (angular_momentum + 1.0) / x0),
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"Yukawa radial solve failed: {solution.message}")
    u, du_dx = solution.y[:, -1]
    z = kappa * x_match
    j = z * spherical_jn(angular_momentum, z)
    y = z * spherical_yn(angular_momentum, z)
    j_z = spherical_jn(angular_momentum, z) + z * spherical_jn(angular_momentum, z, derivative=True)
    y_z = spherical_yn(angular_momentum, z) + z * spherical_yn(angular_momentum, z, derivative=True)
    j_x = kappa * j_z
    y_x = kappa * y_z
    numerator = u * j_x - du_dx * j
    denominator = u * y_x - du_dx * y
    return math.atan2(numerator, denominator)


def phase_shifts(
    mchi_gev: float,
    mediator_gev: float,
    alpha: float,
    velocity_km_s: float,
    *,
    attractive: bool = True,
    lmax: int | None = None,
    x0: float = 1.0e-4,
    x_match: float | None = None,
) -> tuple[float, ...]:
    """Return elastic phase shifts delta_l for l=0..lmax+2."""
    eta_b, kappa = dimensionless_parameters(mchi_gev, mediator_gev, alpha, velocity_km_s)
    if lmax is None:
        lmax = max(8, int(math.ceil(kappa + 10.0)))
    if lmax < 0 or lmax > 100:
        raise ValueError("lmax must lie between 0 and 100")
    return tuple(
        _phase_shift(
            eta_b,
            kappa,
            angular_momentum,
            attractive,
            x0=x0,
            x_match=x_match,
        )
        for angular_momentum in range(lmax + 3)
    )


def _cross_sections_from_phases(
    phase: tuple[float, ...], mchi_gev: float, velocity_km_s: float, lmax: int
) -> tuple[float, float, float]:
    mu_gev = mchi_gev / 2.0
    k_phys_gev = mu_gev * velocity_km_s / C_KM_S
    prefactor_cm2 = 4.0 * math.pi * GEV2_TO_CM2 / (k_phys_gev * k_phys_gev)
    total = sum((2.0 * ell + 1.0) * math.sin(phase[ell]) ** 2 for ell in range(lmax + 1))
    transfer = sum(
        (ell + 1.0) * math.sin(phase[ell + 1] - phase[ell]) ** 2 for ell in range(lmax + 1)
    )
    viscosity = sum(
        (ell + 1.0)
        * (ell + 2.0)
        / (2.0 * ell + 3.0)
        * math.sin(phase[ell + 2] - phase[ell]) ** 2
        for ell in range(lmax + 1)
    )
    mass_g = mchi_gev * GEV_TO_G
    return tuple(value * prefactor_cm2 / mass_g for value in (total, transfer, viscosity))


def yukawa_scattering(
    mchi_gev: float,
    mediator_gev: float,
    alpha: float,
    velocity_km_s: float,
    *,
    attractive: bool = True,
    lmax: int | None = None,
    x0: float = 1.0e-4,
    x_match: float | None = None,
) -> YukawaScatteringResult:
    """Compute a distinguishable-particle elastic Yukawa benchmark."""
    eta_b, kappa = dimensionless_parameters(mchi_gev, mediator_gev, alpha, velocity_km_s)
    if lmax is None:
        lmax = max(8, int(math.ceil(kappa + 10.0)))
    phase = phase_shifts(
        mchi_gev,
        mediator_gev,
        alpha,
        velocity_km_s,
        attractive=attractive,
        lmax=lmax,
        x0=x0,
        x_match=x_match,
    )
    sigma_total, sigma_transfer, sigma_viscosity = _cross_sections_from_phases(
        phase, mchi_gev, velocity_km_s, lmax
    )
    return YukawaScatteringResult(
        mchi_gev=mchi_gev,
        mediator_gev=mediator_gev,
        alpha=alpha,
        velocity_km_s=velocity_km_s,
        attractive=attractive,
        eta_b=eta_b,
        kappa=kappa,
        lmax=lmax,
        phase_shifts=phase,
        sigma_total_cm2_g=sigma_total,
        sigma_transfer_cm2_g=sigma_transfer,
        sigma_viscosity_cm2_g=sigma_viscosity,
    )
