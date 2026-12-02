"""Unified microphysics interface for the SIDM lensing project.

The module provides a first, reproducible bridge between the two papers:

* a normalized Born-Yukawa velocity shape for sigma/m;
* the v^7 thermal average used by the elastic gravothermal mapping;
* a Maxwell relative-speed average for collision/cooling moments;
* an explicit energy-fraction cooling surrogate that will later be replaced
  by the exact vector/scalar emission kernels from the second paper.

All velocities are supplied in km/s, cross sections per mass in cm^2/g,
densities in g/cm^3, and returned cooling rates in erg/g/s.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable


KM_S_TO_CM_S = 1.0e5
GEV_TO_G = 1.78266192e-24
MSUN_TO_G = 1.98847e33
PC_TO_CM = 3.0856775814913673e18
G_CGS = 6.67430e-8
SEC_PER_GYR = 1.0e9 * 365.25 * 86400.0
C_KM_S = 299792.458
C_CM_S = C_KM_S * KM_S_TO_CM_S
GEV_TO_ERG = GEV_TO_G * C_CM_S**2
# Natural-unit cross-section conversion: 1 GeV^{-2} = (hbar*c)^2 cm^2.
GEV2_TO_CM2 = 0.3893793721e-27


def _trapz(xs: list[float], ys: list[float]) -> float:
    """Dependency-free trapezoid integration."""
    return sum(0.5 * (xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) for i in range(len(xs) - 1))


def _grid(v_max: float, n: int = 12000) -> list[float]:
    if v_max <= 0:
        raise ValueError("v_max must be positive")
    return [v_max * i / (n - 1) for i in range(n)]


def born_yukawa_shape(v_km_s: float, v_phi_km_s: float) -> float:
    """Return the dimensionless Born-Yukawa transfer-shape factor.

    The exact prefactor depends on the transfer/viscosity convention and is
    fixed later by a reference cross section. The shape is proportional to

        v^-4 [ log(1+x) - x/(1+x) ], x=(v/v_phi)^2.

    This is the common screened-Coulomb Born form and is used here only for
    the velocity conversion between reference speeds.
    """
    if v_km_s < 0 or v_phi_km_s <= 0:
        raise ValueError("velocities must be non-negative and v_phi positive")
    if v_km_s == 0:
        return 0.5 / (v_phi_km_s**4)
    x = (v_km_s / v_phi_km_s) ** 2
    bracket = math.log1p(x) - x / (1.0 + x)
    return bracket / (v_km_s**4)


@dataclass(frozen=True)
class YukawaVelocityModel:
    """Velocity-dependent cross section normalized at one reference speed."""

    sigma_ref_cm2_g: float
    v_ref_km_s: float
    v_phi_km_s: float

    def __post_init__(self) -> None:
        if self.sigma_ref_cm2_g <= 0 or self.v_ref_km_s <= 0 or self.v_phi_km_s <= 0:
            raise ValueError("cross section and velocities must be positive")

    def sigma_over_m(self, v_km_s: float) -> float:
        if v_km_s < 0:
            raise ValueError("velocity must be non-negative")
        return self.sigma_ref_cm2_g * born_yukawa_shape(v_km_s, self.v_phi_km_s) / born_yukawa_shape(
            self.v_ref_km_s, self.v_phi_km_s
        )


def sigma_eff_elastic(model: YukawaVelocityModel, v0_km_s: float, n: int = 12000) -> float:
    """Compute the v^7 weighted elastic average used in the first paper.

    The common exponential factor is exp[-v^2/(4 v0^2)]. The normalization
    cancels, so the result is independent of the speed-grid normalization.
    """
    if v0_km_s <= 0:
        raise ValueError("v0 must be positive")
    vmax = max(12.0 * v0_km_s, 5.0 * model.v_ref_km_s, 5.0 * model.v_phi_km_s)
    vs = _grid(vmax, n)
    weights = [v**7 * math.exp(-v * v / (4.0 * v0_km_s * v0_km_s)) for v in vs]
    numerator = _trapz(vs, [w * model.sigma_over_m(v) for v, w in zip(vs, weights)])
    denominator = _trapz(vs, weights)
    return numerator / denominator


def collision_average(
    model: YukawaVelocityModel,
    v0_km_s: float,
    moment: Callable[[float, float], float] | None = None,
    n: int = 12000,
) -> float:
    """Average sigma/m times a collision moment over relative speeds.

    The normalized relative-speed density is proportional to
    ``v^2 exp[-v^2/(4 v0^2)]`` and the collision rate contributes one
    additional ``v``. ``moment(v, sigma_over_m)`` is a multiplicative factor
    such as an emitted energy in units of ``v^2``. If omitted, the result is
    ``<(sigma/m) v>`` in cm^3/(g s).
    """
    if v0_km_s <= 0:
        raise ValueError("v0 must be positive")
    vmax = max(12.0 * v0_km_s, 5.0 * model.v_ref_km_s, 5.0 * model.v_phi_km_s)
    vs = _grid(vmax, n)
    pdf = [v**2 * math.exp(-v * v / (4.0 * v0_km_s * v0_km_s)) for v in vs]
    if moment is None:
        vals = [w * v * KM_S_TO_CM_S * model.sigma_over_m(v) for v, w in zip(vs, pdf)]
    else:
        vals = [
            w * v * KM_S_TO_CM_S * model.sigma_over_m(v) * moment(v, model.sigma_over_m(v))
            for v, w in zip(vs, pdf)
        ]
    return _trapz(vs, vals) / _trapz(vs, pdf)


def threshold_energy_fraction(v_km_s: float, v_star_km_s: float, epsilon_emit: float) -> float:
    """Radiated fraction of relative kinetic energy for a threshold surrogate."""
    if epsilon_emit < 0 or epsilon_emit > 1:
        raise ValueError("epsilon_emit must lie in [0, 1]")
    return epsilon_emit if v_km_s >= v_star_km_s else 0.0


def cooling_rate_specific(
    model: YukawaVelocityModel,
    rho_g_cm3: float,
    v0_km_s: float,
    v_star_km_s: float,
    epsilon_emit: float,
    n: int = 12000,
) -> float:
    """Return a threshold-cooling specific rate in erg/g/s.

    For identical particles, using sigma/m and an emitted fraction of the
    relative kinetic energy gives the pair-normalized estimate

        C_vol/rho = (rho/8) < (sigma/m) epsilon(v) v_rel^3 >.

    The factor 1/8 follows from the second paper's Eq. (6) after using the
    surrogate ``q_cool(v)=epsilon(v) * (sigma/m) / 2``. The exact emission
    kernels replace this q_cool function and should be evaluated through
    ``cooling_rate_specific_from_qcool`` below.
    """
    if rho_g_cm3 <= 0:
        raise ValueError("rho must be positive")
    if epsilon_emit < 0 or epsilon_emit > 1:
        raise ValueError("epsilon_emit must lie in [0, 1]")

    def moment(v: float, sigma_over_m: float) -> float:
        return threshold_energy_fraction(v, v_star_km_s, epsilon_emit) * (v * KM_S_TO_CM_S) ** 2

    average = collision_average(model, v0_km_s, moment=moment, n=n)
    return rho_g_cm3 * average / 8.0


def cooling_rate_specific_from_qcool(
    rho_g_cm3: float,
    v0_km_s: float,
    qcool: Callable[[float], float],
    n: int = 12000,
    v_max_km_s: float | None = None,
) -> float:
    """Return the exact-kernel interface implied by the second paper.

    ``qcool(v)`` is the cooling combination

        q_cool(v) = 2 Q(v) / (m_chi^2 v^2),

    in cm^2/g, where ``Q(v)=integral[omega d sigma/d omega d omega]``.
    Equation (6) of the second paper then gives

        C_vol/rho = rho/4 * <q_cool(v) v^3>.

    The callback is deliberately passed the relative speed in km/s. It can
    therefore contain the vector or scalar energy-differential kernel once
    that kernel is transcribed and calibrated. ``v_max_km_s`` optionally
    truncates and renormalizes the relative-speed distribution, which is the
    interface for an escape-speed control.
    """
    if rho_g_cm3 <= 0:
        raise ValueError("rho must be positive")
    if v0_km_s <= 0:
        raise ValueError("v0 must be positive")
    if v_max_km_s is not None and v_max_km_s <= 0:
        raise ValueError("v_max must be positive when supplied")
    vmax = 12.0 * v0_km_s if v_max_km_s is None else v_max_km_s
    if vmax <= 0:
        raise ValueError("velocity integration range must be positive")
    vs = _grid(vmax, n)
    pdf = [v**2 * math.exp(-v * v / (4.0 * v0_km_s * v0_km_s)) for v in vs]
    vals = [w * qcool(v) * (v * KM_S_TO_CM_S) ** 3 for v, w in zip(vs, pdf)]
    average = _trapz(vs, vals) / _trapz(vs, pdf)
    return rho_g_cm3 * average / 4.0


def cooling_time_gyr_from_qcool(
    rho_g_cm3: float,
    v0_km_s: float,
    qcool: Callable[[float], float],
    n: int = 12000,
    v_max_km_s: float | None = None,
) -> float:
    """Cooling time for a supplied energy-weighted emission kernel."""
    rate = cooling_rate_specific_from_qcool(
        rho_g_cm3, v0_km_s, qcool, n=n, v_max_km_s=v_max_km_s
    )
    if rate == 0:
        return math.inf
    return thermal_energy_specific(v0_km_s) / rate / SEC_PER_GYR


def qcool_from_differential_spectrum(
    mchi_gev: float,
    v_km_s: float,
    omega_min_erg: float,
    differential_spectrum: Callable[[float, float], float],
    n: int = 2000,
) -> float:
    """Compute q_cool from an energy-differential emission spectrum.

    ``differential_spectrum(omega_erg, v_km_s)`` must return ``d sigma/d
    omega`` in cm^2/erg after all angular variables have been integrated.
    The integration range is ``omega_min <= omega <= E_cm`` with
    ``E_cm = mu*v^2/2`` and ``mu=mchi/2`` for identical particles. If the
    threshold is closed, zero is returned. This is the direct numerical form
    of the second paper's Q(v) and q_cool definitions.
    """
    if mchi_gev <= 0 or v_km_s <= 0 or omega_min_erg < 0:
        raise ValueError("mchi, velocity, and threshold must be non-negative/positive")
    if n < 2:
        raise ValueError("n must be at least 2")
    mu_gev = mchi_gev / 2.0
    v_ratio = v_km_s / C_KM_S
    emax_erg = 0.5 * mu_gev * v_ratio * v_ratio * GEV_TO_ERG
    if emax_erg <= omega_min_erg:
        return 0.0
    omegas = [omega_min_erg + (emax_erg - omega_min_erg) * i / (n - 1) for i in range(n)]
    spectrum = [differential_spectrum(omega, v_km_s) for omega in omegas]
    if any(value < 0 for value in spectrum):
        raise ValueError("differential spectrum must be non-negative")
    q_energy_area = _trapz(omegas, [omega * value for omega, value in zip(omegas, spectrum)])
    mchi_g = mchi_gev * GEV_TO_G
    v_cgs = v_km_s * KM_S_TO_CM_S
    return 2.0 * q_energy_area / (mchi_g * mchi_g * v_cgs * v_cgs)


def _lankester_k(x: float, a: float, b: float) -> float:
    """K(a,b) from Lankester-Broche & Pradler Eq. (3.44)."""
    return a + b * x * x / (2.0 - x) ** 2


def _lankester_l(x: float, a: float, b: float, c: float) -> float:
    """L(a,b,c) from Eq. (3.45), evaluated stably on 0 <= x < 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        raise ValueError("Lankester L requires x<1")
    root = math.sqrt(max(0.0, 1.0 - x))
    # log((1+sqrt(1-x))/(1-sqrt(1-x))) = 2 atanh(sqrt(1-x)).
    log_ratio = 2.0 * math.atanh(root)
    numerator = a * (2.0 - x) ** 4 + b * (2.0 - x) ** 2 * x * x + c * x**4
    return numerator * log_ratio / ((2.0 - x) ** 3 * root)


def lankester_omega_dsigma_domega_nat(
    mchi_gev: float,
    memit_gev: float,
    v_km_s: float,
    omega_gev: float,
    channel: str,
    coupling: float,
) -> float:
    """Return omega*d sigma/d omega in GeV^-2 for Eqs. (3.43)/(3.47).

    ``channel='M1_vector'`` implements identical-fermion vector emission
    (Eq. 3.43), and ``channel='M2_scalar'`` implements identical-fermion
    scalar emission (Eq. 3.47).  The formulas assume long-range mediation,
    the non-relativistic Born expansion, and a positive emitted-particle
    mass.  The returned quantity is in natural units; use
    ``lankester_differential_spectrum_cgs`` or ``qcool_lankester`` for cgs.
    """
    if mchi_gev <= 0 or memit_gev <= 0 or v_km_s <= 0 or coupling < 0:
        raise ValueError("mchi, emitted mass, velocity, and coupling are invalid")
    mu_gev = mchi_gev / 2.0
    ecm_gev = 0.5 * mu_gev * (v_km_s / C_KM_S) ** 2
    if ecm_gev <= memit_gev or omega_gev < memit_gev or omega_gev >= ecm_gev:
        return 0.0
    x = omega_gev / ecm_gev
    kappa = memit_gev / omega_gev
    root_x = math.sqrt(max(0.0, 1.0 - x))
    root_k = math.sqrt(max(0.0, 1.0 - kappa * kappa))
    if channel == "M1_vector":
        bracket = (
            _lankester_k(x, 17.0, -3.0)
            + 0.5 * _lankester_l(x, 12.0, -7.0, -3.0)
            + 0.25 * kappa * kappa * (_lankester_k(x, 52.0, -8.0) + _lankester_l(x, 16.0, -11.0, -4.0))
        )
        mass_factor = root_k**3
    elif channel == "M2_scalar":
        bracket = (
            _lankester_k(x, 18.0, -2.0)
            + _lankester_l(x, 4.0, -4.0, -1.0)
            + kappa * kappa * (_lankester_k(x, -16.0, 4.0) + _lankester_l(x, -8.0, 3.0, 2.0))
            + 0.25 * kappa**4 * (_lankester_k(x, 52.0, -8.0) + _lankester_l(x, 16.0, -11.0, -4.0))
        )
        mass_factor = root_k
    else:
        raise ValueError("channel must be 'M1_vector' or 'M2_scalar'")
    value = coupling**6 * root_x * mass_factor * bracket / (240.0 * math.pi**3 * mchi_gev**2)
    # Small roundoff near the endpoint can produce a negative 1e-30 value;
    # a physical differential spectrum must be non-negative.
    return max(0.0, value)


def lankester_differential_spectrum_cgs(
    mchi_gev: float,
    memit_gev: float,
    v_km_s: float,
    channel: str,
    coupling: float,
) -> Callable[[float, float], float]:
    """Build a d sigma/d omega callback in cm^2/erg for Eq. (3.43)/(3.47)."""
    if mchi_gev <= 0 or memit_gev <= 0 or coupling < 0:
        raise ValueError("mchi, emitted mass, and coupling are invalid")

    def spectrum(omega_erg: float, speed_km_s: float) -> float:
        if omega_erg <= 0 or speed_km_s <= 0:
            return 0.0
        omega_gev = omega_erg / GEV_TO_ERG
        weighted_nat = lankester_omega_dsigma_domega_nat(
            mchi_gev, memit_gev, speed_km_s, omega_gev, channel, coupling
        )
        if weighted_nat == 0.0:
            return 0.0
        # (d sigma/d omega)_cgs = (d sigma/d omega)_nat * cm^2/GeV^2 / (erg/GeV).
        return (weighted_nat / omega_gev) * GEV2_TO_CM2 / GEV_TO_ERG

    return spectrum


def qcool_lankester(
    mchi_gev: float,
    memit_gev: float,
    v_km_s: float,
    channel: str,
    coupling: float,
    n: int = 2000,
) -> float:
    """Evaluate q_cool(v) for the exact Born long-range M1/M2 spectrum."""
    if v_km_s <= 0:
        return 0.0
    spectrum = lankester_differential_spectrum_cgs(mchi_gev, memit_gev, v_km_s, channel, coupling)
    return qcool_from_differential_spectrum(
        mchi_gev,
        v_km_s,
        memit_gev * GEV_TO_ERG,
        spectrum,
        n=n,
    )


def born_transfer_sigma_over_m(
    mchi_gev: float,
    mmed_gev: float,
    v_km_s: float,
    coupling: float,
) -> float:
    """Born transfer cross section per mass from the local paper's Eq. (1)."""
    if mchi_gev <= 0 or mmed_gev <= 0 or v_km_s <= 0 or coupling < 0:
        raise ValueError("mchi, mediator mass, velocity, and coupling are invalid")
    mu = mchi_gev / 2.0
    v = v_km_s / C_KM_S
    z = 4.0 * mu * mu * v * v / (mmed_gev * mmed_gev)
    bracket = math.log1p(z) - z / (1.0 + z)
    sigma_nat = coupling**4 * bracket / (8.0 * math.pi * mu * mu * v**4)
    sigma_cm2 = sigma_nat * GEV2_TO_CM2
    return sigma_cm2 / (mchi_gev * GEV_TO_G)


def born_coupling_for_sigma_over_m(
    mchi_gev: float,
    mmed_gev: float,
    v_km_s: float,
    sigma_over_m_target: float,
) -> float:
    """Infer the effective Born coupling that matches a target sigma/m."""
    if sigma_over_m_target <= 0:
        raise ValueError("target cross section must be positive")
    unit_sigma = born_transfer_sigma_over_m(mchi_gev, mmed_gev, v_km_s, 1.0)
    return (sigma_over_m_target / unit_sigma) ** 0.25


def thermal_energy_specific(v0_km_s: float) -> float:
    """Specific thermal energy 3 sigma_1d^2/2 in erg/g."""
    v = v0_km_s * KM_S_TO_CM_S
    return 1.5 * v * v


def cooling_time_gyr(
    model: YukawaVelocityModel,
    rho_g_cm3: float,
    v0_km_s: float,
    v_star_km_s: float,
    epsilon_emit: float,
    n: int = 12000,
) -> float:
    rate = cooling_rate_specific(model, rho_g_cm3, v0_km_s, v_star_km_s, epsilon_emit, n=n)
    if rate == 0:
        return math.inf
    return thermal_energy_specific(v0_km_s) / rate / SEC_PER_GYR


def dynamical_time_gyr(rho_g_cm3: float) -> float:
    """One natural local dynamical time, (G rho)^(-1/2), in Gyr."""
    if rho_g_cm3 <= 0:
        raise ValueError("rho must be positive")
    return math.sqrt(1.0 / (G_CGS * rho_g_cm3)) / SEC_PER_GYR


def msun_pc3_to_g_cm3(rho_msun_pc3: float) -> float:
    if rho_msun_pc3 <= 0:
        raise ValueError("density must be positive")
    return rho_msun_pc3 * MSUN_TO_G / (PC_TO_CM**3)


def mediator_velocity_scale(mchi_gev: float, mmed_gev: float) -> float:
    """Return m_med/mu in km/s, a useful Yukawa velocity scale."""
    if mchi_gev <= 0 or mmed_gev <= 0:
        raise ValueError("masses must be positive")
    mu_gev = mchi_gev / 2.0
    return (mmed_gev / mu_gev) * C_KM_S
