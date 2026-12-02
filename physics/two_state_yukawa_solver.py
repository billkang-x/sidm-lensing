"""Numerical two-state Yukawa scattering with open/closed-channel matching.

This solves a specified Hamiltonian, rather than prescribing a K matrix:
V(r) = [[0, -alpha exp(-mphi*r)/r],
        [-alpha exp(-mphi*r)/r, 2*delta]].
Natural units are used internally.  All input speeds are RELATIVE speeds;
Schutz & Slatyer (arXiv:1409.2867), eq. (2.2), instead use half this speed.
The mass difference is neglected in the reduced mass, appropriate for delta
much smaller than mchi.  Cross sections have distinguishable-particle
normalization.  Spin/exchange factors and radiative decay are separate physics.

A regular matrix solution is propagated with periodic QR changes of basis.
At infinity an exponentially decaying boundary condition is imposed on a
closed excited channel.  Open solutions use flux-normalized Riccati-Bessel
functions.  Neither the K nor S matrix is symmetrized or projected to unitarity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import kve, spherical_jn, spherical_yn

from microphysics_interface import C_KM_S, GEV2_TO_CM2, GEV_TO_G
from nonborn_q_loss_calibration import CalibratedQLossTable, QLossReferencePoint


@dataclass(frozen=True)
class TwoStateYukawaModel:
    mchi_gev: float
    mediator_gev: float
    alpha: float
    single_particle_splitting_gev: float

    def __post_init__(self) -> None:
        values = (self.mchi_gev, self.mediator_gev, self.alpha, self.single_particle_splitting_gev)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("two-state parameters must be finite")
        if self.mchi_gev <= 0.0 or self.mediator_gev <= 0.0:
            raise ValueError("particle and mediator masses must be positive")
        if self.alpha < 0.0 or self.single_particle_splitting_gev < 0.0:
            raise ValueError("alpha and splitting must be non-negative")
        if self.single_particle_splitting_gev / self.mchi_gev >= 1.0e-3:
            raise ValueError("equal-reduced-mass approximation requires delta/mchi < 1e-3")

    @property
    def pair_gap_gev(self) -> float:
        return 2.0 * self.single_particle_splitting_gev

    @property
    def threshold_relative_speed_km_s(self) -> float:
        return C_KM_S * math.sqrt(4.0 * self.pair_gap_gev / self.mchi_gev)

    @property
    def eta(self) -> float:
        return self.alpha * (self.mchi_gev / 2.0) / self.mediator_gev


@dataclass(frozen=True)
class TwoStatePartialWave:
    ell: int
    open_channels: tuple[int, ...]
    s_matrix: np.ndarray
    unitarity_residual: float
    reciprocity_residual: float
    closed_boundary_residual: float
    matching_condition: float
    n_rhs_evaluations: int


@dataclass(frozen=True)
class TwoStateScatteringResult:
    model: TwoStateYukawaModel
    velocity_relative_km_s: float
    ecm_gev: float
    threshold_relative_speed_km_s: float
    excited_channel_open: bool
    lmax: int
    sigma_elastic_cm2_g: float
    sigma_excitation_cm2_g: float
    sigma_deexcitation_cm2_g: float
    q_kinetic_loss_cm2_g: float
    max_unitarity_residual: float
    max_reciprocity_residual: float
    max_closed_boundary_residual: float
    max_matching_condition: float
    tail_fraction_last_two_waves: float
    partial_waves: tuple[TwoStatePartialWave, ...]


@dataclass(frozen=True)
class PromptEscapeAssumption:
    """Explicit conditional cooling closure, not a computed decay prediction.

    Both flags must be asserted by the caller to map excitation to a radiative
    halo sink.  The branching probability is an assumed loss fraction.  A
    finite lifetime, down-scattering and reabsorption require a population /
    radiation transport equation instead of this prompt, transparent limit.
    """

    prompt_decay: bool
    transparent_radiation: bool
    radiative_branching: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.radiative_branching) or not 0.0 <= self.radiative_branching <= 1.0:
            raise ValueError("radiative_branching must lie in [0, 1]")


def _free_open_basis(ell: int, momenta: np.ndarray, radius: float) -> tuple[np.ndarray, ...]:
    z = momenta * radius
    root = np.sqrt(momenta)
    j = spherical_jn(ell, z)
    y = spherical_yn(ell, z)
    f = z * j / root
    g = z * y / root
    fp = momenta * (j + z * spherical_jn(ell, z, derivative=True)) / root
    gp = momenta * (y + z * spherical_yn(ell, z, derivative=True)) / root
    return f, g, fp, gp


def _closed_log_derivative(ell: int, gamma: float, radius: float) -> float:
    if gamma == 0.0:
        return -ell / radius
    z = gamma * radius
    order = ell + 0.5
    ratio = (kve(order - 1.0, z) + kve(order + 1.0, z)) / kve(order, z)
    return 0.5 / radius - 0.5 * gamma * float(ratio)


def solve_partial_wave(
    model: TwoStateYukawaModel,
    velocity_relative_km_s: float,
    ell: int,
    *,
    x0: float = 1.0e-4,
    x_match: float = 40.0,
    qr_interval: float = 1.0,
    rtol: float = 2.0e-9,
    atol: float = 2.0e-11,
) -> TwoStatePartialWave:
    if not math.isfinite(velocity_relative_km_s) or velocity_relative_km_s <= 0.0:
        raise ValueError("relative speed must be finite and positive")
    if not isinstance(ell, int) or not 0 <= ell <= 100:
        raise ValueError("ell must be an integer in [0, 100]")
    if not all(math.isfinite(value) and value > 0.0 for value in (x0, x_match, qr_interval, rtol, atol)):
        raise ValueError("integration controls must be finite and positive")
    if x0 >= x_match or x_match < 20.0:
        raise ValueError("require x0 < x_match and x_match >= 20")
    mu = model.mchi_gev / 2.0
    k0 = mu * velocity_relative_km_s / C_KM_S / model.mediator_gev
    gap_dimensionless = 2.0 * mu * model.pair_gap_gev / model.mediator_gev**2
    k_squared = np.array([k0**2, k0**2 - gap_dimensionless])
    # Treat roundoff at the exact threshold as closed.
    at_threshold = abs(k_squared[1]) <= 1.0e-13 * max(k0**2, gap_dimensionless, 1.0e-30)
    if at_threshold:
        k_squared[1] = 0.0
    excited_open = k_squared[1] > 0.0
    coupling_matrix = np.array([[0.0, -2.0 * model.eta], [-2.0 * model.eta, 0.0]])
    constant_matrix = -np.diag(k_squared) - coupling_matrix
    # Frobenius coefficients through x^2 of x^(ell+1) (I + C1*x + C2*x^2).
    c1 = coupling_matrix / (2.0 * (ell + 1.0))
    c2 = (coupling_matrix @ c1 + constant_matrix) / (2.0 * (2.0 * ell + 3.0))
    u0 = np.eye(2) + c1 * x0 + c2 * x0**2
    du0 = (ell + 1.0) / x0 * np.eye(2) + (ell + 2.0) * c1 + (ell + 3.0) * c2 * x0
    basis, _ = np.linalg.qr(np.vstack((u0, du0)))

    def rhs(x: float, vector: np.ndarray) -> np.ndarray:
        block = vector.reshape(4, 2)
        operator = (
            np.diag(ell * (ell + 1.0) / x**2 - k_squared)
            + coupling_matrix * (math.exp(-x) / x)
        )
        return np.vstack((block[2:], operator @ block[:2])).ravel()

    radius = x0
    gamma = math.sqrt(max(0.0, -k_squared[1]))
    n_evaluations = 0
    while radius < x_match:
        step = min(qr_interval, 2.0 / max(1.0, gamma), max(0.005, 0.75 * radius))
        endpoint = min(x_match, radius + step)
        solved = solve_ivp(rhs, (radius, endpoint), basis.ravel(), method="DOP853", rtol=rtol, atol=atol)
        if not solved.success:
            raise RuntimeError(f"coupled radial solve failed: {solved.message}")
        n_evaluations += solved.nfev
        basis, _ = np.linalg.qr(solved.y[:, -1].reshape(4, 2))
        radius = endpoint
    u, du = basis[:2], basis[2:]
    boundary_residual = 0.0
    if excited_open:
        open_channels = (0, 1)
        momenta = np.sqrt(k_squared)
        physical_u, physical_du = u, du
    else:
        open_channels = (0,)
        log_derivative = _closed_log_derivative(ell, gamma, x_match)
        constraint = du[1] - log_derivative * u[1]
        _, _, vh = np.linalg.svd(constraint.reshape(1, 2))
        combination = vh[-1]
        denominator = max(np.linalg.norm(du[1]), abs(log_derivative) * np.linalg.norm(u[1]), 1.0e-300)
        boundary_residual = float(abs(constraint @ combination) / denominator)
        physical_u = (u[0] @ combination).reshape(1, 1)
        physical_du = (du[0] @ combination).reshape(1, 1)
        momenta = np.array([k0])
    f, g, fp, gp = _free_open_basis(ell, momenta, x_match)
    # F*G' - F'*G = I.  U = F*A + G*B; S = (A-iB)/(A+iB).
    a = gp[:, None] * physical_u - g[:, None] * physical_du
    b = f[:, None] * physical_du - fp[:, None] * physical_u
    incoming = a + 1j * b
    outgoing = a - 1j * b
    matching_condition = float(np.linalg.cond(incoming))
    if excited_open and np.linalg.cond(physical_u) < 1.0e10:
        # Direct incoming/outgoing coefficient matching is ill-conditioned
        # when a newly open channel remains under a high-l centrifugal barrier.
        # Log-derivative matching with scaled irregular-basis columns avoids
        # subtracting huge nearly dependent incoming/outgoing matrices.
        log_matrix = np.linalg.solve(physical_u.T, physical_du.T).T
        scales = np.maximum(np.maximum(np.abs(g), np.abs(gp)), 1.0e-100)
        left = np.diag(gp / scales) - log_matrix * (g / scales)[None, :]
        right = np.diag(fp) - log_matrix * f[None, :]
        k_matrix = np.linalg.solve(left, right) / scales[:, None]
        identity = np.eye(len(momenta))
        if np.linalg.cond(left) < 1.0e10:
            s_matrix = np.linalg.solve((identity - 1j * k_matrix).T, (identity + 1j * k_matrix).T).T
            matching_condition = float(np.linalg.cond(left))
        else:
            s_matrix = np.linalg.solve(incoming.T, outgoing.T).T
    else:
        s_matrix = np.linalg.solve(incoming.T, outgoing.T).T
    unitary_residual = float(np.max(np.abs(s_matrix.conj().T @ s_matrix - np.eye(len(momenta)))))
    reciprocal_residual = float(np.max(np.abs(s_matrix - s_matrix.T)))
    return TwoStatePartialWave(
        ell, open_channels, s_matrix, unitary_residual, reciprocal_residual,
        boundary_residual, matching_condition, n_evaluations,
    )


def two_state_scattering(
    model: TwoStateYukawaModel,
    velocity_relative_km_s: float,
    *,
    lmax: int = 12,
    **solver_options,
) -> TwoStateScatteringResult:
    if not isinstance(lmax, int) or not 0 <= lmax <= 100:
        raise ValueError("lmax must be an integer in [0, 100]")
    waves = tuple(solve_partial_wave(model, velocity_relative_km_s, ell, **solver_options) for ell in range(lmax + 1))
    mu = model.mchi_gev / 2.0
    k0 = mu * velocity_relative_km_s / C_KM_S
    ecm = k0**2 / (2.0 * mu)
    excited_open = len(waves[0].open_channels) == 2
    elastic_terms = [(2 * wave.ell + 1) * abs(wave.s_matrix[0, 0] - 1.0)**2 for wave in waves]
    excitation_terms = [(2 * wave.ell + 1) * abs(wave.s_matrix[1, 0])**2 if excited_open else 0.0 for wave in waves]
    conversion = math.pi * GEV2_TO_CM2 / (k0**2 * model.mchi_gev * GEV_TO_G)
    sigma_elastic = conversion * float(sum(elastic_terms))
    sigma_excitation = conversion * float(sum(excitation_terms))
    sigma_deexcitation = 0.0
    if excited_open:
        k1_squared = 2.0 * mu * (ecm - model.pair_gap_gev)
        down_terms = sum((2 * wave.ell + 1) * abs(wave.s_matrix[0, 1])**2 for wave in waves)
        sigma_deexcitation = conversion * k0**2 / k1_squared * float(down_terms)
    # q = 2 sigma Delta/(mchi^2 v_rel^2) = (sigma/mchi) Delta/(2 Ecm).
    q_kinetic = sigma_excitation * model.pair_gap_gev / (2.0 * ecm)
    total = float(sum(elastic_terms) + sum(excitation_terms))
    tail = float(sum(elastic_terms[-2:]) + sum(excitation_terms[-2:])) / max(total, 1.0e-300)
    return TwoStateScatteringResult(
        model, velocity_relative_km_s, ecm, model.threshold_relative_speed_km_s, excited_open, lmax,
        sigma_elastic, sigma_excitation, sigma_deexcitation, q_kinetic,
        max(wave.unitarity_residual for wave in waves),
        max(wave.reciprocity_residual for wave in waves),
        max(wave.closed_boundary_residual for wave in waves),
        max(wave.matching_condition for wave in waves), tail, waves,
    )


def born_excitation_cm2_g(model: TwoStateYukawaModel, velocity_relative_km_s: float) -> float:
    """Integrated first-Born 0->1 cross section, including outgoing flux."""
    if not math.isfinite(velocity_relative_km_s) or velocity_relative_km_s <= 0.0:
        raise ValueError("relative speed must be finite and positive")
    mu = model.mchi_gev / 2.0
    k0 = mu * velocity_relative_km_s / C_KM_S
    k1_squared = k0**2 - 2.0 * mu * model.pair_gap_gev
    if k1_squared <= 0.0:
        return 0.0
    k1 = math.sqrt(k1_squared)
    denominator = ((k0 - k1)**2 + model.mediator_gev**2) * ((k0 + k1)**2 + model.mediator_gev**2)
    sigma_natural = 16.0 * math.pi * mu**2 * model.alpha**2 * (k1 / k0) / denominator
    return sigma_natural * GEV2_TO_CM2 / (model.mchi_gev * GEV_TO_G)


def conditional_radiative_table(
    results: Sequence[TwoStateScatteringResult],
    assumption: PromptEscapeAssumption | None,
) -> CalibratedQLossTable:
    """Explicit prompt-transparent-limit adapter; outside-domain speeds fail.

    Zero uncertainty here means *not supplied*, not a measured zero error.
    Numerical convergence is audited separately. This table is not a calibrated
    dataset, despite reusing the existing CalibratedQLossTable data contract.
    """
    if assumption is None or not assumption.prompt_decay or not assumption.transparent_radiation:
        raise ValueError("excitation is not a radiative sink without an explicit prompt, transparent decay assumption")
    if len(results) < 2 or any(row.model != results[0].model for row in results):
        raise ValueError("at least two results from the same Hamiltonian are required")
    threshold = results[0].threshold_relative_speed_km_s
    if threshold > 0.0 and not any(
        math.isclose(row.velocity_relative_km_s, threshold, rel_tol=1.0e-12)
        and row.q_kinetic_loss_cm2_g == 0.0 for row in results
    ):
        raise ValueError("include an exact closed threshold node to prevent subthreshold interpolation leakage")
    return CalibratedQLossTable(
        tuple(QLossReferencePoint(row.velocity_relative_km_s, row.q_kinetic_loss_cm2_g * assumption.radiative_branching, 0.0) for row in results),
        source="two-state radial Schrodinger solution; distinguishable normalization; conditional prompt-transparent cooling; uncertainties not supplied",
        below_policy="zero" if results[0].velocity_relative_km_s <= threshold else "error",
        above_policy="error",
    )


def build_conditional_radiative_table(
    model: TwoStateYukawaModel,
    velocities_relative_km_s: Sequence[float],
    assumption: PromptEscapeAssumption,
    *,
    lmax: int = 16,
    **solver_options,
) -> CalibratedQLossTable:
    """Solve a speed grid and return the explicit prompt-transparent limit."""
    speeds = tuple(float(value) for value in velocities_relative_km_s)
    threshold = model.threshold_relative_speed_km_s
    if len(speeds) < 2 or any(right <= left for left, right in zip(speeds, speeds[1:])):
        raise ValueError("velocities must be strictly increasing")
    if threshold > 0.0 and not any(math.isclose(value, threshold, rel_tol=1.0e-12) for value in speeds):
        raise ValueError("velocity grid must include the exact two-body threshold")
    results = tuple(
        two_state_scattering(model, speed, lmax=lmax, **solver_options)
        for speed in speeds
    )
    return conditional_radiative_table(results, assumption)
