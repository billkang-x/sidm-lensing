"""Synthetic two-channel K-matrix reference for non-Born loss calibration.

This module is an intermediate replacement target for the phenomenological
optical absorption profile in :mod:`nonborn_inelastic_channels`.  It keeps the
elastic Yukawa phase shifts, adds a finite-range radial-overlap coupling, and
constructs a real symmetric open-channel K matrix.  The Cayley transform

    S = (I + i K) (I - i K)^(-1)

is exactly unitary up to floating-point roundoff.  The construction is a
coupled-channel *surrogate*: it does not solve the full multichannel radial
boundary-value problem, include closed-channel Feshbach poles, or calculate a
radiation matrix element.  It is therefore suitable for testing the
high-fidelity reference schema and conservation gates, not for a physical
posterior.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.special import spherical_jn

from microphysics_interface import C_KM_S, GEV2_TO_CM2, GEV_TO_ERG, GEV_TO_G
from nonborn_inelastic_channels import NonelasticChannel, NonelasticQLossTable
from nonborn_yukawa_scattering import dimensionless_parameters, phase_shifts


@dataclass(frozen=True)
class CoupledChannelResult:
    """Open-channel observables for one velocity and partial-wave cutoff."""

    mchi_gev: float
    mediator_gev: float
    alpha: float
    velocity_km_s: float
    attractive: bool
    ecm_gev: float
    open_channels: tuple[str, ...]
    lmax: int
    coupling_strength: float
    sigma_elastic_cm2_g: float
    sigma_inelastic_cm2_g: float
    sigma_channels_cm2_g: Mapping[str, float]
    q_loss_channels_cm2_g: Mapping[str, float]
    q_loss_total_cm2_g: float
    mean_deposited_energy_gev: float
    max_transition_probability: float
    unitarity_residual: float
    channel_sum_residual: float
    radial_overlap_max: float


def _validate_channels(channels: Sequence[NonelasticChannel]) -> tuple[NonelasticChannel, ...]:
    values = tuple(channels)
    if not values:
        raise ValueError("at least one inelastic channel is required")
    if sum(channel.branching for channel in values) <= 0.0:
        raise ValueError("channel branching sum must be positive")
    return values


def _radial_overlap(kappa: float, angular_momentum: int) -> float:
    """Return a dimensionless finite-range Yukawa overlap for one partial wave."""

    x_match = min(40.0, max(20.0, 12.0 / max(kappa, 1.0e-8)))
    x0 = 1.0e-6

    def integrand(x: float) -> float:
        z = kappa * x
        regular = z * spherical_jn(angular_momentum, z)
        return math.exp(-x) * regular * regular

    value, _ = quad(integrand, x0, x_match, epsabs=2.0e-10, epsrel=2.0e-7, limit=160)
    return max(0.0, float(value))


def _bounded_tan(value: float) -> float:
    tangent = math.tan(value)
    return max(-1.0e8, min(1.0e8, tangent))


def _open_channel_phase_space(ecm_gev: float, channel: NonelasticChannel) -> float:
    if ecm_gev <= channel.threshold_gev:
        return 0.0
    return math.sqrt(max(0.0, 1.0 - channel.threshold_gev / ecm_gev))


def coupled_channel_scattering(
    mchi_gev: float,
    mediator_gev: float,
    alpha: float,
    velocity_km_s: float,
    channels: Sequence[NonelasticChannel],
    *,
    coupling_strength: float = 0.8,
    attractive: bool = True,
    lmax: int | None = None,
) -> CoupledChannelResult:
    """Build a unitary open-channel K-matrix surrogate.

    The incident channel is index zero.  Inelastic channels are included only
    when their threshold is open; closed channels contribute zero probability.
    The off-diagonal K element is proportional to a finite-range Yukawa
    overlap, threshold phase space, channel branching, and a smooth impact
    parameter profile.
    """

    if mchi_gev <= 0.0 or mediator_gev <= 0.0 or alpha < 0.0 or velocity_km_s <= 0.0:
        raise ValueError("masses, coupling, and velocity are invalid")
    if coupling_strength < 0.0 or coupling_strength > 1.0:
        raise ValueError("coupling_strength must lie in [0, 1]")
    channel_values = _validate_channels(channels)
    eta_b, kappa = dimensionless_parameters(mchi_gev, mediator_gev, alpha, velocity_km_s)
    if lmax is None:
        lmax = max(8, int(math.ceil(kappa + 10.0)))
    if lmax < 0 or lmax > 100:
        raise ValueError("lmax must lie between 0 and 100")

    mu_gev = mchi_gev / 2.0
    ecm_gev = 0.5 * mu_gev * (velocity_km_s / C_KM_S) ** 2
    phase_space = tuple(_open_channel_phase_space(ecm_gev, channel) for channel in channel_values)
    open_indices = tuple(index for index, value in enumerate(phase_space) if value > 0.0)
    open_names = tuple(channel_values[index].name for index in open_indices)
    n_open = 1 + len(open_indices)
    phases = phase_shifts(
        mchi_gev,
        mediator_gev,
        alpha,
        velocity_km_s,
        attractive=attractive,
        lmax=lmax,
    )
    scale = max(1.0, kappa)
    prefactor_cm2 = math.pi * GEV2_TO_CM2 / (
        (mu_gev * velocity_km_s / C_KM_S) ** 2
    )
    mass_g = mchi_gev * GEV_TO_G
    sigma_inelastic_nat = 0.0
    sigma_elastic_nat = 0.0
    channel_sigma_nat = {channel.name: 0.0 for channel in channel_values}
    q_channels: dict[str, float] = {channel.name: 0.0 for channel in channel_values}
    max_probability = 0.0
    unitarity_residual = 0.0
    overlap_max = 0.0
    for angular_momentum in range(lmax + 1):
        overlap = _radial_overlap(kappa, angular_momentum)
        overlap_max = max(overlap_max, overlap)
        profile = math.exp(-((angular_momentum + 0.5) / scale) ** 2)
        matrix = np.zeros((n_open, n_open), dtype=float)
        matrix[0, 0] = _bounded_tan(phases[angular_momentum])
        for open_position, channel_index in enumerate(open_indices, start=1):
            channel = channel_values[channel_index]
            branch = channel.branching / sum(item.branching for item in channel_values)
            matrix[open_position, open_position] = 0.5 * _bounded_tan(phases[angular_momentum])
            coupling = (
                coupling_strength
                * math.sqrt(branch)
                * math.sqrt(phase_space[channel_index])
                * (overlap / (1.0 + overlap))
                * profile
            )
            matrix[0, open_position] = coupling
            matrix[open_position, 0] = coupling
        identity = np.eye(n_open, dtype=complex)
        complex_matrix = matrix.astype(complex)
        s_matrix = (identity + 1j * complex_matrix) @ np.linalg.inv(identity - 1j * complex_matrix)
        unitarity_residual = max(
            unitarity_residual,
            float(np.max(np.abs(s_matrix @ s_matrix.conj().T - identity))),
        )
        weights = 2.0 * angular_momentum + 1.0
        elastic_probability = abs(s_matrix[0, 0] - 1.0) ** 2
        sigma_elastic_nat += weights * float(elastic_probability)
        for open_position, channel_index in enumerate(open_indices, start=1):
            probability = abs(s_matrix[open_position, 0]) ** 2
            max_probability = max(max_probability, float(probability))
            sigma_inelastic_nat += weights * float(probability)
            channel_sigma_nat[channel_values[channel_index].name] += weights * float(probability)

    sigma_elastic = prefactor_cm2 * sigma_elastic_nat / mass_g
    sigma_inelastic = prefactor_cm2 * sigma_inelastic_nat / mass_g
    sigma_channels = {
        name: value * prefactor_cm2 / mass_g for name, value in channel_sigma_nat.items()
    }
    v_cgs = velocity_km_s * 1.0e5
    for channel in channel_values:
        sigma_cm2 = sigma_channels[channel.name] * mass_g
        q_channels[channel.name] = (
            2.0 * sigma_cm2 * channel.deposited_energy_gev * GEV_TO_ERG
            / (mass_g * mass_g * v_cgs * v_cgs)
        )
    q_total = sum(q_channels.values())
    mean_deposited = (
        sum(sigma_channels[channel.name] * channel.deposited_energy_gev for channel in channel_values)
        / sigma_inelastic
        if sigma_inelastic > 0.0
        else 0.0
    )
    channel_sum_residual = abs(sigma_inelastic - sum(sigma_channels.values())) / max(1.0, sigma_inelastic)
    return CoupledChannelResult(
        mchi_gev=mchi_gev,
        mediator_gev=mediator_gev,
        alpha=alpha,
        velocity_km_s=velocity_km_s,
        attractive=attractive,
        ecm_gev=ecm_gev,
        open_channels=("elastic",) + open_names,
        lmax=lmax,
        coupling_strength=coupling_strength,
        sigma_elastic_cm2_g=sigma_elastic,
        sigma_inelastic_cm2_g=sigma_inelastic,
        sigma_channels_cm2_g=sigma_channels,
        q_loss_channels_cm2_g=q_channels,
        q_loss_total_cm2_g=q_total,
        mean_deposited_energy_gev=mean_deposited,
        max_transition_probability=max_probability,
        unitarity_residual=unitarity_residual,
        channel_sum_residual=channel_sum_residual,
        radial_overlap_max=overlap_max,
    )


def build_coupled_channel_q_loss_table(
    mchi_gev: float,
    mediator_gev: float,
    alpha: float,
    channels: Sequence[NonelasticChannel],
    velocities_km_s: Sequence[float],
    *,
    coupling_strength: float = 0.8,
    attractive: bool = True,
    lmax: int | None = None,
) -> NonelasticQLossTable:
    """Adapt the surrogate reference to the existing halo-evolution contract."""

    speeds = tuple(float(value) for value in velocities_km_s)
    if len(speeds) < 2 or any(right <= left for left, right in zip(speeds, speeds[1:])):
        raise ValueError("velocities_km_s must be strictly increasing")
    values = tuple(
        coupled_channel_scattering(
            mchi_gev,
            mediator_gev,
            alpha,
            speed,
            channels,
            coupling_strength=coupling_strength,
            attractive=attractive,
            lmax=lmax,
        ).q_loss_total_cm2_g
        for speed in speeds
    )
    return NonelasticQLossTable(speeds, values)
