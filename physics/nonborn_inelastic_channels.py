"""Optical S-matrix prototype for non-Born inelastic loss channels.

This module deliberately separates a channel-resolved loss interface from the
real phase-shift benchmark in :mod:`nonborn_yukawa_scattering`.  The real
Yukawa phase shifts supply the elastic background.  A phenomenological
partial-wave absorption probability then represents unresolved inelastic
physics such as excitation or radiative bound-state formation:

    S_l = sqrt(1 - p_l) exp(2 i delta_l),
    sigma_inel = pi/k^2 sum_l (2l+1) p_l.

The absorption strength and angular-momentum profile are calibration
parameters, not predictions of the Born elastic model.  The outputs are
therefore suitable for conservation and interface tests, but must not be used
as a physical posterior before a coupled-channel or high-fidelity reference
calibrates p_l(v).
"""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_right
import math
from typing import Callable, Mapping, Sequence

from microphysics_interface import (
    C_KM_S,
    GEV2_TO_CM2,
    GEV_TO_ERG,
    GEV_TO_G,
)
from nonborn_yukawa_scattering import phase_shifts, dimensionless_parameters


@dataclass(frozen=True)
class NonelasticChannel:
    """One unresolved inelastic channel.

    ``threshold_gev`` is the minimum center-of-mass energy.  Once open,
    ``deposited_energy_gev`` is the energy removed from the dark-matter kinetic
    sector.  The prototype requires this to be no larger than the threshold,
    which makes the kinematic audit conservative.
    """

    name: str
    threshold_gev: float
    deposited_energy_gev: float
    branching: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("channel name must be non-empty")
        if self.threshold_gev < 0.0 or self.deposited_energy_gev < 0.0:
            raise ValueError("channel energies must be non-negative")
        if self.deposited_energy_gev > self.threshold_gev:
            raise ValueError("deposited energy cannot exceed threshold energy")
        if self.branching < 0.0:
            raise ValueError("branching must be non-negative")


@dataclass(frozen=True)
class NonelasticScatteringResult:
    """Channel-resolved optical-model observables."""

    mchi_gev: float
    mediator_gev: float
    alpha: float
    velocity_km_s: float
    attractive: bool
    eta_b: float
    kappa: float
    lmax: int
    ecm_gev: float
    absorption_strength: float
    sigma_elastic_cm2_g: float
    sigma_inelastic_cm2_g: float
    sigma_channels_cm2_g: Mapping[str, float]
    q_loss_channels_cm2_g: Mapping[str, float]
    q_loss_total_cm2_g: float
    mean_deposited_energy_gev: float
    max_partial_wave_absorption: float
    unitarity_residual: float
    angular_momentum_residual: float


@dataclass(frozen=True)
class NonelasticQLossTable:
    """Piecewise-linear q_loss(v) adapter for halo-evolution callbacks.

    The table is deliberately explicit about its interpolation domain.  Below
    the first tabulated speed it returns zero (the intended use starts below
    the first open threshold); above the last speed it clamps to the endpoint
    and records that the caller should extend the table before interpreting a
    high-speed result physically.
    """

    velocities_km_s: tuple[float, ...]
    q_loss_cm2_g: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.velocities_km_s) < 2 or len(self.velocities_km_s) != len(self.q_loss_cm2_g):
            raise ValueError("q_loss table needs at least two matched points")
        if any(
            not math.isfinite(value) or value <= 0.0
            for value in self.velocities_km_s
        ):
            raise ValueError("table velocities must be finite and positive")
        if any(
            right <= left
            for left, right in zip(self.velocities_km_s, self.velocities_km_s[1:])
        ):
            raise ValueError("table velocities must be strictly increasing")
        if any(
            not math.isfinite(value) or value < 0.0
            for value in self.q_loss_cm2_g
        ):
            raise ValueError("table q_loss values must be finite and non-negative")

    def evaluate(self, velocity_km_s: float) -> float:
        if not math.isfinite(velocity_km_s):
            raise ValueError("velocity must be finite")
        if velocity_km_s <= 0.0:
            return 0.0
        if velocity_km_s < self.velocities_km_s[0]:
            return 0.0
        if velocity_km_s >= self.velocities_km_s[-1]:
            return self.q_loss_cm2_g[-1]
        index = bisect_right(self.velocities_km_s, velocity_km_s) - 1
        left_v = self.velocities_km_s[index]
        right_v = self.velocities_km_s[index + 1]
        weight = (velocity_km_s - left_v) / (right_v - left_v)
        return self.q_loss_cm2_g[index] + weight * (
            self.q_loss_cm2_g[index + 1] - self.q_loss_cm2_g[index]
        )

    def callback(self) -> Callable[[float], float]:
        """Return the callback signature consumed by halo evolution modules."""
        return self.evaluate


def build_q_loss_table(
    mchi_gev: float,
    mediator_gev: float,
    alpha: float,
    channels: Sequence[NonelasticChannel],
    velocities_km_s: Sequence[float],
    *,
    absorption_strength: float = 0.5,
    attractive: bool = True,
    lmax: int | None = None,
) -> NonelasticQLossTable:
    """Evaluate the optical model on a fixed speed grid for repeated calls."""
    speeds = tuple(float(value) for value in velocities_km_s)
    if len(speeds) < 2 or any(right <= left for left, right in zip(speeds, speeds[1:])):
        raise ValueError("velocities_km_s must be strictly increasing")
    values = tuple(
        nonelastic_scattering(
            mchi_gev,
            mediator_gev,
            alpha,
            speed,
            channels,
            absorption_strength=absorption_strength,
            attractive=attractive,
            lmax=lmax,
        ).q_loss_total_cm2_g
        for speed in speeds
    )
    return NonelasticQLossTable(speeds, values)


def _validate_channels(channels: Sequence[NonelasticChannel]) -> tuple[NonelasticChannel, ...]:
    values = tuple(channels)
    if not values:
        raise ValueError("at least one inelastic channel is required")
    total_branching = sum(channel.branching for channel in values)
    if total_branching <= 0.0:
        raise ValueError("channel branching sum must be positive")
    return values


def _phase_space_factor(ecm_gev: float, threshold_gev: float) -> float:
    if ecm_gev <= threshold_gev:
        return 0.0
    return math.sqrt(max(0.0, 1.0 - threshold_gev / ecm_gev))


def _absorption_profile(
    lmax: int,
    kappa: float,
    openness: float,
    absorption_strength: float,
) -> tuple[float, ...]:
    """Return bounded p_l for a smooth finite-impact-parameter core profile."""
    scale = max(1.0, kappa)
    return tuple(
        min(1.0, max(0.0, absorption_strength * openness * math.exp(-((ell + 0.5) / scale) ** 2)))
        for ell in range(lmax + 1)
    )


def nonelastic_scattering(
    mchi_gev: float,
    mediator_gev: float,
    alpha: float,
    velocity_km_s: float,
    channels: Sequence[NonelasticChannel],
    *,
    absorption_strength: float = 0.5,
    attractive: bool = True,
    lmax: int | None = None,
) -> NonelasticScatteringResult:
    """Compute a channel-resolved optical loss benchmark.

    The result enforces partial-wave unitarity by construction.  It does not
    infer the absorption profile from the elastic Yukawa potential; that is the
    explicit calibration target for a coupled-channel calculation.
    """
    if mchi_gev <= 0.0 or mediator_gev <= 0.0 or alpha < 0.0 or velocity_km_s <= 0.0:
        raise ValueError("masses, coupling, and velocity are invalid")
    if absorption_strength < 0.0 or absorption_strength > 1.0:
        raise ValueError("absorption_strength must lie in [0, 1]")
    channel_values = _validate_channels(channels)
    eta_b, kappa = dimensionless_parameters(mchi_gev, mediator_gev, alpha, velocity_km_s)
    if lmax is None:
        lmax = max(8, int(math.ceil(kappa + 10.0)))
    if lmax < 0 or lmax > 100:
        raise ValueError("lmax must lie between 0 and 100")

    mu_gev = mchi_gev / 2.0
    ecm_gev = 0.5 * mu_gev * (velocity_km_s / C_KM_S) ** 2
    phase_space = {
        channel.name: _phase_space_factor(ecm_gev, channel.threshold_gev)
        for channel in channel_values
    }
    weighted_open = sum(channel.branching * phase_space[channel.name] for channel in channel_values)
    branch_sum = sum(channel.branching for channel in channel_values)
    openness = min(1.0, weighted_open / branch_sum)
    p_l = _absorption_profile(lmax, kappa, openness, absorption_strength)

    phase = phase_shifts(
        mchi_gev,
        mediator_gev,
        alpha,
        velocity_km_s,
        attractive=attractive,
        lmax=lmax,
    )
    k_phys_gev = mu_gev * velocity_km_s / C_KM_S
    prefactor_cm2 = math.pi * GEV2_TO_CM2 / (k_phys_gev * k_phys_gev)
    mass_g = mchi_gev * GEV_TO_G
    sigma_inel_nat = sum((2.0 * ell + 1.0) * p_l[ell] for ell in range(lmax + 1))
    sigma_inelastic_cm2_g = prefactor_cm2 * sigma_inel_nat / mass_g

    sigma_elastic_nat = 0.0
    unitarity_residual = 0.0
    for ell in range(lmax + 1):
        s_abs = math.sqrt(max(0.0, 1.0 - p_l[ell]))
        unitarity_residual = max(
            unitarity_residual,
            abs(s_abs * s_abs + p_l[ell] - 1.0),
        )
        s_real = s_abs * math.cos(2.0 * phase[ell])
        s_imag = s_abs * math.sin(2.0 * phase[ell])
        sigma_elastic_nat += (2.0 * ell + 1.0) * ((1.0 - s_real) ** 2 + s_imag**2)
    sigma_elastic_cm2_g = prefactor_cm2 * sigma_elastic_nat / mass_g

    open_weights = {
        channel.name: channel.branching * phase_space[channel.name]
        for channel in channel_values
    }
    open_sum = sum(open_weights.values())
    fractions = {
        name: (weight / open_sum if open_sum > 0.0 else 0.0)
        for name, weight in open_weights.items()
    }
    sigma_channels = {
        name: sigma_inelastic_cm2_g * fractions[name] for name in fractions
    }
    q_channels: dict[str, float] = {}
    v_cgs = velocity_km_s * 1.0e5
    for channel in channel_values:
        sigma_cm2 = sigma_channels[channel.name] * mass_g
        q_channels[channel.name] = (
            2.0
            * sigma_cm2
            * channel.deposited_energy_gev
            * GEV_TO_ERG
            / (mass_g * mass_g * v_cgs * v_cgs)
        )
    q_total = sum(q_channels.values())
    angular_total = sum((2.0 * ell + 1.0) * p_l[ell] for ell in range(lmax + 1))
    angular_channel_total = sum(
        fraction * angular_total for fraction in fractions.values()
    )
    if sigma_inelastic_cm2_g > 0.0:
        mean_deposited = sum(
            sigma_channels[channel.name] * channel.deposited_energy_gev
            for channel in channel_values
        ) / sigma_inelastic_cm2_g
    else:
        mean_deposited = 0.0

    return NonelasticScatteringResult(
        mchi_gev=mchi_gev,
        mediator_gev=mediator_gev,
        alpha=alpha,
        velocity_km_s=velocity_km_s,
        attractive=attractive,
        eta_b=eta_b,
        kappa=kappa,
        lmax=lmax,
        ecm_gev=ecm_gev,
        absorption_strength=absorption_strength,
        sigma_elastic_cm2_g=sigma_elastic_cm2_g,
        sigma_inelastic_cm2_g=sigma_inelastic_cm2_g,
        sigma_channels_cm2_g=sigma_channels,
        q_loss_channels_cm2_g=q_channels,
        q_loss_total_cm2_g=q_total,
        mean_deposited_energy_gev=mean_deposited,
        max_partial_wave_absorption=max(p_l) if p_l else 0.0,
        unitarity_residual=unitarity_residual,
        angular_momentum_residual=(
            abs(angular_total - angular_channel_total) / max(1.0, angular_total)
        ),
    )

