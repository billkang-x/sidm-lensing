"""Pressure-regularized mass-coordinate gravothermal control.

This module is an intermediate closure between the homologous shell model and
a calibrated spherical gravothermal fluid solver.  Shell masses stay fixed,
finite-volume SIDM transport and radiative losses update the specific energy,
and a pressure-gradient regularizer smooths the local negative-heat-capacity
response before shell radii are moved.  The regularizer is deliberately
explicit so its effect can be varied and audited.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from gravothermal_homologous import (
    HomologousState,
    _diffusion_stable_dt_s,
    _diffusion_step,
)
from halo_profile_interface import G_PC_KMS2_MSUN
from microphysics_interface import (
    KM_S_TO_CM_S,
    MSUN_TO_G,
    PC_TO_CM,
    SEC_PER_GYR,
    cooling_time_gyr_from_qcool,
)
from continuous_tidal_history import _rescale_geometry
from nonhomologous_shell_flow import _geometry_after_shell_response
from tidal_history_interface import revirialize_state


@dataclass(frozen=True)
class PressureClosureParameters:
    """Numerical closure controls, exposed for hierarchical marginalization."""

    pressure_smoothing: float = 0.50
    response_fraction: float = 0.10
    radius_response_min: float = 0.90
    radius_response_max: float = 1.10
    external_pressure_erg_cm3: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.pressure_smoothing <= 1.0:
            raise ValueError("pressure_smoothing must lie in [0, 1]")
        if not 0.0 <= self.response_fraction <= 1.0:
            raise ValueError("response_fraction must lie in [0, 1]")
        if not 0.0 < self.radius_response_min <= 1.0 <= self.radius_response_max:
            raise ValueError("radius response bounds must straddle one")
        if self.external_pressure_erg_cm3 < 0.0 or not math.isfinite(self.external_pressure_erg_cm3):
            raise ValueError("external pressure must be finite and non-negative")


def shell_pressure_erg_cm3(state: HomologousState) -> tuple[float, ...]:
    """Return isotropic pressure P=2 rho u/3 for each shell."""
    return tuple(2.0 * rho * u / 3.0 for rho, u in zip(state.rho_g_cm3, state.u_erg_g))


def hydrostatic_residuals(state: HomologousState) -> tuple[float, ...]:
    """Return dimensionless interface residuals for dP/dr=-rho GM/r^2.

    The residual is normalized by ``|rho g| + |dP/dr|``.  A perfectly smooth
    hydrostatic profile is therefore close to zero, while the sign retains
    whether the numerical pressure gradient is too shallow or too steep.
    """
    if len(state.masses_g) < 2:
        return ()
    pressure = shell_pressure_erg_cm3(state)
    enclosed_msun = 0.0
    values = []
    for index in range(len(state.masses_g) - 1):
        enclosed_msun += state.masses_g[index] / MSUN_TO_G
        radius_pc = state.edges_pc[index + 1]
        dr_cm = (state.radii_pc[index + 1] - state.radii_pc[index]) * PC_TO_CM
        dpressure_dr = (pressure[index + 1] - pressure[index]) / dr_cm
        rho_face = math.sqrt(state.rho_g_cm3[index] * state.rho_g_cm3[index + 1])
        gravity = (
            G_PC_KMS2_MSUN
            * enclosed_msun
            / max(radius_pc * radius_pc, 1.0e-300)
            * KM_S_TO_CM_S**2
            / PC_TO_CM
        )
        target = -rho_face * gravity
        denominator = max(abs(dpressure_dr) + abs(target), 1.0e-300)
        values.append((dpressure_dr - target) / denominator)
    return tuple(values)


def hydrostatic_rms(state: HomologousState) -> float:
    """Return the RMS dimensionless hydrostatic residual."""
    values = hydrostatic_residuals(state)
    return math.sqrt(sum(value * value for value in values) / len(values)) if values else 0.0


def _smooth_log_energy(values: tuple[float, ...], strength: float) -> tuple[float, ...]:
    if not values:
        return values
    logs = [math.log(max(value, 1.0e-300)) for value in values]
    smoothed = []
    for index, value in enumerate(logs):
        neighbours = [value]
        if index > 0:
            neighbours.append(logs[index - 1])
        if index + 1 < len(logs):
            neighbours.append(logs[index + 1])
        local_mean = sum(neighbours) / len(neighbours)
        smoothed.append(math.exp((1.0 - strength) * value + strength * local_mean))
    return tuple(smoothed)


def _regularized_target_energy(
    old_u: tuple[float, ...],
    trial_u: tuple[float, ...],
    shell_radiated_erg: tuple[float, ...],
    masses_g: tuple[float, ...],
    smoothing: float,
) -> tuple[float, ...]:
    """Build a local negative-heat-capacity target and pressure-smooth it."""
    raw = tuple(
        trial + 2.0 * radiated / mass
        for trial, radiated, mass in zip(trial_u, shell_radiated_erg, masses_g)
    )
    smoothed = _smooth_log_energy(raw, smoothing)
    # The smoothing is a redistribution of the response, not a new energy
    # source.  Rescale its mass-weighted excess to preserve sum(m*du)=2L.
    old_total = sum(mass * value for mass, value in zip(masses_g, trial_u))
    target_excess = 2.0 * sum(shell_radiated_erg)
    smooth_excess = sum(
        mass * (value - trial)
        for mass, value, trial in zip(masses_g, smoothed, trial_u)
    )
    if smooth_excess > 0.0 and target_excess >= 0.0:
        correction = target_excess / smooth_excess
        smoothed = tuple(
            max(trial + correction * (value - trial), 1.0e-40)
            for trial, value in zip(trial_u, smoothed)
        )
    # Keep a finite positive reference in diagnostics and guard pathological
    # custom qcool callbacks that return a non-finite value.
    if old_total <= 0.0 or any(not math.isfinite(value) for value in smoothed):
        raise RuntimeError(
            "regularized thermal state became non-positive or non-finite "
            f"(old_total={old_total:.6e}, trial_min={min(trial_u):.6e}, "
            f"trial_max={max(trial_u):.6e}, smooth_min={min(smoothed):.6e}, "
            f"smooth_max={max(smoothed):.6e})"
        )
    return smoothed


def evolve_pressure_regularized(
    initial: HomologousState,
    model,
    t_end_gyr: float,
    qcool: Callable[[float], float] | None = None,
    closure: PressureClosureParameters = PressureClosureParameters(),
    cfl: float = 0.05,
    max_steps: int = 100000,
) -> HomologousState:
    """Advance a shell state with pressure-regularized local response."""
    if t_end_gyr <= 0.0:
        raise ValueError("t_end_gyr must be positive")
    state = initial
    elapsed_s = 0.0
    target_s = t_end_gyr * SEC_PER_GYR
    steps = 0
    while elapsed_s < target_s:
        old_internal = state.total_internal_erg
        tcools_s = []
        rates = []
        for rho, u in zip(state.rho_g_cm3, state.u_erg_g):
            velocity = max(math.sqrt(2.0 * u / 3.0) / KM_S_TO_CM_S, 1.0e-5)
            if qcool is None:
                tcool_s = math.inf
            else:
                tcool_s = cooling_time_gyr_from_qcool(rho, velocity, qcool, n=400) * SEC_PER_GYR
            tcools_s.append(tcool_s)
            rates.append(0.0 if math.isinf(tcool_s) else 1.0 / tcool_s)
        dt_s = min(
            target_s - elapsed_s,
            cfl / max(rates + [1.0 / (1.0e-3 * SEC_PER_GYR)]),
            _diffusion_stable_dt_s(state, model, cfl),
        )
        diffused_u, _ = _diffusion_step(state, model, dt_s)
        trial_u = []
        shell_radiated = []
        radiated = 0.0
        for u, mass, tcool_s in zip(diffused_u, state.masses_g, tcools_s):
            loss = 0.0 if math.isinf(tcool_s) else mass * u * (1.0 - math.exp(-dt_s / tcool_s))
            radiated += loss
            shell_radiated.append(loss)
            trial_u.append(max(u - loss / mass, 1.0e-40))
        trial_u_tuple = tuple(trial_u)
        target_u = _regularized_target_energy(
            state.u_erg_g,
            trial_u_tuple,
            tuple(shell_radiated),
            state.masses_g,
            closure.pressure_smoothing,
        )
        # Apply only a controlled fraction of the quasi-static radius change.
        # This is the explicit relaxation of the pressure/momentum closure.
        desired = []
        for old, target in zip(state.u_erg_g, target_u):
            logarithmic_change = math.log(old / target)
            factor = math.exp(closure.response_fraction * logarithmic_change)
            desired.append(min(max(factor, closure.radius_response_min), closure.radius_response_max))
        if closure.external_pressure_erg_cm3 > 0.0:
            outer_pressure = shell_pressure_erg_cm3(state)[-1]
            boundary_weight = min(1.0, closure.external_pressure_erg_cm3 / max(outer_pressure, 1.0e-300))
            desired[-1] = (1.0 - boundary_weight) * desired[-1] + boundary_weight
        geometry = _geometry_after_shell_response(state, tuple(desired))
        geometry = geometry.__class__(
            t_gyr=(elapsed_s + dt_s) / SEC_PER_GYR,
            radii_pc=geometry.radii_pc,
            edges_pc=geometry.edges_pc,
            masses_g=geometry.masses_g,
            rho_g_cm3=geometry.rho_g_cm3,
            u_erg_g=trial_u_tuple,
            total_internal_erg=sum(mass * value for mass, value in zip(geometry.masses_g, trial_u_tuple)),
            cumulative_radiated_erg=state.cumulative_radiated_erg + radiated,
            scale_factor=state.scale_factor,
        )
        state = revirialize_state(geometry)
        # The local radius response fixes the shape, while a final homologous
        # energy correction enforces the global gravothermal bookkeeping:
        # U_new = U_old + E_radiated.  The correction preserves 2U+W=0 because
        # both the discrete potential and the virialized thermal energy scale
        # as 1/a under a common radius factor a.
        target_internal = old_internal + radiated
        if target_internal <= 0.0 or not math.isfinite(target_internal):
            raise RuntimeError("target internal energy became non-positive or non-finite")
        global_radius_scale = state.total_internal_erg / target_internal
        if global_radius_scale <= 0.0 or not math.isfinite(global_radius_scale):
            raise RuntimeError("global energy correction became non-positive or non-finite")
        state = _rescale_geometry(state, global_radius_scale)
        elapsed_s += dt_s
        steps += 1
        if steps > max_steps:
            raise RuntimeError("pressure-regularized model exceeded max_steps")
    return state
