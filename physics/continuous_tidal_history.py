"""Continuous tidal-loss and tidal-heating controls for shell histories.

The implementation deliberately stays at the intermediate-model level.  A
tidal history is represented by a sequence of small truncation events.  Each
event removes material outside the instantaneous tidal radius, restores the
discrete virial relation, and optionally injects a fraction of the potential
energy released by stripping.  The heating prescription is a sensitivity
control, not a calibrated orbital-heating model.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable

from gravothermal_homologous import HomologousState, evolve_homologous
from halo_profile_interface import G_PC_KMS2_MSUN
from microphysics_interface import KM_S_TO_CM_S, MSUN_TO_G, PC_TO_CM, SEC_PER_GYR
from tidal_history_interface import (
    _potential_energy_erg,
    revirialize_state,
    truncate_state,
)


def _rescale_geometry(state: HomologousState, radius_scale: float) -> HomologousState:
    """Apply a homologous radius change while keeping shell masses fixed."""
    if radius_scale <= 0.0 or not math.isfinite(radius_scale):
        raise ValueError("radius scale must be positive and finite")
    edges = tuple(value * radius_scale for value in state.edges_pc)
    radii = tuple(math.sqrt(edges[i] * edges[i + 1]) for i in range(len(state.masses_g)))
    densities = []
    for i, mass in enumerate(state.masses_g):
        volume_cm3 = 4.0 * math.pi / 3.0 * (
            (edges[i + 1] * PC_TO_CM) ** 3 - (edges[i] * PC_TO_CM) ** 3
        )
        densities.append(mass / volume_cm3)
    energies = tuple(value / radius_scale for value in state.u_erg_g)
    return replace(
        state,
        radii_pc=radii,
        edges_pc=edges,
        rho_g_cm3=tuple(densities),
        u_erg_g=energies,
        total_internal_erg=sum(mass * value for mass, value in zip(state.masses_g, energies)),
        scale_factor=state.scale_factor * radius_scale,
    )


def apply_continuous_tidal_step(
    state: HomologousState,
    tidal_radius_pc: float,
    heating_efficiency: float = 0.0,
) -> tuple[HomologousState, float]:
    """Apply one small stripping step and return state plus injected heat.

    ``heating_efficiency`` is the fraction of the positive potential-energy
    release ``W_after - W_before`` injected into the surviving halo.  The
    energy is converted into a homologous expansion before the final state is
    returned, so the output still satisfies ``2U+W=0``.
    """
    if not 0.0 <= heating_efficiency < 1.0:
        raise ValueError("heating_efficiency must lie in [0, 1)")
    before_w = _potential_energy_erg(state)
    stripped = truncate_state(state, tidal_radius_pc)
    after_w = _potential_energy_erg(stripped)
    virialized = revirialize_state(stripped)
    released = max(0.0, after_w - before_w)
    injected = heating_efficiency * released
    if injected <= 0.0:
        return virialized, 0.0
    current_u = virialized.total_internal_erg
    target_u = current_u - injected
    if target_u <= 0.0:
        raise ValueError("tidal heating exceeds the surviving halo binding energy")
    expanded = _rescale_geometry(virialized, current_u / target_u)
    return expanded, injected


def tidal_radius_schedule(
    initial_radius_pc: float,
    final_radius_pc: float,
    t_end_gyr: float,
    n_events: int,
) -> tuple[tuple[float, float], ...]:
    """Return linearly shrinking tidal-radius events over ``(0, t_end]``."""
    if t_end_gyr <= 0.0 or n_events < 1:
        raise ValueError("t_end_gyr must be positive and n_events must be >= 1")
    if final_radius_pc <= 0.0 or initial_radius_pc <= 0.0:
        raise ValueError("tidal radii must be positive")
    return tuple(
        (
            t_end_gyr * (index + 1) / n_events,
            initial_radius_pc + (final_radius_pc - initial_radius_pc) * (index + 1) / n_events,
        )
        for index in range(n_events)
    )


def evolve_continuous_tidal_history(
    initial: HomologousState,
    model,
    t_end_gyr: float,
    final_tidal_radius_pc: float,
    n_events: int,
    qcool: Callable[[float], float] | None = None,
    heating_efficiency: float = 0.0,
    cfl: float = 0.05,
) -> tuple[HomologousState, tuple[HomologousState, ...], float]:
    """Evolve cooling/transport while applying a continuous tidal history.

    The initial tidal radius is the outer edge of the starting shell grid.
    The returned tuple contains the final state, event snapshots, and total
    injected tidal heat.
    """
    schedule = tidal_radius_schedule(initial.edges_pc[-1], final_tidal_radius_pc, t_end_gyr, n_events)
    state = initial
    snapshots: list[HomologousState] = []
    elapsed = 0.0
    injected_total = 0.0
    for event_time, tidal_radius in schedule:
        interval = event_time - elapsed
        if interval > 0.0:
            evolved = evolve_homologous(state, model, interval, qcool=qcool, cfl=cfl)
            state = replace(evolved, t_gyr=event_time)
        state, injected = apply_continuous_tidal_step(state, tidal_radius, heating_efficiency)
        state = replace(state, t_gyr=event_time)
        injected_total += injected
        snapshots.append(state)
        elapsed = event_time
    return state, tuple(snapshots), injected_total


def evolve_with_orbit_tidal_schedule(
    initial: HomologousState,
    model,
    schedule: tuple[tuple[float, float, float], ...],
    qcool: Callable[[float], float] | None = None,
    heating_efficiency: float = 0.0,
    cfl: float = 0.05,
) -> tuple[HomologousState, tuple[HomologousState, ...], float]:
    """Evolve using an externally generated ``(time, rt, cumulative_rt)`` schedule.

    The third schedule column is retained for diagnostics; stripping uses the
    instantaneous radius in the second column.  Since truncation only removes
    material, later larger radii naturally leave the already stripped state
    unchanged.  Times are interpreted as absolute Gyr from the initial state.
    """
    if not schedule:
        raise ValueError("schedule must contain at least one event")
    state = initial
    elapsed = 0.0
    snapshots: list[HomologousState] = []
    injected_total = 0.0
    for event_time, tidal_radius, _cumulative_radius in schedule:
        if event_time <= elapsed or tidal_radius <= 0.0:
            raise ValueError("schedule times and tidal radii must be increasing and positive")
        evolved = evolve_homologous(state, model, event_time - elapsed, qcool=qcool, cfl=cfl)
        state = replace(evolved, t_gyr=event_time)
        state, injected = apply_continuous_tidal_step(state, tidal_radius, heating_efficiency)
        state = replace(state, t_gyr=event_time)
        injected_total += injected
        snapshots.append(state)
        elapsed = event_time
    return state, tuple(snapshots), injected_total

