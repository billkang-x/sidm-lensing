"""Tidal truncation and re-virialization interface for shell histories."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable, Iterable

from gravothermal_homologous import HomologousState, evolve_homologous
from halo_profile_interface import G_PC_KMS2_MSUN
from microphysics_interface import KM_S_TO_CM_S, MSUN_TO_G, PC_TO_CM, SEC_PER_GYR


def _potential_energy_erg(state: HomologousState) -> float:
    enclosed_msun = 0.0
    potential_kms2_msun = 0.0
    for radius, mass_g in zip(state.radii_pc, state.masses_g):
        mass_msun = mass_g / MSUN_TO_G
        potential_kms2_msun -= G_PC_KMS2_MSUN * mass_msun * (enclosed_msun + 0.5 * mass_msun) / radius
        enclosed_msun += mass_msun
    return potential_kms2_msun * MSUN_TO_G * KM_S_TO_CM_S**2


def _geometry_from_edges(edges_pc: list[float], masses_g: list[float], u_erg_g: list[float], state: HomologousState) -> HomologousState:
    radii = [math.sqrt(edges_pc[i] * edges_pc[i + 1]) for i in range(len(masses_g))]
    densities = []
    for i, mass in enumerate(masses_g):
        volume_cm3 = 4.0 * math.pi / 3.0 * ((edges_pc[i + 1] * PC_TO_CM) ** 3 - (edges_pc[i] * PC_TO_CM) ** 3)
        densities.append(mass / volume_cm3)
    return HomologousState(
        t_gyr=state.t_gyr,
        radii_pc=tuple(radii),
        edges_pc=tuple(edges_pc),
        masses_g=tuple(masses_g),
        rho_g_cm3=tuple(densities),
        u_erg_g=tuple(u_erg_g),
        total_internal_erg=sum(mass * value for mass, value in zip(masses_g, u_erg_g)),
        cumulative_radiated_erg=state.cumulative_radiated_erg,
        scale_factor=state.scale_factor,
    )


def truncate_state(state: HomologousState, tidal_radius_pc: float) -> HomologousState:
    """Instantly remove material outside a spherical tidal radius."""
    if tidal_radius_pc <= state.edges_pc[0]:
        raise ValueError("tidal radius must exceed the innermost shell edge")
    if tidal_radius_pc >= state.edges_pc[-1]:
        return state
    edges = list(state.edges_pc)
    masses = list(state.masses_g)
    energies = list(state.u_erg_g)
    for index in range(len(masses)):
        rin, rout = edges[index], edges[index + 1]
        if tidal_radius_pc >= rout:
            continue
        if tidal_radius_pc <= rin:
            new_edges = edges[: index + 1]
            new_masses = masses[:index]
            new_energies = energies[:index]
        else:
            fraction = (tidal_radius_pc**3 - rin**3) / (rout**3 - rin**3)
            new_edges = edges[: index + 1] + [tidal_radius_pc]
            new_masses = masses[:index] + [masses[index] * fraction]
            new_energies = energies[:index] + [energies[index]]
        if not new_masses:
            raise ValueError("tidal radius leaves no positive-mass shell")
        return _geometry_from_edges(new_edges, new_masses, new_energies, state)
    return state


def revirialize_state(state: HomologousState) -> HomologousState:
    """Rescale specific heat at fixed shell geometry to satisfy 2U+W=0."""
    if state.total_internal_erg <= 0.0:
        raise ValueError("state must have positive internal energy")
    potential = _potential_energy_erg(state)
    factor = -potential / (2.0 * state.total_internal_erg)
    if factor <= 0.0 or not math.isfinite(factor):
        raise ValueError("tidally truncated state cannot be virialized")
    energies = tuple(value * factor for value in state.u_erg_g)
    return replace(state, u_erg_g=energies, total_internal_erg=state.total_internal_erg * factor)


def virial_ratio(state: HomologousState) -> float:
    """Return the discrete equilibrium diagnostic ``-W/(2U)``."""
    if state.total_internal_erg <= 0.0:
        raise ValueError("state must have positive internal energy")
    return -_potential_energy_erg(state) / (2.0 * state.total_internal_erg)


def apply_tidal_event(state: HomologousState, tidal_radius_pc: float) -> HomologousState:
    """Apply instantaneous stripping followed by a global re-virialization."""
    return revirialize_state(truncate_state(state, tidal_radius_pc))


def evolve_with_tidal_events(
    initial: HomologousState,
    model,
    t_end_gyr: float,
    events: Iterable[tuple[float, float]],
    qcool: Callable[[float], float] | None = None,
    cfl: float = 0.05,
) -> HomologousState:
    """Evolve between instantaneous (time, tidal-radius) stripping events."""
    if t_end_gyr <= 0.0:
        raise ValueError("t_end_gyr must be positive")
    state = initial
    elapsed = 0.0
    for event_time, tidal_radius in sorted(events):
        if event_time < elapsed or event_time > t_end_gyr:
            raise ValueError("tidal events must be ordered inside the evolution interval")
        if event_time > elapsed:
            evolved = evolve_homologous(state, model, event_time - elapsed, qcool=qcool, cfl=cfl)
            state = replace(evolved, t_gyr=event_time)
            elapsed = event_time
        state = apply_tidal_event(state, tidal_radius)
    if elapsed < t_end_gyr:
        evolved = evolve_homologous(state, model, t_end_gyr - elapsed, qcool=qcool, cfl=cfl)
        state = replace(evolved, t_gyr=t_end_gyr)
    return state
