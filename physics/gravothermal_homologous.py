"""Homologous virial-closure shell model for phase-two development.

This is an explicit intermediate model between the fixed-density thermal
control and a full gravothermal fluid solver. Shell masses are fixed, heat is
redistributed by a finite-volume diffusion operator, radiative energy is
removed through qcool(v), and a global virial closure maps the change in
total energy to a homologous radius response. It is intended for sensitivity
and interface tests, not as a replacement for a calibrated gravothermal code.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from halo_profile_interface import G_PC_KMS2_MSUN, NFWProfile
from microphysics_interface import (
    KM_S_TO_CM_S,
    MSUN_TO_G,
    PC_TO_CM,
    SEC_PER_GYR,
    cooling_time_gyr_from_qcool,
    YukawaVelocityModel,
)


@dataclass(frozen=True)
class HomologousState:
    t_gyr: float
    radii_pc: tuple[float, ...]
    edges_pc: tuple[float, ...]
    masses_g: tuple[float, ...]
    rho_g_cm3: tuple[float, ...]
    u_erg_g: tuple[float, ...]
    total_internal_erg: float
    cumulative_radiated_erg: float
    scale_factor: float

    @property
    def total_mass_msun(self) -> float:
        return sum(self.masses_g) / MSUN_TO_G


def _logspace(lo: float, hi: float, n: int) -> list[float]:
    return [10.0 ** (math.log10(lo) + i * (math.log10(hi) - math.log10(lo)) / (n - 1)) for i in range(n)]


def _shell_geometry(profile: NFWProfile, edges_pc: list[float]) -> tuple[list[float], list[float], list[float]]:
    centers = [math.sqrt(edges_pc[i] * edges_pc[i + 1]) for i in range(len(edges_pc) - 1)]
    masses = []
    rho = []
    for i, r in enumerate(centers):
        volume_pc3 = 4.0 * math.pi / 3.0 * (edges_pc[i + 1] ** 3 - edges_pc[i] ** 3)
        shell_mass = profile.spherical_mass_msun(edges_pc[i + 1]) - profile.spherical_mass_msun(edges_pc[i])
        masses.append(shell_mass * MSUN_TO_G)
        rho.append(shell_mass * MSUN_TO_G / (volume_pc3 * PC_TO_CM**3))
    return centers, masses, rho


def initialize_state(profile: NFWProfile, r_min_pc: float, r_max_pc: float, n_shells: int) -> HomologousState:
    edges = _logspace(r_min_pc, r_max_pc, n_shells + 1)
    centers, masses, rho = _shell_geometry(profile, edges)
    u = []
    for r in centers:
        enclosed = profile.spherical_mass_msun(r)
        vcirc = math.sqrt(G_PC_KMS2_MSUN * enclosed / r)
        v0 = max(vcirc / math.sqrt(2.0), 1.0e-5)
        u.append(1.5 * (v0 * KM_S_TO_CM_S) ** 2)
    internal = sum(m * value for m, value in zip(masses, u))
    return HomologousState(
        t_gyr=0.0,
        radii_pc=tuple(centers),
        edges_pc=tuple(edges),
        masses_g=tuple(masses),
        rho_g_cm3=tuple(rho),
        u_erg_g=tuple(u),
        total_internal_erg=internal,
        cumulative_radiated_erg=0.0,
        scale_factor=1.0,
    )


def _diffusion_step(
    state: HomologousState,
    model: YukawaVelocityModel,
    dt_s: float,
    transport_cross_sections_cm2_g: tuple[float, ...] | None = None,
    diffusivities_cm2_s: tuple[float, ...] | None = None,
) -> tuple[list[float], float]:
    n = len(state.radii_pc)
    conductance = _diffusion_conductances(state, model, transport_cross_sections_cm2_g, diffusivities_cm2_s)
    if not math.isfinite(dt_s) or dt_s < 0.0:
        raise ValueError("diffusion dt must be finite and nonnegative")
    d_energy = [0.0] * n
    for i, value in enumerate(conductance):
        flux = -value * (state.u_erg_g[i + 1] - state.u_erg_g[i])
        d_energy[i] -= flux * dt_s
        d_energy[i + 1] += flux * dt_s
    return [u + de / m for u, de, m in zip(state.u_erg_g, d_energy, state.masses_g)], sum(d_energy)


def _diffusion_conductances(
    state: HomologousState,
    model: YukawaVelocityModel,
    transport_cross_sections_cm2_g: tuple[float, ...] | None = None,
    diffusivities_cm2_s: tuple[float, ...] | None = None,
) -> tuple[float, ...]:
    """Shared conservative face operator, including insulating zero-D cells."""
    n = len(state.radii_pc)
    if diffusivities_cm2_s is not None:
        if transport_cross_sections_cm2_g is not None:
            raise ValueError("supply cross sections or diffusivities, not both")
        if len(diffusivities_cm2_s) != n or any(not math.isfinite(d) or d < 0 for d in diffusivities_cm2_s):
            raise ValueError("diffusivities must match shells and be finite nonnegative")
    if transport_cross_sections_cm2_g is not None and (
        len(transport_cross_sections_cm2_g) != n
        or any(not math.isfinite(sigma) or sigma <= 0.0 for sigma in transport_cross_sections_cm2_g)
    ):
        raise ValueError("shell transport cross sections must match shells and be finite positive; zero-collision limit requires another closure")
    diffusivity = list(diffusivities_cm2_s) if diffusivities_cm2_s is not None else []
    if diffusivities_cm2_s is None:
        for index, (rho, u) in enumerate(zip(state.rho_g_cm3, state.u_erg_g)):
            v0 = max(math.sqrt(2.0 * u / 3.0) / KM_S_TO_CM_S, 1.0e-5)
            sigma = model.sigma_over_m(v0) if transport_cross_sections_cm2_g is None else transport_cross_sections_cm2_g[index]
            mean_free_path = 1.0 / (rho * sigma)
            diffusivity.append(v0 * KM_S_TO_CM_S * mean_free_path / 3.0)
    conductance = []
    for i in range(n - 1):
        rface_cm = state.edges_pc[i + 1] * PC_TO_CM
        area = 4.0 * math.pi * rface_cm * rface_cm
        dr_cm = (state.radii_pc[i + 1] - state.radii_pc[i]) * PC_TO_CM
        rho_face = math.sqrt(state.rho_g_cm3[i] * state.rho_g_cm3[i + 1])
        d_face = (2.0 * diffusivity[i] * diffusivity[i + 1] / (diffusivity[i] + diffusivity[i + 1])
                  if diffusivity[i] > 0 and diffusivity[i + 1] > 0 else 0.0)
        conductance.append(area * rho_face * d_face / dr_cm)
    return tuple(conductance)


def _diffusion_stable_dt_s(
    state: HomologousState,
    model: YukawaVelocityModel,
    cfl: float,
    transport_cross_sections_cm2_g: tuple[float, ...] | None = None,
    diffusivities_cm2_s: tuple[float, ...] | None = None,
) -> float:
    """Return a conservative explicit diffusion timestep.

    The finite-volume transport operator is explicit.  For each shell we
    estimate the sum of the two neighbouring conductances divided by the
    shell mass, then require ``dt * rate < cfl``.  This keeps the transport
    substep stable even when homologous contraction raises the central
    density and shortens the mean free path.
    """
    n = len(state.radii_pc)
    if not math.isfinite(cfl) or not 0 < cfl <= 1:
        raise ValueError("diffusion CFL must lie in (0,1]")
    conductance = _diffusion_conductances(state, model, transport_cross_sections_cm2_g, diffusivities_cm2_s)
    rates = [0.0] * n
    for i, value in enumerate(conductance):
        rates[i] += value / state.masses_g[i]
        rates[i + 1] += value / state.masses_g[i + 1]
    max_rate = max(rates, default=0.0)
    return math.inf if max_rate <= 0.0 else cfl / max_rate


def evolve_homologous(
    initial: HomologousState,
    model: YukawaVelocityModel,
    t_end_gyr: float,
    qcool: Callable[[float], float] | None = None,
    cfl: float = 0.1,
    max_steps: int = 100000,
) -> HomologousState:
    """Advance the shell state with a global virial response."""
    if t_end_gyr <= 0:
        raise ValueError("t_end must be positive")
    state = initial
    target_s = t_end_gyr * SEC_PER_GYR
    elapsed_s = 0.0
    steps = 0
    while elapsed_s < target_s:
        rates = []
        tcools = []
        for rho, u in zip(state.rho_g_cm3, state.u_erg_g):
            v0 = max(math.sqrt(2.0 * u / 3.0) / KM_S_TO_CM_S, 1.0e-5)
            if qcool is None:
                tcool_s = math.inf
            else:
                tcool_s = cooling_time_gyr_from_qcool(rho, v0, qcool, n=400) * SEC_PER_GYR
            tcools.append(tcool_s)
            rates.append(0.0 if math.isinf(tcool_s) else 1.0 / tcool_s)
        dt_s = min(
            target_s - elapsed_s,
            cfl / max(rates + [1.0 / (1.0e-3 * SEC_PER_GYR)]),
            _diffusion_stable_dt_s(state, model, cfl),
        )
        u_diff, _ = _diffusion_step(state, model, dt_s)
        radiated = 0.0
        u_after = []
        for u, m, tcool_s in zip(u_diff, state.masses_g, tcools):
            loss = 0.0 if math.isinf(tcool_s) else m * u * (1.0 - math.exp(-dt_s / tcool_s))
            radiated += loss
            u_after.append(max(0.0, u - loss / m))
        old_internal = state.total_internal_erg
        # The virialized total energy is E=-U. Removing radiated energy makes
        # E more negative and therefore raises the re-virialized internal
        # energy by the same amount (negative heat capacity).
        target_internal = old_internal + radiated
        trial_internal = sum(m * u for m, u in zip(state.masses_g, u_after))
        if trial_internal <= 0 or target_internal <= 0:
            raise RuntimeError("thermal state became non-positive")
        # Virial closure: total binding energy scales as -1/a, so energy loss
        # contracts the common radius scale and raises the re-virialized u.
        scale = target_internal / old_internal
        radius_scale = 1.0 / scale
        u_scale = target_internal / trial_internal
        new_u = tuple(value * u_scale for value in u_after)
        new_edges = tuple(value * radius_scale for value in state.edges_pc)
        new_radii, new_masses, new_rho = _shell_geometry_from_fixed_masses(new_edges, state.masses_g)
        state = HomologousState(
            t_gyr=(elapsed_s + dt_s) / SEC_PER_GYR,
            radii_pc=tuple(new_radii),
            edges_pc=tuple(new_edges),
            masses_g=tuple(new_masses),
            rho_g_cm3=tuple(new_rho),
            u_erg_g=new_u,
            total_internal_erg=sum(m * value for m, value in zip(new_masses, new_u)),
            cumulative_radiated_erg=state.cumulative_radiated_erg + radiated,
            scale_factor=state.scale_factor * radius_scale,
        )
        elapsed_s += dt_s
        steps += 1
        if steps > max_steps:
            raise RuntimeError("homologous model exceeded max_steps")
    return state


def _shell_geometry_from_fixed_masses(edges_pc: tuple[float, ...], masses_g: tuple[float, ...]):
    centers = [math.sqrt(edges_pc[i] * edges_pc[i + 1]) for i in range(len(edges_pc) - 1)]
    rho = []
    for i, mass in enumerate(masses_g):
        volume = 4.0 * math.pi / 3.0 * ((edges_pc[i + 1] * PC_TO_CM) ** 3 - (edges_pc[i] * PC_TO_CM) ** 3)
        rho.append(mass / volume)
    return centers, list(masses_g), rho

