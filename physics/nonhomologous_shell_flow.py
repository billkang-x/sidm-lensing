"""Non-homologous shell-radius response control.

This is an intermediate Lagrangian control model, not a calibrated
gravothermal fluid solver.  Shell masses remain fixed during an integration
segment; finite-volume heat transport and radiative losses alter each shell's
specific energy, and each shell responds with its own small radius factor.
The geometry is then globally re-virialized using the same discrete potential
energy diagnostic as the homologous model.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable

from gravothermal_homologous import (
    HomologousState,
    _diffusion_stable_dt_s,
    _diffusion_step,
)
from microphysics_interface import (
    KM_S_TO_CM_S,
    SEC_PER_GYR,
    cooling_time_gyr_from_qcool,
)
from tidal_history_interface import revirialize_state


def _geometry_after_shell_response(
    state: HomologousState,
    shell_scales: tuple[float, ...],
) -> HomologousState:
    """Rescale shell boundaries with positive, topology-preserving factors."""
    if len(shell_scales) != len(state.masses_g):
        raise ValueError("one response factor is required per shell")
    if any(value <= 0.0 or not math.isfinite(value) for value in shell_scales):
        raise ValueError("shell response factors must be positive and finite")
    edge_scales = [shell_scales[0]]
    edge_scales.extend(
        0.5 * (shell_scales[index - 1] + shell_scales[index])
        for index in range(1, len(shell_scales))
    )
    edge_scales.append(shell_scales[-1])
    edges = []
    for index, (edge, factor) in enumerate(zip(state.edges_pc, edge_scales)):
        candidate = edge * factor
        if index > 0:
            candidate = max(candidate, edges[-1] * (1.0 + 1.0e-10))
        edges.append(candidate)
    centers = [math.sqrt(edges[i] * edges[i + 1]) for i in range(len(state.masses_g))]
    densities = []
    for i, mass in enumerate(state.masses_g):
        volume_cm3 = 4.0 * math.pi / 3.0 * (
            (edges[i + 1] * 3.0856775814913673e18) ** 3
            - (edges[i] * 3.0856775814913673e18) ** 3
        )
        densities.append(mass / volume_cm3)
    return replace(
        state,
        radii_pc=tuple(centers),
        edges_pc=tuple(edges),
        rho_g_cm3=tuple(densities),
    )


def _bounded_local_response(
    old_u: tuple[float, ...],
    trial_u: tuple[float, ...],
    minimum: float,
    maximum: float,
) -> tuple[float, ...]:
    if minimum <= 0.0 or maximum < minimum:
        raise ValueError("invalid shell response bounds")
    result = []
    for old, trial in zip(old_u, trial_u):
        if old <= 0.0 or trial <= 0.0:
            raise ValueError("specific energies must remain positive")
        result.append(min(max(old / trial, minimum), maximum))
    return tuple(result)


def evolve_nonhomologous(
    initial: HomologousState,
    model,
    t_end_gyr: float,
    qcool: Callable[[float], float] | None = None,
    cfl: float = 0.05,
    max_steps: int = 100000,
    local_response_min: float = 0.5,
    local_response_max: float = 2.0,
) -> HomologousState:
    """Advance with shell-specific radius response and global virial correction."""
    if t_end_gyr <= 0.0:
        raise ValueError("t_end_gyr must be positive")
    state = initial
    elapsed_s = 0.0
    target_s = t_end_gyr * SEC_PER_GYR
    steps = 0
    while elapsed_s < target_s:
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
        # A virialized self-gravitating system has negative heat capacity.
        # At shell level, a radiative loss dE_i therefore contributes an
        # approximate +2*dE_i/m_i response after the local contraction. This
        # preserves the global target U_new = U_old + sum_i dE_i before the
        # final discrete virial correction and avoids spreading a central
        # cooling signal over unrelated outer shells.
        target_u_tuple = tuple(
            trial + 2.0 * loss / mass
            for trial, loss, mass in zip(trial_u_tuple, shell_radiated, state.masses_g)
        )
        shell_scales = _bounded_local_response(
            state.u_erg_g,
            target_u_tuple,
            local_response_min,
            local_response_max,
        )
        geometry = _geometry_after_shell_response(state, shell_scales)
        geometry = replace(
            geometry,
            u_erg_g=trial_u_tuple,
            total_internal_erg=sum(m * u for m, u in zip(geometry.masses_g, trial_u_tuple)),
            cumulative_radiated_erg=state.cumulative_radiated_erg + radiated,
            t_gyr=(elapsed_s + dt_s) / SEC_PER_GYR,
        )
        state = revirialize_state(geometry)
        elapsed_s += dt_s
        steps += 1
        if steps > max_steps:
            raise RuntimeError("nonhomologous model exceeded max_steps")
    return state

