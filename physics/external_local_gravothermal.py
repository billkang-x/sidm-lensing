"""Dimensionless Lagrangian gravothermal evolution with a local transport law.

The external reference solver evolves the shell radius, density and specific
energy in the same normalized NFW+Plummer system used by the public profile
files.  This module ports its conduction and hydrostatic-relaxation update in
Python so the phenomenological conductivity can be replaced by the local
microphysics table.  The port is first validated against the external law;
only then is the local closure used.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Sequence

import numpy as np

from external_gravothermal_reference import ReferenceProfile


@dataclass(frozen=True)
class DimensionlessState:
    time: float
    step: int
    radii: tuple[float, ...]
    density: tuple[float, ...]
    mass: tuple[float, ...]
    internal_energy: tuple[float, ...]
    luminosity: tuple[float, ...]
    adiabatic: tuple[float, ...]


def plummer_enclosed_mass(radius: float, mass_norm: float = 0.1, scale_norm: float = 0.1) -> float:
    if radius <= 0.0 or mass_norm < 0.0 or scale_norm <= 0.0:
        raise ValueError("invalid Plummer parameters")
    return mass_norm * (1.0 + (scale_norm / radius) ** 2) ** (-1.5)


def initial_state(profile: ReferenceProfile) -> DimensionlessState:
    rho = np.asarray(profile.density, dtype=float)
    u = np.asarray(profile.internal_energy, dtype=float)
    if np.any(rho <= 0.0) or np.any(u <= 0.0):
        raise ValueError("reference profile must have positive density and energy")
    a = (2.0 / 3.0) * rho ** (-2.0 / 3.0) * u
    return DimensionlessState(
        time=0.0,
        step=0,
        radii=tuple(profile.radii),
        density=tuple(profile.density),
        mass=tuple(profile.mass),
        internal_energy=tuple(profile.internal_energy),
        luminosity=tuple(profile.luminosity),
        adiabatic=tuple(float(value) for value in a),
    )


def _state_arrays(state: DimensionlessState) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(getattr(state, name), dtype=float).copy() for name in (
        "radii", "density", "mass", "internal_energy", "luminosity", "adiabatic"
    ))


def _external_diffusivity(rho: float, u: float, *, a: float = 2.257, b: float = 1.385,
                          c: float = 0.753, sigma_hat: float = 0.5) -> float:
    speed = math.sqrt(2.0 * u / 3.0)
    denominator = a * c * sigma_hat**2 * rho * speed**2 + b
    return a * b * c * sigma_hat * speed**3 / denominator


def external_diffusivity_callback(
    *, a: float = 2.257, b: float = 1.385, c: float = 0.753, sigma_hat: float = 0.5
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    def callback(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray([_external_diffusivity(float(r), float(e), a=a, b=b, c=c, sigma_hat=sigma_hat)
                           for r, e in zip(rho, u)], dtype=float)
    return callback


def _luminosity(radii: np.ndarray, rho: np.ndarray, u: np.ndarray,
                diffusivity: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    n = len(radii)
    d = np.asarray(diffusivity(rho, u), dtype=float)
    if len(d) != n or np.any(~np.isfinite(d)) or np.any(d <= 0.0):
        raise ValueError("diffusivity callback returned invalid values")
    result = np.zeros(n, dtype=float)
    for i in range(n - 1):
        if i == 0:
            gradient = (u[1] - u[0]) / radii[1]
        else:
            gradient = (u[i + 1] - u[i]) / (radii[i + 1] - radii[i - 1])
        result[i] = -radii[i] ** 2 * gradient * (d[i] * rho[i] + d[i + 1] * rho[i + 1])
    return result


def _hydrostatic_matrix(r: np.ndarray, rho: np.ndarray, pressure: np.ndarray,
                        mhy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(r)
    m = n - 1
    matrix = np.zeros((m, m), dtype=float)
    rhs = np.zeros(m, dtype=float)

    r0 = r[0]
    r0_2 = r0 * r0
    r0_3 = r0_2 * r0
    r0_4 = r0_2 * r0_2
    r1 = r[1]
    r1_2 = r1 * r1
    r1_3 = r1_2 * r1
    r1_r0 = r1 - r0
    r1_sum = r1_2 + r1 * r0 + r0_2
    inv_r1_3_minus_r0_3 = 1.0 / (r1_r0 * r1_sum)
    matrix[0, 0] = (
        8.0 * r0 * (pressure[1] - pressure[0])
        + 20.0 * r0_4 * (pressure[0] / r0_3 + pressure[1] * inv_r1_3_minus_r0_3)
        + 3.0 * mhy[0] * r1 * r0_2 * (-rho[0] / r0_3 + rho[1] * inv_r1_3_minus_r0_3)
    )
    matrix[0, 1] = (
        mhy[0] * (rho[0] + rho[1])
        - 20.0 * r0_2 * pressure[1] * r1_2 * inv_r1_3_minus_r0_3
        - 3.0 * mhy[0] * rho[1] * r1_3 * inv_r1_3_minus_r0_3
    )
    rhs[0] = -4.0 * r0_2 * (pressure[1] - pressure[0]) - mhy[0] * (rho[0] + rho[1]) * r1

    for i in range(1, n - 2):
        ri = r[i]
        ri_2 = ri * ri
        ri_3 = ri_2 * ri
        ri_4 = ri_2 * ri_2
        rim1 = r[i - 1]
        rim1_2 = rim1 * rim1
        rim1_3 = rim1_2 * rim1
        rip1 = r[i + 1]
        rip1_2 = rip1 * rip1
        rip1_3 = rip1_2 * rip1
        left_gap = ri - rim1
        left_sum = ri_2 + ri * rim1 + rim1_2
        inv_left = 1.0 / (left_gap * left_sum)
        right_gap = rip1 - ri
        right_sum = rip1_2 + rip1 * ri + ri_2
        inv_right = 1.0 / (right_gap * right_sum)
        matrix[i, i - 1] = (
            -mhy[i] * (rho[i] + rho[i + 1])
            - 20.0 * ri_2 * pressure[i] * rim1_2 * inv_left
            + 3.0 * mhy[i] * (rip1 - rim1) * rho[i] * rim1_2 * inv_left
        )
        matrix[i, i] = (
            8.0 * ri * (pressure[i + 1] - pressure[i])
            + 20.0 * ri_4 * (pressure[i] * inv_left + pressure[i + 1] * inv_right)
            + 3.0 * mhy[i] * (rip1 - rim1) * ri_2 * (-rho[i] * inv_left + rho[i + 1] * inv_right)
        )
        matrix[i, i + 1] = (
            mhy[i] * (rho[i] + rho[i + 1])
            - 20.0 * ri_2 * pressure[i + 1] * rip1_2 * inv_right
            - 3.0 * mhy[i] * (rip1 - rim1) * rho[i + 1] * rip1_2 * inv_right
        )
        rhs[i] = -4.0 * ri_2 * (pressure[i + 1] - pressure[i]) - mhy[i] * (rho[i] + rho[i + 1]) * (rip1 - rim1)

    last = n - 2
    rl = r[last]
    rl_2 = rl * rl
    rl_3 = rl_2 * rl
    rl_4 = rl_2 * rl_2
    rlm1 = r[last - 1]
    rlm1_2 = rlm1 * rlm1
    rlm1_3 = rlm1_2 * rlm1
    rlp1 = r[last + 1]
    gap = rl - rlm1
    summ = rl_2 + rl * rlm1 + rlm1_2
    inv_left = 1.0 / (gap * summ)
    matrix[last, last - 1] = (
        -mhy[last] * (rho[last] + rho[last + 1])
        - 20.0 * rl_2 * pressure[last] * rlm1_2 * inv_left
        + 3.0 * mhy[last] * (rlp1 - rlm1) * rho[last] * rlm1_2 * inv_left
    )
    matrix[last, last] = (
        8.0 * rl * (pressure[last + 1] - pressure[last])
        + 20.0 * rl_4 * pressure[last] * inv_left
        - 3.0 * mhy[last] * (rlp1 - rlm1) * rl_2 * rho[last] * inv_left
    )
    rhs[last] = -4.0 * rl_2 * (pressure[last + 1] - pressure[last]) - mhy[last] * (rho[last] + rho[last + 1]) * (rlp1 - rlm1)
    return matrix, rhs


def _relax_once(r: np.ndarray, rho: np.ndarray, pressure: np.ndarray, mhy: np.ndarray,
                *, conservative_geometry: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix, rhs = _hydrostatic_matrix(r, rho, pressure, mhy)
    try:
        # The reference implementation calls Eigen::LLT on Hydromat.  LLT
        # consumes the lower triangle and assumes symmetry, even though the
        # assembled finite-difference matrix is not exactly symmetric. The
        # measured asymmetry must be audited, not assumed to be roundoff.
        # Mirror the lower triangle explicitly so
        # the Python port follows that solver convention rather than solving
        # the nonsymmetric matrix with a generic LU routine.
        lower_symmetric = np.tril(matrix) + np.tril(matrix, -1).T
        chol = np.linalg.cholesky(lower_symmetric)
        delta_r = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("hydrostatic relaxation matrix is singular") from exc
    drho = np.zeros(len(r) - 1, dtype=float)
    dp = np.zeros(len(r) - 1, dtype=float)
    r0 = r[0]
    r0_2 = r0 * r0
    r0_3 = r0_2 * r0
    drho[0] = -3.0 * rho[0] * r0_2 * delta_r[0] / r0_3
    dp[0] = -5.0 * pressure[0] * r0_2 * delta_r[0] / r0_3
    for i in range(1, len(r) - 1):
        ri = r[i]
        ri_2 = ri * ri
        rim1 = r[i - 1]
        rim1_2 = rim1 * rim1
        gap = ri - rim1
        summ = ri_2 + ri * rim1 + rim1_2
        inv = 1.0 / (gap * summ)
        geometric_change = ri_2 * delta_r[i] - rim1_2 * delta_r[i - 1]
        drho[i] = -3.0 * rho[i] * geometric_change * inv
        dp[i] = -5.0 * pressure[i] * geometric_change * inv
    r_new = r.copy()
    rho_new = rho.copy()
    p_new = pressure.copy()
    r_new[:-1] += delta_r
    rho_new[:-1] += drho
    p_new[:-1] += dp
    if conservative_geometry:
        # The legacy first-order drho/dp updates conserve shell volume only
        # to linear order in delta_r. Rescale exactly in this optional control
        # to retain rho*Delta(r^3) and P/rho^(5/3) at each relaxation update.
        # Initial mass-coordinate/profile mismatch is not repaired by this.
        old_volume = r**3 - np.r_[0.0, r[:-1]**3]
        new_volume = r_new**3 - np.r_[0.0, r_new[:-1]**3]
        if np.any(new_volume <= 0.0):
            raise RuntimeError("hydrostatic relaxation crossed shell boundaries")
        ratio = old_volume[:-1] / new_volume[:-1]
        rho_new[:-1] = rho[:-1] * ratio
        p_new[:-1] = pressure[:-1] * ratio ** (5.0 / 3.0)
    if np.any(r_new <= 0.0) or np.any(rho_new <= 0.0) or np.any(p_new <= 0.0):
        raise RuntimeError("hydrostatic relaxation produced a non-positive state")
    return r_new, rho_new, p_new


def _step(state: DimensionlessState, diffusivity: Callable[[np.ndarray, np.ndarray], np.ndarray],
          *, mass_norm: float, scale_norm: float, epsilon: float, relaxation_steps: int,
          use_stored_initial_luminosity: bool, maximum_dt: float = math.inf,
          conservative_geometry: bool = False) -> DimensionlessState:
    r, rho, mass, u, _, a = _state_arrays(state)
    L = np.asarray(state.luminosity, dtype=float) if (state.step == 0 and use_stored_initial_luminosity) else _luminosity(r, rho, u, diffusivity)
    coefficients = np.zeros(len(r), dtype=float)
    coefficients[0] = -(L[0] / mass[0]) / u[0]
    coefficients[1:-1] = -((L[1:-1] - L[:-2]) / (mass[1:-1] - mass[:-2])) / u[1:-1]
    maximum = float(np.max(np.abs(coefficients)))
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise RuntimeError("conduction rate is non-positive or non-finite")
    dt = min(epsilon / maximum, maximum_dt)
    u = u + coefficients * u * dt
    if np.any(u <= 0.0) or np.any(~np.isfinite(u)):
        raise RuntimeError("conduction produced non-positive energy")
    a = (2.0 / 3.0) * rho ** (-2.0 / 3.0) * u
    pressure = (2.0 / 3.0) * rho * u
    mhy = mass + np.asarray([plummer_enclosed_mass(float(radius), mass_norm, scale_norm) for radius in r])
    mhy[-1] = 0.0
    for _ in range(relaxation_steps):
        r, rho, pressure = _relax_once(r, rho, pressure, mhy, conservative_geometry=conservative_geometry)
    u = 1.5 * a * rho ** (2.0 / 3.0)
    if np.any(u <= 0.0) or np.any(~np.isfinite(u)):
        raise RuntimeError("relaxation produced non-positive energy")
    L = _luminosity(r, rho, u, diffusivity)
    return DimensionlessState(
        time=state.time + dt,
        step=state.step + 1,
        radii=tuple(float(x) for x in r),
        density=tuple(float(x) for x in rho),
        mass=tuple(float(x) for x in mass),
        internal_energy=tuple(float(x) for x in u),
        luminosity=tuple(float(x) for x in L),
        adiabatic=tuple(float(x) for x in a),
    )


def evolve(
    initial: DimensionlessState,
    diffusivity: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    mass_norm: float = 0.1,
    scale_norm: float = 0.1,
    epsilon: float = 0.001,
    relaxation_steps: int = 10,
    max_steps: int = 100000,
    t_end: float | None = None,
    save_times: Sequence[float] = (),
    use_stored_initial_luminosity: bool = True,
    max_dt: float = math.inf,
    align_save_times: bool = False,
    step_observer: Callable[[DimensionlessState, DimensionlessState], None] | None = None,
    conservative_geometry: bool = False,
) -> tuple[DimensionlessState, tuple[DimensionlessState, ...]]:
    """Evolve with optional dt cap and exact output checkpoints.

    Defaults retain the reference-port update and crossing-time snapshots.
    Exact checkpoint alignment clips the step to the next requested time;
    it changes the integration schedule and must be reported as a control.
    The observer is read-only and receives each accepted old/new state.
    """
    if not math.isfinite(epsilon) or epsilon <= 0.0 or relaxation_steps < 0 or max_steps <= 0:
        raise ValueError("invalid evolution controls")
    if math.isnan(max_dt) or max_dt <= 0.0:
        raise ValueError("max_dt must be positive")
    requested = tuple(sorted(float(value) for value in save_times))
    if any(not math.isfinite(value) or value < 0.0 for value in requested):
        raise ValueError("save times must be finite and non-negative")
    snapshots = []
    state = initial
    target = math.inf if t_end is None else float(t_end)
    if t_end is not None and not math.isfinite(target):
        raise ValueError("t_end must be finite when supplied")
    if align_save_times and any(value < initial.time for value in requested):
        raise ValueError("aligned checkpoints cannot precede the initial state")
    if target <= 0.0 and t_end is not None:
        return state, tuple()
    next_save = 0
    if align_save_times:
        while next_save < len(requested) and requested[next_save] == state.time:
            snapshots.append(state)
            next_save += 1
    while state.step < max_steps and state.time < target:
        maximum_dt = min(target - state.time, max_dt)
        if align_save_times and next_save < len(requested):
            maximum_dt = min(maximum_dt, requested[next_save] - state.time)
        previous = state
        state = _step(
            state, diffusivity,
            mass_norm=mass_norm,
            scale_norm=scale_norm,
            epsilon=epsilon,
            relaxation_steps=relaxation_steps,
            use_stored_initial_luminosity=use_stored_initial_luminosity,
            maximum_dt=maximum_dt,
            conservative_geometry=conservative_geometry,
        )
        if state.time <= previous.time:
            raise RuntimeError("time step cannot advance floating-point time")
        if step_observer is not None:
            step_observer(previous, state)
        while next_save < len(requested) and state.time >= requested[next_save]:
            snapshots.append(state)
            next_save += 1
        if t_end is None and state.step >= max_steps:
            break
    if t_end is not None and state.time < target:
        raise RuntimeError(f"evolution reached max_steps before t_end (t={state.time:.6g}, target={target:.6g})")
    return state, tuple(snapshots)


def central_history(states: Sequence[DimensionlessState]) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    return (
        tuple(state.time for state in states),
        tuple(state.density[0] for state in states),
        tuple(state.internal_energy[0] for state in states),
    )
