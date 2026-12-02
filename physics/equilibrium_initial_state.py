"""Equilibrium NFW shell initial conditions from the isotropic Jeans equation."""

from __future__ import annotations

import math

from gravothermal_homologous import HomologousState, initialize_state
from halo_profile_interface import G_PC_KMS2_MSUN, NFWProfile
from microphysics_interface import KM_S_TO_CM_S, MSUN_TO_G


def _logspace(lo: float, hi: float, n: int) -> list[float]:
    if lo <= 0.0 or hi <= lo or n < 2:
        raise ValueError("invalid logarithmic integration grid")
    return [math.exp(math.log(lo) + i * (math.log(hi) - math.log(lo)) / (n - 1)) for i in range(n)]


def isotropic_jeans_sigma_r2_km2_s2(
    profile: NFWProfile,
    radius_pc: float,
    outer_radius_pc: float,
    n_grid: int = 4097,
) -> float:
    """Solve sigma_r^2=rho^-1 integral_r^R rho GM/s^2 ds.

    The boundary condition is zero radial pressure at ``outer_radius_pc``.
    The profile is truncated at that radius for the purpose of the initial
    condition; this is a collisionless equilibrium diagnostic, not yet a
    formation-history model.
    """
    if radius_pc <= 0.0 or outer_radius_pc <= radius_pc:
        raise ValueError("radius must lie inside the positive outer radius")
    grid = _logspace(radius_pc, outer_radius_pc, n_grid)
    integrand = []
    for radius in grid:
        density = profile.density_msun_pc3(radius)
        enclosed = profile.spherical_mass_msun(radius)
        integrand.append(density * G_PC_KMS2_MSUN * enclosed / (radius * radius))
    integral = 0.0
    for i in range(n_grid - 1, 0, -1):
        integral += 0.5 * (grid[i] - grid[i - 1]) * (integrand[i] + integrand[i - 1])
    return integral / profile.density_msun_pc3(radius_pc)


def initialize_jeans_state(
    profile: NFWProfile,
    r_min_pc: float,
    r_max_pc: float,
    n_shells: int,
    n_grid: int = 4097,
    enforce_global_virial: bool = True,
) -> HomologousState:
    """Build the same shell geometry as ``initialize_state`` with Jeans heat."""
    if n_grid < 33:
        raise ValueError("Jeans integration grid is too small")
    base = initialize_state(profile, r_min_pc, r_max_pc, n_shells)
    sigma_r2 = tuple(
        isotropic_jeans_sigma_r2_km2_s2(profile, radius, r_max_pc, n_grid=n_grid)
        for radius in base.radii_pc
    )
    # Isotropic 3D specific internal energy is (3/2) sigma_r^2.
    u = tuple(1.5 * value * KM_S_TO_CM_S**2 for value in sigma_r2)
    internal = sum(mass * value for mass, value in zip(base.masses_g, u))
    if enforce_global_virial:
        # The Jeans integral is continuous, while the shell potential audit
        # uses a midpoint/self-mass discretization. Correct the tiny
        # discretization mismatch without changing the radial temperature
        # shape, so the state satisfies the discrete global virial identity.
        enclosed_msun = 0.0
        potential_kms2_msun = 0.0
        for radius, mass_g in zip(base.radii_pc, base.masses_g):
            mass_msun = mass_g / MSUN_TO_G
            potential_kms2_msun -= (
                G_PC_KMS2_MSUN * mass_msun * (enclosed_msun + 0.5 * mass_msun) / radius
            )
            enclosed_msun += mass_msun
        potential = potential_kms2_msun * MSUN_TO_G * KM_S_TO_CM_S**2
        correction = -potential / (2.0 * internal)
        u = tuple(value * correction for value in u)
        internal *= correction
    return HomologousState(
        t_gyr=base.t_gyr,
        radii_pc=base.radii_pc,
        edges_pc=base.edges_pc,
        masses_g=base.masses_g,
        rho_g_cm3=base.rho_g_cm3,
        u_erg_g=u,
        total_internal_erg=internal,
        cumulative_radiated_erg=0.0,
        scale_factor=1.0,
    )
