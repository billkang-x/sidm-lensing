"""Map simple host-orbit priors to subhalo tidal radii and B1938 masses."""

from __future__ import annotations

import json
import math
from pathlib import Path

from equilibrium_initial_state import initialize_jeans_state
from gravothermal_homologous_demo import HomologousProjectedProfile
from halo_profile_interface import fit_nfw_from_projected_masses
from lens_likelihood_interface import ApertureMassObservation, chi2
from tidal_history_interface import apply_tidal_event, virial_ratio


def tidal_radius_pc(
    subhalo_mass_msun: float,
    host_enclosed_mass_msun: float,
    pericenter_kpc: float,
    tidal_coefficient: float = 3.0,
) -> float:
    """Jacobi-like instantaneous tidal radius in a spherical host potential."""
    if subhalo_mass_msun <= 0.0 or host_enclosed_mass_msun <= 0.0 or pericenter_kpc <= 0.0:
        raise ValueError("masses and pericenter must be positive")
    if tidal_coefficient <= 0.0:
        raise ValueError("tidal coefficient must be positive")
    return 1000.0 * pericenter_kpc * (
        subhalo_mass_msun / (tidal_coefficient * host_enclosed_mass_msun)
    ) ** (1.0 / 3.0)


def main() -> None:
    observation = ApertureMassObservation(20.0, 4.616e5, 0.201e5, 90.0, 1.167e6, 0.039e6, 0.096)
    profile = fit_nfw_from_projected_masses(20.0, 4.616e5, 90.0, 1.167e6)
    initial = initialize_jeans_state(profile, 0.1, 5000.0, 96, n_grid=4097, enforce_global_virial=True)
    base_subhalo_mass = initial.total_mass_msun
    host_masses = [1.0e10, 3.0e10, 1.0e11, 3.0e11, 1.0e12]
    pericenters = [2.0, 5.0, 10.0, 20.0]
    subhalo_factors = [0.5, 1.0, 2.0]
    rows = []
    for subhalo_factor in subhalo_factors:
        for host_mass in host_masses:
            for pericenter in pericenters:
                rt = tidal_radius_pc(base_subhalo_mass * subhalo_factor, host_mass, pericenter)
                truncated = apply_tidal_event(initial, rt)
                projected = HomologousProjectedProfile(truncated)
                rows.append(
                    {
                        "subhalo_mass_factor": subhalo_factor,
                        "subhalo_mass_msun": base_subhalo_mass * subhalo_factor,
                        "host_enclosed_mass_msun": host_mass,
                        "pericenter_kpc": pericenter,
                        "tidal_radius_pc": rt,
                        "remaining_mass_msun": truncated.total_mass_msun,
                        "remaining_mass_fraction": truncated.total_mass_msun / base_subhalo_mass,
                        "M20_msun": projected.projected_mass_msun(observation.R1_pc),
                        "M90_msun": projected.projected_mass_msun(observation.R2_pc),
                        "chi2": chi2(projected, observation),
                        "virial_ratio": virial_ratio(truncated),
                    }
                )
    accepted = [row for row in rows if row["chi2"] <= 1.0]
    result = {
        "setup": {
            "base_subhalo_mass_msun": base_subhalo_mass,
            "host_enclosed_mass_grid_msun": host_masses,
            "pericenter_grid_kpc": pericenters,
            "subhalo_mass_factor_grid": subhalo_factors,
            "tidal_coefficient": 3.0,
            "initial_condition": "Jeans + discrete global virial normalization",
            "interpretation": "illustrative host-orbit prior, not a measured host mass profile",
        },
        "summary": {
            "total_rows": len(rows),
            "chi2_le_1_rows": len(accepted),
            "accepted_tidal_radius_min_pc": min((row["tidal_radius_pc"] for row in accepted), default=math.inf),
            "accepted_tidal_radius_max_pc": max((row["tidal_radius_pc"] for row in accepted), default=-math.inf),
        },
        "rows": rows,
        "status": "analytic host-orbit prior mapped to tidal truncation and compressed lensing likelihood",
    }
    Path("formation_tidal_prior_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
