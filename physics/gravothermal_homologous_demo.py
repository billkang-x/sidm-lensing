"""Run the homologous gravothermal closure and propagate it to B1938 apertures.

This is a phase-two interface test.  It preserves shell masses, diffuses
specific thermal energy, removes a configurable radiative term, and closes
the response with a global virial contraction.  The resulting shell profile
is converted to projected aperture masses with the exact cylinder integral
for piecewise-uniform spherical shells.  It is deliberately labelled a
closure test until the exact M1/M2 emission kernels and a calibrated
gravothermal transport solver are connected.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from gravothermal_homologous import HomologousState, evolve_homologous, initialize_state
from halo_profile_interface import NFWProfile, fit_nfw_from_projected_masses
from lens_likelihood_interface import ApertureMassObservation, chi2, log_likelihood
from microphysics_interface import mediator_velocity_scale, YukawaVelocityModel


class HomologousProjectedProfile:
    """Projected mass of a shell model with uniform density in each shell."""

    def __init__(self, state: HomologousState):
        self.state = state

    @staticmethod
    def _sphere_cylinder_fraction(radius_pc: float, sphere_radius_pc: float) -> float:
        if radius_pc >= sphere_radius_pc:
            return 1.0
        x = radius_pc / sphere_radius_pc
        return 1.0 - (1.0 - x * x) ** 1.5

    def projected_mass_msun(self, aperture_pc: float) -> float:
        total_g = 0.0
        edges = self.state.edges_pc
        for i, mass_g in enumerate(self.state.masses_g):
            rin, rout = edges[i], edges[i + 1]
            outer = rout**3 * self._sphere_cylinder_fraction(aperture_pc, rout)
            inner = rin**3 * self._sphere_cylinder_fraction(aperture_pc, rin)
            shell_fraction = (outer - inner) / (rout**3 - rin**3)
            total_g += mass_g * shell_fraction
        return total_g / 1.98847e33


def _profile_summary(state: HomologousState, observation: ApertureMassObservation) -> dict[str, float]:
    profile = HomologousProjectedProfile(state)
    return {
        "scale_factor": state.scale_factor,
        "central_density_g_cm3": state.rho_g_cm3[0],
        "M20_msun": profile.projected_mass_msun(observation.R1_pc),
        "M90_msun": profile.projected_mass_msun(observation.R2_pc),
        "chi2": chi2(profile, observation),
        "log_likelihood": log_likelihood(profile, observation),
        "total_mass_msun": state.total_mass_msun,
        "cumulative_radiated_erg": state.cumulative_radiated_erg,
    }


def main() -> None:
    observation = ApertureMassObservation(
        R1_pc=20.0,
        M1_msun=4.616e5,
        sigma1_msun=0.201e5,
        R2_pc=90.0,
        M2_msun=1.167e6,
        sigma2_msun=0.039e6,
        correlation=0.096,
    )
    # The NFW fit is the same aperture-mass anchor used by the phase-one
    # profile interface; it is the initial condition, not a posterior draw.
    profile = fit_nfw_from_projected_masses(
        observation.R1_pc,
        observation.M1_msun,
        observation.R2_pc,
        observation.M2_msun,
    )
    model = YukawaVelocityModel(
        sigma_ref_cm2_g=1000.0,
        v_ref_km_s=10.0,
        v_phi_km_s=mediator_velocity_scale(30.0, 1.0e-3),
    )
    initial = initialize_state(profile, r_min_pc=0.1, r_max_pc=5000.0, n_shells=96)
    weak_epsilon = 1.478e-6
    qcool_weak = lambda v: weak_epsilon * model.sigma_over_m(v) if v >= 5.0 else 0.0
    qcool_strong = lambda v: 0.5 * model.sigma_over_m(v) if v >= 5.0 else 0.0
    cases = {
        "elastic_control": (1.0e-4, None),
        "weak_proxy_cooling": (1.0e-4, qcool_weak),
        "strong_proxy_cooling": (1.0e-5, qcool_strong),
    }
    result = {
        "model": {
            "mchi_GeV": 30.0,
            "mmed_GeV": 1.0e-3,
            "sigma_ref_cm2_g": 1000.0,
            "v_ref_km_s": 10.0,
            "n_shells": 96,
            "r_min_pc": 0.1,
            "r_max_pc": 5000.0,
            "closure": "finite-volume diffusion + global homologous virial response",
        },
        "initial": _profile_summary(initial, observation),
        "cases": {},
    }
    for name, (t_end, qcool) in cases.items():
        final = evolve_homologous(initial, model, t_end_gyr=t_end, qcool=qcool, cfl=0.05)
        summary = _profile_summary(final, observation)
        summary["t_end_gyr"] = t_end
        summary["internal_energy_ratio"] = final.total_internal_erg / initial.total_internal_erg
        summary["central_density_ratio"] = final.rho_g_cm3[0] / initial.rho_g_cm3[0]
        summary["mass_conservation_relative_error"] = final.total_mass_msun / initial.total_mass_msun - 1.0
        summary["cumulative_radiated_fraction_of_initial_internal"] = final.cumulative_radiated_erg / initial.total_internal_erg
        result["cases"][name] = summary
    result["status"] = "phase-two closure test; exact M1/M2 kernel and calibrated gravothermal solver remain pending"
    Path("gravothermal_homologous_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
