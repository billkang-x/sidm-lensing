"""Compare published aperture summaries and the archived B1938 lens models.

Run with the project's observation Python. Writes a JSON report to stdout.
External-system quantities are conditional literature summaries, not new fits.
"""
import json

import numpy as np

from phase3_c3_f2_endpoint_lens_diagnostics_v1 import OUT, effective_mass, load_lens


def window_slope(lens, radii):
    """Fit log reduced deflection vs log radius, then subtract one."""
    mass = effective_mass(lens, radii)
    exponent = np.polyfit(np.log(radii), np.log(mass / radii), deg=1)[0]
    return float(exponent - 1)


def main():
    # Tekverk et al., Sect. 2.6. PJ and J0946 are approximate posterior medians.
    # B1938 uses the published single-power-law alternative for detection V.
    systems = {
        "PJ011646": (1920, 3.7e9, -0.9),
        "SDSS J0946+1006": (630, 2.2e9, -1.5),
        "JVAS B1938+666 V": (90, 1.182e6, -1.330),
    }
    literature = {}
    for name, (radius, mass, slope) in systems.items():
        literature[name] = {
            "pivot_pc": radius,
            "mass_msun": mass,
            "effective_slope": slope,
            "mean_density_msun_per_pc2": mass / (np.pi * radius**2),
        }

    diagnostics = json.loads((OUT / "diagnostics.json").read_text(encoding="utf8"))
    endpoints = {}
    for eta, record in diagnostics["endpoints"].items():
        lens, _ = load_lens(np.asarray(record["coordinates"]))
        radius = 90.0
        mass = float(effective_mass(lens, [radius])[0])
        archived = next(v for v in record["values"] if v["radius_pc"] == radius)
        np.testing.assert_allclose(mass, archived["M2D_msun"], rtol=1e-9)
        lo, hi = 0.75 * radius, 1.25 * radius
        slope = window_slope(lens, np.geomspace(lo, hi, 401))
        np.testing.assert_allclose(slope, window_slope(lens, np.geomspace(lo, hi, 201)), atol=1e-6)
        endpoints[eta] = {
            "mass_msun": mass,
            "window_slope_uniform_log_radius": slope,
            "window_slope_uniform_radius": window_slope(lens, np.linspace(lo, hi, 401)),
        }
    change = {
        "relative_mass_percent": 100 * (endpoints["1"]["mass_msun"] / endpoints["0"]["mass_msun"] - 1),
        "window_slope_difference": endpoints["1"]["window_slope_uniform_log_radius"]
        - endpoints["0"]["window_slope_uniform_log_radius"],
    }
    print(json.dumps({"literature": literature, "B1938_endpoints": endpoints,
                      "eta1_minus_eta0": change}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
