"""Recompute the published aperture and local critical curve from reduced lens inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from phase3_c3_finite_forward_core_v1 import FiniteLens
from phase3_c3_f2_endpoint_lens_diagnostics_v1 import effective_mass, jacobian_contours
from three_lens_aperture_comparison import window_slope


def endpoints(with_curves):
    folder = Path(__file__).resolve().parent / 'b1938'
    settings = json.loads((folder / 'lens.json').read_text())
    inner, outer, shell_mass = np.loadtxt(folder / 'shells.csv', delimiter=',', skiprows=1).T
    np.testing.assert_array_equal(inner[1:], outer[:-1])
    edges = np.r_[inner[0], outer]
    lookup = np.loadtxt(folder / 'reference_mass.csv', delimiter=',', skiprows=1).T
    rows = {}
    for label, coordinates in settings['coordinates'].items():
        lens = FiniteLens(settings['pilot'], settings['pc_per_arcsec'],
                          settings['sigma_critical_msun_arcsec2'], lookup,
                          edges, shell_mass, coordinates)
        row = {'mass_msun': float(effective_mass(lens, [90.0])[0]),
               'window_slope_uniform_log_radius': window_slope(lens, np.geomspace(67.5, 112.5, 401))}
        if with_curves:
            curves = jacobian_contours(lens, .00075, 256)['curves']
            curve, = [c for c in curves if c['closed']]
            row['min_radius_mas'] = curve['min_radius_mas']
            row['max_radius_mas'] = curve['max_radius_mas']
        rows[label] = row
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--critical-curves', action='store_true', help='also evaluate the 256 by 256 lens Jacobian')
    print(json.dumps(endpoints(parser.parse_args().critical_curves), indent=2))

