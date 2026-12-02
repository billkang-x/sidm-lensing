"""Read-only diagnostics separating mass coordinates from density-volume drift."""
from __future__ import annotations
import math
import numpy as np
from external_local_gravothermal import plummer_enclosed_mass, _hydrostatic_matrix

def shell_mass_proxy(state):
    r = np.asarray(state.radii)
    # Mass is normalized by 4*pi*rho_s*r_s^3 in this reference system.
    return np.asarray(state.density) * (r**3 - np.r_[0.0, r[:-1]**3]) / 3.0

def state_quality(state, initial, *, mass_norm=.1, scale_norm=.1):
    r, rho, u = (np.asarray(getattr(state, field)) for field in ('radii', 'density', 'internal_energy'))
    pressure = (2./3.) * rho * u
    mhy = np.asarray(state.mass) + np.array([plummer_enclosed_mass(float(v), mass_norm, scale_norm) for v in r])
    mhy[-1] = 0.0
    matrix, rhs = _hydrostatic_matrix(r, rho, pressure, mhy)
    pforce = 4.*r[:-1]**2 * (pressure[1:]-pressure[:-1])
    widths = np.r_[r[1], r[2:]-r[:-2]]
    gforce = mhy[:-1] * (rho[:-1]+rho[1:]) * widths
    force_scale = np.abs(pforce)+np.abs(gforce)
    residual = np.abs(rhs)/np.maximum(force_scale, np.finfo(float).tiny)
    mass_drift = shell_mass_proxy(state)/shell_mass_proxy(initial)-1.
    asymmetry = np.max(np.abs(matrix-matrix.T))/max(np.max(np.abs(matrix)), np.finfo(float).tiny)
    return dict(time=state.time, step=state.step, central_density=float(rho[0]),
        central_internal_energy=float(u[0]),
        positive_and_ordered=bool(np.all(np.diff(r)>0) and np.all(r>0) and np.all(rho>0) and np.all(u>0)
                                  and np.all(np.isfinite(r)) and np.all(np.isfinite(rho)) and np.all(np.isfinite(u))),
        hydrostatic_local_relative_residual_max=float(np.max(residual)),
        hydrostatic_force_weighted_residual=float(np.sum(np.abs(rhs))/np.sum(force_scale)),
        density_volume_mass_drift_from_initial_max=float(np.max(np.abs(mass_drift))),
        active_shell_density_volume_mass_drift_max=float(np.max(np.abs(mass_drift[:-1]))),
        outer_reservoir_density_volume_mass_drift=float(mass_drift[-1]),
        density_volume_mass_drift_max_shell_index=int(np.argmax(np.abs(mass_drift))),
        mass_coordinate_relative_drift_max=float(np.max(np.abs(np.asarray(state.mass)/np.asarray(initial.mass)-1.))),
        hydrostatic_matrix_asymmetry_relative_max=float(asymmetry))

class EvolutionTrace:
    def __init__(self, initial, *, stride=1000, max_dt=math.inf, mass_norm=.1, scale_norm=.1):
        if stride < 1:
            raise ValueError('diagnostic stride must be positive')
        self.initial, self.stride, self.max_dt = initial, stride, max_dt
        self.parameters = dict(mass_norm=mass_norm, scale_norm=scale_norm)
        self.dts, self.samples, self.capped = [], [state_quality(initial, initial, **self.parameters)], 0

    def __call__(self, before, after):
        dt = after.time-before.time
        self.dts.append(dt)
        if math.isfinite(self.max_dt) and abs(dt/self.max_dt-1.) < 1e-8:
            self.capped += 1
        if (after.step-self.initial.step) % self.stride == 0:
            self.samples.append(state_quality(after, self.initial, **self.parameters))

    def finish(self, final):
        if self.samples[-1]['step'] != final.step:
            self.samples.append(state_quality(final, self.initial, **self.parameters))
        dt = np.asarray(self.dts)
        return dict(accepted_steps=len(dt), dt_min=float(dt.min()) if len(dt) else None,
            dt_median=float(np.median(dt)) if len(dt) else None, dt_max=float(dt.max()) if len(dt) else None,
            dt_sum=float(dt.sum()), steps_at_dt_cap=self.capped,
            samples=self.samples,
            interpretation='Mass coordinates are fixed by construction. Density-volume proxy drift measures accumulated '
                'geometric update consistency relative to its own initial value; it is not an absolute mass error. '
                'The outer reservoir keeps density/radius fixed and its volume can change with the last active radius; '
                'active-shell and reservoir drifts are reported separately. '
                'The hydrostatic residual uses the current external mass profile. Sparse state samples do not '
                'prove trajectory-wide bounds. Matrix asymmetry is measured without changing the legacy LLT convention.')
