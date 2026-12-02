"""Published convergence conventions; no fitted parameters or external priors."""
import numpy as np


def fastell_to_area_preserving_einstein_radius(kappa0, q, gamma, pivot_arcsec=1.):
    """Zero-core conversion of Vegetti Eq.(1) to Powell Eq.(7).

    R^2=q^2*x^2+y^2=q*xi^2, xi^2=q*x^2+y^2/q. The actual 2026
    model has rc=1e-4 arcsec; this normalization mapping does not implement
    its cored deflection or the published position-angle convention.
    """
    if (not all(np.isfinite(v) for v in (kappa0, q, gamma, pivot_arcsec))
            or kappa0 <= 0 or not 0 < q <= 1 or not 1 < gamma < 3 or pivot_arcsec <= 0):
        raise ValueError('Invalid power-law parameters')
    return pivot_arcsec*(2*kappa0*(1-gamma/4)*q**((gamma-2)/2)/(3-gamma))**(1/(gamma-1))


def native_convergence(x_arcsec, y_arcsec, kappa0, q, gamma, *, core_arcsec=1e-4,
                       pivot_arcsec=1.):
    """Vegetti Eq.(1), coordinates already centred and aligned with its axes."""
    fastell_to_area_preserving_einstein_radius(kappa0, q, gamma, pivot_arcsec)
    x, y = np.broadcast_arrays(np.asarray(x_arcsec, float), np.asarray(y_arcsec, float))
    if not np.isfinite(x).all() or not np.isfinite(y).all() or core_arcsec < 0 or not np.isfinite(core_arcsec):
        raise ValueError('Invalid coordinates or core')
    radius = np.sqrt(q*q*(core_arcsec*core_arcsec+x*x)+y*y)
    if np.any(radius <= 0):
        raise ValueError('Singular zero-core position')
    return kappa0*(1-gamma/4)*q**(gamma-1.5)/(radius/pivot_arcsec)**(gamma-1)


def uniform_disk_point_aperture_mass(radius_pc, disk_total_mass, effective_radius_pc,
                                    point_mass):
    """Uniform extended disk plus a central point, for strictly positive apertures.

    The disk outer edge is sqrt(2)*R_eff; the point mass is not M_cyl(20 pc).
    """
    radius = np.asarray(radius_pc, float)
    if (not np.isfinite(radius).all() or np.any(radius <= 0)
            or not all(np.isfinite(v) for v in (disk_total_mass, effective_radius_pc, point_mass))
            or disk_total_mass <= 0 or effective_radius_pc <= 0 or point_mass < 0):
        raise ValueError('Invalid disk/point/aperture parameters')
    return point_mass+disk_total_mass*np.minimum(radius**2/(2*effective_radius_pc**2), 1.)
