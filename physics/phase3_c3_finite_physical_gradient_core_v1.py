"""Seven nuisance derivatives at a current finite lens and fitted source.

This differentiates the production FiniteLens family, including its reference
mass lookup and finite shell correction. Eta and all six radial coordinates
stay fixed. The output supplies physical scores at a source/gain stationary
branch; it does not establish a globally profiled physical optimum.
"""
import copy

import numpy as np

from phase3_c3_finite_forward_core_v1 import FiniteLens
from phase3_gm068_elastic_shape_visibility import component_fields, interp_mass
from phase3_profiled_source_gain import source_interpolation

COORDINATES = np.array([8, 9, 10, 11, 12, 6, 7])
NAMES = ('main_amplitude', 'main_x', 'main_y', 'shear_g1', 'shear_g2',
         'halo_amplitude', 'halo_scale')


def shifted_lens(lens, delta):
    """Change only the seven nuisances, sharing immutable radial tables."""
    delta = np.asarray(delta, float)
    if delta.shape != (7,) or not np.isfinite(delta).all():
        raise ValueError('Seven finite nuisance changes required')
    result = copy.copy(lens)
    result.c = lens.c.copy()
    result.c[COORDINATES] += delta
    result.pilot = dict(lens.pilot)
    result.pilot['main_centre_UV_arcsec'] = (
        np.asarray(lens.pilot['main_centre_UV_arcsec'])+.001*delta[1:3]).tolist()
    return result


def mass_log_derivative(lens, radius):
    """d M / d ln R for the actual registered finite mass lookup.

    Log-linear reference knots and the outer wall are piecewise smooth.
    At a reference knot the right derivative is used; such knots need one
    sided/directional controls rather than an assumed unique derivative.
    """
    radius = np.asarray(radius, float)
    if radius.ndim != 1 or not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError('Finite nonnegative radius vector required')
    table_radius, table_mass = [np.asarray(x) for x in lens.entry]
    reference = interp_mass(radius, lens.entry)
    derivative = np.zeros_like(radius)
    low = radius < table_radius[0]
    derivative[low] = 2*reference[low]
    interior = (radius >= table_radius[0]) & (radius < table_radius[-1])
    index = np.searchsorted(table_radius, radius[interior], side='right')-1
    slope = (np.diff(np.log(table_mass))/np.diff(np.log(table_radius)))[index]
    derivative[interior] = reference[interior]*slope
    if lens.interpolator is not None:
        inside = radius < lens.radius[-1]
        r = radius[inside]
        x = np.maximum(r, lens.radius[0])
        value = lens.interpolator(np.log(x))
        slope = lens.interpolator.derivative()(np.log(x))
        slope[r < lens.radius[0]] = 0
        derivative[inside] += r*r*(2*value+slope)
    return derivative


def beta_jacobian(lens, sky, centre_step_arcsec=1e-6):
    """Beta and derivatives in [8,9,10,11,12,6,7] coordinate units.

    Native macro-centre derivatives retain the established central 1e-6
    arcsec step. Other directions differentiate the actual finite family.
    Nonzero shear/centre and main-amplitude/centre cross terms are retained.
    """
    sky = np.asarray(sky, float)
    if sky.ndim != 2 or sky.shape[1] != 2 or not np.isfinite(sky).all():
        raise ValueError('Finite two-dimensional sky positions required')
    if not np.isfinite(centre_step_arcsec) or centre_step_arcsec <= 0:
        raise ValueError('Positive finite macro-centre derivative step required')
    c = lens.c
    base, main = component_fields(sky, lens.pilot, lens.sigma)
    amplitude = np.exp(.01*c[8])
    dx, dy = (sky-np.asarray(lens.pilot['main_centre_UV_arcsec'])).T
    shear_columns = np.stack([np.column_stack([dx, -dy]),
                              np.column_stack([dy, dx])], axis=1)
    base = base+(amplitude-1)*main+.001*np.einsum('nki,k->ni', shear_columns, c[11:13])
    rr = np.linalg.norm(sky, axis=1)
    radius = rr*lens.pc*np.exp(-.01*c[7])
    halo_amplitude = np.exp(.01*c[6])
    denominator = np.pi*lens.sigma*rr**2
    mass = lens.mass(radius)*halo_amplitude
    factor = np.divide(mass, denominator, out=np.zeros_like(rr), where=rr > 0)
    halo = sky*factor[:, None]
    beta = sky-base-halo
    jacobian = np.zeros((len(sky), 7, 2))
    jacobian[:, 0] = -.01*amplitude*main
    for axis in (0, 1):
        plus, minus = dict(lens.pilot), dict(lens.pilot)
        centre = np.asarray(lens.pilot['main_centre_UV_arcsec'])
        delta = np.zeros(2)
        delta[axis] = centre_step_arcsec
        plus['main_centre_UV_arcsec'] = (centre+delta).tolist()
        minus['main_centre_UV_arcsec'] = (centre-delta).tolist()
        derivative = (component_fields(sky, plus, lens.sigma)[1]
                      - component_fields(sky, minus, lens.sigma)[1])/(2*centre_step_arcsec)
        jacobian[:, axis+1] = -.001*amplitude*derivative
    jacobian[:, 1] += 1e-6*np.array([c[11], c[12]])
    jacobian[:, 2] += 1e-6*np.array([c[12], -c[11]])
    jacobian[:, 3:5] = -.001*shear_columns
    jacobian[:, 5] = -.01*halo
    scale = np.divide(.01*halo_amplitude*mass_log_derivative(lens, radius),
                      denominator, out=np.zeros_like(rr), where=rr > 0)
    jacobian[:, 6] = sky*scale[:, None]
    return beta, jacobian


def source_flux(beta, area, theta, source_centre, knot_centre):
    """Production positive pixel brightness plus the same truncated knot."""
    return brightness_fields(beta, area, theta, source_centre, knot_centre)[0]


def brightness_fields(beta, area, theta, source_centre, knot_centre, jacobian=None):
    """Area weighted reference flux and optional seven physical derivatives."""
    beta, area, theta = np.asarray(beta), np.asarray(area), np.asarray(theta)
    if (beta.ndim != 2 or beta.shape[1] != 2 or area.shape != (len(beta),)
            or theta.shape != (316,) or np.any(theta < 0) or np.any(area <= 0)
            or not all(np.isfinite(x).all() for x in (beta, area, theta))):
        raise ValueError('Finite positions, positive areas and nonnegative 316-coordinate source required')
    keep, L, gx, gy = source_interpolation(beta, source_centre, [21, 15], .004, 1.)
    flux = np.zeros(len(beta))
    gradient = np.zeros((len(beta), 2))
    flux[keep] = area[keep]*(L@theta[:315])
    gradient[keep, 0] = area[keep]*(gx@theta[:315])
    gradient[keep, 1] = area[keep]*(gy@theta[:315])
    delta = beta-np.asarray(knot_centre)
    r2 = np.sum(delta*delta, axis=1)
    width = .00025
    knot = theta[315]*area*np.exp(-r2/(2*width**2))/(2*np.pi*width**2)
    knot[r2 >= .008**2] = 0
    flux += knot
    gradient -= knot[:, None]*delta/width**2
    if jacobian is None:
        return flux, None
    jacobian = np.asarray(jacobian)
    if jacobian.shape != (len(beta), 7, 2) or not np.isfinite(jacobian).all():
        raise ValueError('Seven finite beta derivatives required')
    return flux, np.einsum('ni,nki->nk', gradient, jacobian)


def score_statistics(reference, derivatives, observed, weight, gain_multiplier):
    """Seven fixed-source/gain physical scores; caller fixes its row fold.

    No physical prior is added: trust bounds are algorithmic. Existing
    source/gain penalties are constant under these partial derivatives.
    """
    reference, observed, multiplier = [np.asarray(v, complex) for v in
                                       (reference, observed, gain_multiplier)]
    derivatives, weight = np.asarray(derivatives, complex), np.asarray(weight, float)
    n = len(reference)
    if (reference.shape != (n,) or observed.shape != (n,) or multiplier.shape != (n,)
            or derivatives.shape != (n, 7) or weight.shape != (n,) or np.any(weight < 0)
            or not all(np.isfinite(x).all() for x in
                       (reference, observed, multiplier, derivatives, weight))):
        raise ValueError('Matching finite prediction, seven derivatives, data, gains and weights required')
    residual = multiplier*reference-observed
    J = multiplier[:, None]*derivatives
    gram = np.real(J.conj().T@(weight[:, None]*J))
    score = np.real(J.conj().T@(weight*residual))
    return dict(gram=gram, half_gradient=score,
                data_Q=float(np.sum(weight*abs(residual)**2)), rows=n)
