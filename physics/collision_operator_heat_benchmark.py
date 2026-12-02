"""Direct variational collision-operator benchmark for SIDM heat transport.

This module evaluates the dimensionless linearized Boltzmann collision matrix
directly from two Maxwellian particles and an elastic scattering kernel.  It is
kept independent of the radial heat-flow interpolation in
``heat_transport_closure.py``.  The first benchmark is a constant, isotropic
total cross section; the resulting variational coefficient can be compared
with the Chapman--Enskog hard-sphere value ``25*sqrt(pi)/32``.

The calculation uses a center-of-mass/relative-velocity change of variables.
The radial Maxwell weights are generalized Gauss--Laguerre quadratures, while
the orientation averages use Gauss--Legendre and a uniform azimuthal grid.
For an isotropic gas the gradient direction can be averaged analytically:
the product of two vector heat-basis components becomes one third of their
three-dimensional dot product.  This avoids reusing the one-dimensional
velocity-moment formula used by the production heat-flow closure.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gamma, pi, sqrt
from typing import Callable, Sequence

import numpy as np
from scipy.special import genlaguerre, roots_genlaguerre
from scipy.special import roots_legendre


Array = np.ndarray
Kernel = Callable[[float, float, float], float]


def _gamma_moment_x(power: int) -> float:
    """Return <x**power> for x~Gamma(3/2, 1)."""
    return float(gamma(1.5 + power) / gamma(1.5))


def _poly_inner_x(coeff_a: Array, coeff_b: Array) -> float:
    """Inner product <x P(x) Q(x)> for the 3-D Maxwell distribution."""
    value = 0.0
    for i, ai in enumerate(coeff_a):
        for j, bj in enumerate(coeff_b):
            value += float(ai) * float(bj) * _gamma_moment_x(i + j + 1)
    return value


def heat_basis_polynomials(n_basis: int) -> tuple[Array, ...]:
    """Build heat polynomials orthogonal under <x P Q>.

    The first polynomial is exactly ``x-5/2``.  Subsequent polynomials are
    generalized Laguerre polynomials are orthogonal against the collision
    invariant (the constant polynomial) and preceding heat polynomials.
    The overall normalization is irrelevant to the variational result, but
    unit norm makes the collision matrix better conditioned.
    """
    if not isinstance(n_basis, int) or n_basis < 1:
        raise ValueError("n_basis must be a positive integer")
    basis: list[Array] = [np.array([-2.5, 1.0])]
    # Sonine/Laguerre polynomials with alpha=3/2 are orthogonal for the
    # weight x^(3/2)*exp(-x), including orthogonality to the invariant.
    for degree in range(2, n_basis + 1):
        candidate = np.asarray(genlaguerre(degree, 1.5).c[::-1], dtype=float)
        norm = sqrt(gamma(degree + 2.5) / (gamma(1.5) * gamma(degree + 1)))
        if not np.isfinite(norm) or norm <= 0.0:
            raise FloatingPointError("degenerate heat polynomial basis")
        basis.append(candidate / norm)
    return tuple(np.asarray(item, dtype=float) for item in basis)


def _poly_eval(coeff: Array, x: Array | float) -> Array | float:
    return np.polynomial.polynomial.polyval(x, coeff)


def _source_vector(basis: Sequence[Array]) -> Array:
    """Return b_a=<psi_a X>, X=w_z(x-5/2), in dimensionless units."""
    p0 = np.array([-2.5, 1.0])
    return np.array(
        [(2.0 / 3.0) * _poly_inner_x(np.asarray(poly), p0) for poly in basis],
        dtype=float,
    )


@dataclass(frozen=True)
class CollisionQuadrature:
    """Quadrature controls for the direct collision matrix."""

    radial_order: int = 18
    polar_order: int = 12
    scattering_polar_order: int = 12
    azimuth_order: int = 16

    def __post_init__(self) -> None:
        for name in (
            "radial_order",
            "polar_order",
            "scattering_polar_order",
            "azimuth_order",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")


def _normalized_laguerre(order: int) -> tuple[Array, Array]:
    nodes, weights = roots_genlaguerre(order, 0.5)
    weights = np.asarray(weights, dtype=float) / gamma(1.5)
    return np.asarray(nodes, dtype=float), weights


def _normalized_legendre(order: int) -> tuple[Array, Array]:
    nodes, weights = roots_legendre(order)
    return np.asarray(nodes, dtype=float), np.asarray(weights, dtype=float) / 2.0


def _vector_basis(v: Array, basis: Sequence[Array]) -> Array:
    """Return rows A_a=v P_a(|v|^2/2)."""
    x = 0.5 * float(np.dot(v, v))
    return np.asarray([v * float(_poly_eval(poly, x)) for poly in basis])


def _batch_vector_basis(v: Array, basis: Sequence[Array]) -> Array:
    x = 0.5 * np.sum(v * v, axis=-1)
    return np.stack([v * _poly_eval(poly, x)[..., None] for poly in basis], axis=-2)


def collision_matrix(
    basis: Sequence[Array],
    kernel: Kernel | None = None,
    quadrature: CollisionQuadrature | None = None,
    relative_speed_rule: tuple[Array, Array] | None = None,
) -> Array:
    """Compute C_ab=1/4 <g K [Delta psi_a Delta psi_b]>.

    ``kernel(g, mu, phi)`` is the differential cross-section weight relative
    to a unit total cross section, averaged over the outgoing solid angle.
    Thus the constant isotropic kernel is one.  ``mu`` is the cosine between
    incoming and outgoing relative velocities.  The returned matrix is
    dimensionless and assumes a unit collision rate ``n*s*sigma``.  An optional
    ``relative_speed_rule`` supplies dimensionless g=v_rel/s and *unnormalized*
    Maxwell probability weights; truncating that rule must not renormalize
    the retained probability.  This supports bounded microscopic tables.
    """
    if not basis:
        raise ValueError("basis cannot be empty")
    quad = quadrature or CollisionQuadrature()
    if kernel is None:
        kernel = lambda _g, _mu, _phi: 1.0

    v_nodes, v_weights = _normalized_laguerre(quad.radial_order)
    if relative_speed_rule is None:
        g_nodes = 2.0 * np.sqrt(v_nodes)
        g_weights = v_weights
    else:
        g_nodes, g_weights = (np.asarray(values, dtype=float) for values in relative_speed_rule)
        if (g_nodes.ndim != 1 or g_weights.shape != g_nodes.shape or not len(g_nodes)
                or np.any(~np.isfinite(g_nodes)) or np.any(g_nodes <= 0.0)
                or np.any(~np.isfinite(g_weights)) or np.any(g_weights < 0.0)):
            raise ValueError("relative-speed nodes and weights must be finite, positive/nonnegative matching vectors")
    mu_nodes, mu_weights = _normalized_legendre(quad.polar_order)
    out_mu_nodes, out_mu_weights = _normalized_legendre(quad.scattering_polar_order)
    phi_nodes = 2.0 * pi * np.arange(quad.azimuth_order, dtype=float) / quad.azimuth_order
    out_mu = np.repeat(out_mu_nodes, quad.azimuth_order)
    out_phi = np.tile(phi_nodes, len(out_mu_nodes))
    out_weights = np.repeat(out_mu_weights / quad.azimuth_order, quad.azimuth_order)
    out_sin = np.sqrt(np.maximum(0.0, 1.0 - out_mu**2))
    out_unit = np.column_stack(
        (out_sin * np.cos(out_phi), out_sin * np.sin(out_phi), out_mu)
    )
    n = len(basis)
    matrix = np.zeros((n, n), dtype=float)
    # The dimensionless variables are V=(w1+w2)/2 and g=w1-w2.
    # |V|^2 and |g|^2/4 are independent Gamma(3/2,1) variables.  Batch the
    # center-of-mass quadrature and use a weighted Gram product: nonnegative
    # kernels then preserve matrix positivity up to floating-point roundoff.
    magnitudes = np.repeat(np.sqrt(v_nodes), len(mu_nodes))
    center_mu = np.tile(mu_nodes, len(v_nodes))
    centers = np.column_stack((magnitudes*np.sqrt(1-center_mu**2),
                               np.zeros_like(magnitudes), magnitudes*center_mu))
    center_weights = np.repeat(v_weights, len(mu_nodes))*np.tile(mu_weights, len(v_nodes))
    for g_node, wg in zip(g_nodes, g_weights):
        gmagnitude = float(g_node)
        g_in = np.array([0.0, 0.0, gmagnitude])
        kernel_values = np.asarray(
            [kernel(gmagnitude, float(mu), float(phi)) for mu, phi in zip(out_mu, out_phi)],
            dtype=float,
        )
        if np.any(~np.isfinite(kernel_values)) or np.any(kernel_values < 0.0):
            raise ValueError("differential cross section must be finite and nonnegative")
        angular_weights = out_weights*kernel_values
        incoming = (_batch_vector_basis(centers+0.5*g_in, basis)
                    + _batch_vector_basis(centers-0.5*g_in, basis))
        g_out = gmagnitude*out_unit
        outgoing = (_batch_vector_basis(centers[:,None,:]+0.5*g_out[None,:,:], basis)
                    + _batch_vector_basis(centers[:,None,:]-0.5*g_out[None,:,:], basis))
        delta = outgoing-incoming[:,None,:,:]
        delta *= np.sqrt(center_weights[:,None]*angular_weights[None,:])[:,:,None,None]
        gram = delta.transpose(2,0,1,3).reshape(n,-1)
        matrix += (float(wg)*gmagnitude/12.0)*(gram @ gram.T)
    matrix = 0.5 * (matrix + matrix.T)
    return matrix


def variational_coefficient(
    n_basis: int = 1,
    kernel: Kernel | None = None,
    quadrature: CollisionQuadrature | None = None,
) -> float:
    """Return b in D=b*s/(rho*Sigma) from the variational collision solve."""
    basis = heat_basis_polynomials(n_basis)
    source = _source_vector(basis)
    matrix = collision_matrix(basis, kernel=kernel, quadrature=quadrature)
    eigvals = np.linalg.eigvalsh(matrix)
    if eigvals[0] <= 0.0 or not np.all(np.isfinite(eigvals)):
        raise np.linalg.LinAlgError(f"collision matrix is not positive definite: {eigvals}")
    value = (2.0 / 3.0) * float(source @ np.linalg.solve(matrix, source))
    return value


def analytic_chapman_enskog_coefficient() -> float:
    """Hard-sphere SMFP coefficient in the Sigma=total cross-section convention."""
    return 25.0 * sqrt(pi) / 32.0


def angular_kernel_from_differential(
    differential: Callable[[float, float], float],
    angular_order: int = 64,
) -> Kernel:
    """Normalize a differential angular kernel to unit total cross section.

    ``differential(g, mu)`` is proportional to dSigma/dOmega and must be
    nonnegative.  Normalization is performed by a fixed Gauss--Legendre rule;
    this helper is for controlled angular sensitivity tests, not a production
    scattering-table interpolator.
    """
    nodes, weights = roots_legendre(angular_order)
    nodes = np.asarray(nodes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    norms: dict[float, float] = {}

    def normalized(g: float, mu: float, _phi: float) -> float:
        # The tabulated angular shape may vary with g; integrate the exact
        # requested g on demand.  The factor (1/2) is the solid-angle average.
        if g not in norms:
            values = np.asarray([differential(float(g), float(x)) for x in nodes])
            if np.any(~np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError("angular differential kernel must be finite and nonnegative")
            norms[g] = 0.5 * float(np.sum(weights * values))
        norm = norms[g]
        if norm <= 0.0 or not np.isfinite(norm):
            raise ValueError("angular differential kernel has nonpositive norm")
        return float(differential(float(g), float(mu)) / norm)

    return normalized


__all__ = [
    "CollisionQuadrature",
    "analytic_chapman_enskog_coefficient",
    "angular_kernel_from_differential",
    "collision_matrix",
    "heat_basis_polynomials",
    "variational_coefficient",
]
