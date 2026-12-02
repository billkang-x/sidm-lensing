"""Finite non-clock lens states with complete registered crop support.

The positive source basis, knot, band average and reference mass lookup are
unchanged. A signed table caches only the direct finite shell mass change.
This is a structural lens family, not a newly evolved hydrostatic solution.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy import sparse

from phase3_c3_finite_structure_core_v1 import finite_shells, direct_mass
from phase3_gm068_elastic_shape_visibility import (
    component_fields, interp_mass, patch_nodes)
from phase3_profiled_source_gain import source_interpolation


class FiniteLens:
    def __init__(self, pilot, pc, sigma, entry, edges, dm, coordinates,
                 table_points=32769):
        self.c = np.asarray(coordinates, float).copy()
        if self.c.shape != (13,) or not np.isfinite(self.c).all():
            raise ValueError('Thirteen non-clock finite coordinates required')
        self.pilot = dict(pilot)
        self.pilot['main_centre_UV_arcsec'] = (
            np.asarray(pilot['main_centre_UV_arcsec'])+.001*self.c[9:11]).tolist()
        self.pc, self.sigma, self.entry = pc, sigma, entry
        self.edges = np.asarray(edges, float)
        self.dm = np.asarray(dm, float)
        self.shifted, _, self.density = finite_shells(edges, dm, self.c[:6])
        self.radius, self.delta_mass, self.interpolator = None, None, None
        if not np.array_equal(self.shifted, self.edges):
            lower = min(float(entry[0][0]), float(self.shifted[1])*1e-4)
            upper = float(self.edges[-1])
            self.radius = np.unique(np.r_[np.geomspace(lower, upper, table_points),
                self.edges[1:], self.shifted[1:]])
            self.delta_mass = (direct_mass(self.shifted, self.dm, self.radius)
                               - direct_mass(self.edges, self.dm, self.radius))
            self.interpolator = PchipInterpolator(np.log(self.radius),
                self.delta_mass/self.radius**2, extrapolate=False)

    def mass(self, radius):
        radius = np.asarray(radius, float)
        if np.any(radius < 0) or not np.isfinite(radius).all():
            raise ValueError('Finite nonnegative radii required')
        result = interp_mass(radius, self.entry)
        if self.interpolator is None:
            return result
        change = np.zeros_like(radius)
        inside = radius < self.radius[-1]
        x = np.maximum(radius[inside], self.radius[0])
        change[inside] = self.interpolator(np.log(x))*radius[inside]**2
        return result+change

    def beta(self, sky):
        sky = np.asarray(sky, float)
        base, main = component_fields(sky, self.pilot, self.sigma)
        base = base+np.expm1(.01*self.c[8])*main
        dx, dy = (sky-np.asarray(self.pilot['main_centre_UV_arcsec'])).T
        base += .001*(self.c[11]*np.column_stack([dx, -dy])
                      + self.c[12]*np.column_stack([dy, dx]))
        rr = np.hypot(*sky.T)
        mass = self.mass(rr*self.pc*np.exp(-.01*self.c[7]))*np.exp(.01*self.c[6])
        factor = np.divide(mass, np.pi*self.sigma*rr**2,
                           out=np.zeros_like(rr), where=rr > 0)
        return sky-base-sky*factor[:, None]


def crop_batches(pc, side=1024, gauss=3, refine=2, batch=32768):
    """Exactly the registered crop partition, in its original node order."""
    pixel = 1.6/side
    x = -.45+(np.arange(side)+.5)*pixel
    y = -1.+(np.arange(side)+.5)*pixel
    xx, yy = np.meshgrid(x, y)
    cells = np.column_stack([xx.ravel(), yy.ravel()])
    central = (abs(cells[:, 0]) < .025-1e-10) & (abs(cells[:, 1]) < .025-1e-10)
    outside = cells[~central]
    nodes, weights = np.polynomial.legendre.leggauss(gauss)
    offset = 0
    for i in range(gauss):
        for j in range(gauss):
            shift = np.array([nodes[i], nodes[j]])*pixel/2
            for start in range(0, len(outside), batch):
                sky = outside[start:start+batch]+shift
                area = np.full(len(sky), pixel**2*weights[i]*weights[j]/4)
                yield offset+np.arange(len(sky)), sky, area
                offset += len(sky)
    sky, area = patch_nodes(pc, refine)
    for start in range(0, len(sky), batch):
        ss, aa = sky[start:start+batch], area[start:start+batch]
        yield offset+np.arange(len(ss)), ss, aa
        offset += len(ss)


def complete_mapping(lens, source_centre, knot_centre):
    """Return all 315 positive pixel columns plus the registered knot.

    Every crop node is evaluated in the current finite lens state. Discarding
    a pixel node requires exact zero support; the knot uses the original
    widest-family radius .008 arcsec, 32 sigma for this fixed narrow knot.
    """
    skies, areas, ids, matrices = [], [], [], []
    total, area_sum, discarded_knot = 0, 0., 0.
    sigma, support = .00025, .008
    for node_ids, sky, area in crop_batches(lens.pc):
        beta = lens.beta(sky)
        keep, L, _, _ = source_interpolation(beta, source_centre, [21, 15], .004, 1.)
        r2 = np.sum((beta-np.asarray(knot_centre))**2, axis=1)
        density = np.exp(-r2/(2*sigma**2))/(2*np.pi*sigma**2)
        knot_keep = r2 < support**2
        discarded_knot += float(np.dot(area[~knot_keep], density[~knot_keep]))
        union = np.zeros(len(sky), bool)
        union[keep] = True
        union |= knot_keep
        active = np.flatnonzero(union)
        if len(active):
            rows = np.full(len(sky), -1, dtype=int)
            rows[active] = np.arange(len(active))
            coo = L.multiply(area[keep, None]).tocoo()
            K = np.flatnonzero(knot_keep)
            matrix = sparse.csr_matrix((
                np.r_[coo.data, area[K]*density[K]],
                (np.r_[rows[keep[coo.row]], rows[K]],
                 np.r_[coo.col, np.full(len(K), 315)])), shape=(len(active), 316))
            matrix.eliminate_zeros()
            nonzero = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
            skies.append(sky[active][nonzero])
            areas.append(area[active][nonzero])
            ids.append(node_ids[active][nonzero])
            matrices.append(matrix[nonzero])
        area_sum += float(area.sum())
        total += len(sky)
    if abs(area_sum-2.56) > 1e-10:
        raise ValueError('Registered crop partition lost area')
    L = sparse.vstack(matrices, format='csr')
    sky, area, ids = np.concatenate(skies), np.concatenate(areas), np.concatenate(ids)
    if L.shape != (len(sky), 316) or not np.isfinite(L.data).all() or np.any(L.data < 0):
        raise ValueError('Positive finite source map failed')
    return sky, area, ids, L, dict(total_nodes=total, active_nodes=len(sky),
        total_area_arcsec2=area_sum, discarded_knot_unit_flux=discarded_knot,
        source_columns=316, sparse_nonzero=int(L.nnz),
        support='Complete current-state crop; original positive pixels and fixed narrow knot')


def save_mapping(path, sky, area, node_ids, mapping):
    np.savez_compressed(path, sky=sky, area=area, crop_node_ids=node_ids,
        map_data=mapping.data, map_indices=mapping.indices,
        map_indptr=mapping.indptr, map_shape=np.array(mapping.shape))


def direct_sparse32(sky, mapping, uvw, centres, batch=8192):
    """Independent full-w, explicit 32-channel transform without dense fields."""
    sky, uvw, centres = np.asarray(sky), np.asarray(uvw), np.asarray(centres)
    result = np.zeros((len(uvw), mapping.shape[1]), complex)
    frequencies = centres[:, None]+(np.arange(32)-15.5)[None, :]*250000.
    for start in range(0, len(sky), batch):
        lm = sky[start:start+batch]*np.pi/648000.
        r2 = np.sum(lm*lm, axis=1)
        directions = np.column_stack([lm, -r2/(1+np.sqrt(1-r2))])
        delay = uvw@directions.T
        kernel = np.exp(-2j*np.pi*delay[:, None, :]*frequencies[:, :, None]).mean(axis=1)
        result += (mapping[start:start+batch].T@kernel.T).T
    return result
