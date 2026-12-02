"""Bounded-memory NUFFT for a spatially sparse positive source pixel map."""
import math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import finufft


class SparsePixelOperator:
    def __init__(self, path, design, field_batch=12):
        with np.load(Path(path)) as z:
            self.sky = np.asarray(z['sky'], float)
            self.mapping = csr_matrix((z['map_data'], z['map_indices'], z['map_indptr']),
                                      shape=tuple(z['map_shape']))
        self.nfields = self.mapping.shape[1]
        self.design = design
        self.field_batch = field_batch

    def forward(self, uvw, centres):
        centres = np.asarray(centres, float)
        frequencies = centres[:, None] + (np.arange(32)-15.5)*250000.
        result = np.empty((len(uvw), self.nfields), complex)
        for start in range(0, self.nfields, self.field_batch):
            stop = min(start+self.field_batch, self.nfields)
            subset = self.mapping[:, start:stop]
            keep = np.flatnonzero(np.asarray(subset.getnnz(axis=1)).ravel())
            if not len(keep):
                result[:, start:stop] = 0.
                continue
            flux = np.ascontiguousarray(subset[keep].toarray().T)
            lm = self.sky[keep]*np.pi/648000.
            r2 = np.sum(lm*lm, axis=1)
            directions = np.column_stack((lm, -r2/(1+np.sqrt(1-r2))))
            centre = (directions.min(axis=0)+directions.max(axis=0))/2
            offset = directions-centre
            scale = np.maximum(np.max(abs(offset[:, :2]), axis=0), 1e-30)
            x = np.ascontiguousarray((offset[:, :2]/scale).T)
            zscale = max(float(np.max(abs(offset[:, 2]))), 1e-30)
            zz = offset[:, 2]/zscale
            u = np.ascontiguousarray((2*np.pi*uvw[:, 0, None]*frequencies*scale[0]).ravel())
            v = np.ascontiguousarray((2*np.pi*uvw[:, 1, None]*frequencies*scale[1]).ravel())
            wz = (2*np.pi*uvw[:, 2, None]*frequencies*zscale).ravel()
            phase = np.exp(-2j*np.pi*(uvw@centre)[:, None]*frequencies).ravel()
            total = np.zeros((stop-start, len(u)), complex)
            for order in range(self.design['operator']['w_order']+1):
                coefficient = np.ascontiguousarray(flux*zz**order, dtype=complex)
                transform = finufft.nufft2d3(*x, coefficient, u, v, isign=-1,
                    eps=self.design['operator']['eps'], nthreads=self.design['operator']['nthreads'])
                total += transform*((-1j*wz)**order/math.factorial(order))[None, :]
            total *= phase
            result[:, start:stop] = total.reshape(stop-start, len(uvw), 32).mean(axis=2).T
        return result
