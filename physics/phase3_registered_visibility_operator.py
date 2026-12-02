"""Explicit spectral/time averaging with astrometric registration inside it.

Flux nodes, flat spectra, the negative Fourier phase, and SIN direction cosines
are explicit conventions. This small direct operator is a reference for later
streamed/NUFFT implementations, not a fit to GM068. Channel/time weights are
required inputs; they are not inferred from the averaged FITS output weights.
"""
import numpy as np


def registered_directions(model_lm, *, registration_lm=(0., 0.), orientation_rad=0.):
    """Return (l,m,n-1) in the UV phase-centre frame.

    registration_lm is the model origin's SIN direction, not the lens centroid.
    orientation rotates the model axes counterclockwise from UV u toward v.
    The local east vector lies in the UV u/line-of-sight plane. This precisely
    defines the small frame rotation without presuming PRONTO's angle convention.
    """
    lm = np.asarray(model_lm, dtype=float)
    origin = np.asarray(registration_lm, dtype=float)
    if (lm.ndim != 2 or lm.shape[1] != 2 or origin.shape != (2,)
            or not np.isfinite(lm).all() or not np.isfinite(origin).all()
            or not np.isfinite(orientation_rad)
            or np.any(np.sum(lm*lm, axis=1) >= 1) or origin@origin >= 1):
        raise ValueError('Finite directions in the forward SIN hemisphere required')
    l0, m0 = origin
    n0 = np.sqrt(1-origin@origin)
    centre = np.array([l0, m0, n0])
    east = np.array([n0, 0., -l0])/np.sqrt(1-m0*m0)
    north = np.cross(centre, east)
    c, s = np.cos(orientation_rad), np.sin(orientation_rad)
    rotated = lm @ np.array([[c, s], [-s, c]])
    xyz = (rotated[:, :1]*east + rotated[:, 1:]*north
           + np.sqrt(1-np.sum(lm*lm, axis=1))[:, None]*centre)
    if np.any(xyz[:, 2] <= 0):
        raise ValueError('Registered direction outside the forward hemisphere')
    # Rationalization avoids loss of the very small non-coplanar phase term.
    xyz[:, 2] = -np.sum(xyz[:, :2]**2, axis=1)/(1+xyz[:, 2])
    return xyz


def response_matrix(uvw_seconds, frequencies_hz, channel_weights, time_weights,
                    model_lm, *, registration_lm=(0., 0.), orientation_rad=0.,
                    channel_width_hz=0.):
    """Map integrated flux nodes to averaged complex visibilities.

    uvw: (N,T,3), or (N,3) for T=1. Frequencies: (K,) or (N,K).
    channel_weights broadcast to (N,T,K), normalized separately at each time;
    time_weights broadcast to (N,T). Thus callers can represent joint weights
    by using each time's total channel weight as its time weight. Negative or
    empty weights are rejected. Widths optionally specify a uniform response
    within each channel; zero means samples at channel centres only.
    """
    uvw = np.asarray(uvw_seconds, dtype=float)
    if uvw.ndim == 2 and uvw.shape[1] == 3:
        uvw = uvw[:, None, :]
    if uvw.ndim != 3 or uvw.shape[2] != 3 or not np.isfinite(uvw).all():
        raise ValueError('UVW seconds must have shape (N,T,3) or (N,3)')
    n, t, _ = uvw.shape
    if n == 0 or t == 0:
        raise ValueError('At least one visibility and time node required')
    freq = np.asarray(frequencies_hz, dtype=float)
    if freq.ndim == 1:
        freq = np.broadcast_to(freq, (n, freq.size))
    if (freq.ndim != 2 or freq.shape[0] != n or freq.shape[1] == 0
            or not np.isfinite(freq).all() or np.any(freq <= 0)):
        raise ValueError('Positive frequencies must have shape (K,) or (N,K)')
    k = freq.shape[1]
    cw = np.broadcast_to(np.asarray(channel_weights, float), (n, t, k)).copy()
    tw = np.broadcast_to(np.asarray(time_weights, float), (n, t)).copy()
    width = np.broadcast_to(np.asarray(channel_width_hz, float), (n, k))
    if (not np.isfinite(cw).all() or not np.isfinite(tw).all()
            or np.any(cw < 0) or np.any(tw < 0)
            or np.any(cw.sum(axis=2) <= 0) or np.any(tw.sum(axis=1) <= 0)
            or not np.isfinite(width).all() or np.any(width < 0)
            or np.any(freq-width/2 <= 0)):
        raise ValueError('Invalid spectral/time weights or channel widths')
    cw /= cw.sum(axis=2, keepdims=True)
    tw /= tw.sum(axis=1, keepdims=True)
    directions = registered_directions(model_lm, registration_lm=registration_lm,
                                       orientation_rad=orientation_rad)
    result = np.zeros((n, len(directions)), complex)
    for j in range(t):
        delay = uvw[:, j, :] @ directions.T
        for q in range(k):
            phase = -2*np.pi*freq[:, q, None]*delay
            response = np.exp(1j*phase)*np.sinc(width[:, q, None]*delay)
            result += (tw[:, j]*cw[:, j, q])[:, None]*response
    return result


def uniform_channel_factor(delay_seconds, channel_spacing_hz, channel_count):
    """Symmetric equally weighted channel-centre response about mean frequency.

    Direct finite summation remains well behaved at all geometric-series zeros.
    """
    delay = np.asarray(delay_seconds, dtype=float)
    if (not isinstance(channel_count, int) or channel_count < 1
            or not np.isfinite(channel_spacing_hz) or channel_spacing_hz <= 0
            or not np.isfinite(delay).all()):
        raise ValueError('Invalid channel grid')
    offsets = (np.arange(channel_count)-(channel_count-1)/2)*channel_spacing_hz
    return np.exp(-2j*np.pi*delay[..., None]*offsets).mean(axis=-1)
