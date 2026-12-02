"""Finite mass-conserving shell and macro perturbations at the F2 reference.

Coordinates use the registered derivative units: 1% radial displacement,
1% halo amplitude/scale and main amplitude, 1mas centre, .001 shear.
Clock changes require their evolution profiles and are deliberately absent.
The established mass lookup is the numerical reference; finite shell changes
are added as direct differences of positive uniform-shell projections.
"""
import numpy as np
from phase3_c3_physical_mode_core_v1 import displacement_basis
from phase3_gm068_radial_physics_profiles import projected
from phase3_gm068_elastic_shape_visibility import component_fields,interp_mass


def finite_shells(edges,dm,coefficients):
    edges=np.asarray(edges,float);dm=np.asarray(dm,float);c=np.asarray(coefficients,float)
    if c.shape!=(6,) or not np.isfinite(c).all():raise ValueError('Six finite radial coefficients required')
    if not (len(edges)==len(dm)+1 and edges[0]==0 and np.all(np.diff(edges)>0) and np.all(dm>0)):
        raise ValueError('Positive ordered reference shells required')
    shifted=edges*np.exp(.01*(displacement_basis(edges)@c))
    if not np.isfinite(shifted).all() or not np.all(np.diff(shifted)>0):
        raise ValueError('Finite displacement crossed shells')
    if shifted[-1]!=edges[-1]:raise ValueError('Radial shape must preserve the wall')
    density=3*dm/(4*np.pi*np.diff(shifted**3))
    return shifted,dm.copy(),density


def direct_mass(edges,dm,R,chunk=1024):
    R=np.asarray(R,float)
    if R.ndim!=1 or np.any(R<0):raise ValueError('Nonnegative radius vector required')
    return np.concatenate([projected(edges,dm,R[b:b+chunk]) for b in range(0,len(R),chunk)]) if len(R) else R.copy()


def anchored_mass(R,entry,edges,dm,coefficients):
    """Reference lookup plus exact finite change; identical reference at zero.

    This keeps the already-accepted reference lookup error common to both
    states. It is not a new hydrostatic or microscopic evolution solution.
    """
    shifted,_,_=finite_shells(edges,dm,coefficients)
    baseline=interp_mass(R,entry)
    if np.array_equal(shifted,edges):return baseline
    return baseline+direct_mass(shifted,dm,R)-direct_mass(edges,dm,R)


def beta(sky,pilot,pc,sigma,entry,edges,dm,coordinates):
    c=np.asarray(coordinates,float)
    if c.shape!=(13,) or not np.isfinite(c).all():raise ValueError('13 non-clock coordinates required')
    pp=dict(pilot);pp['main_centre_UV_arcsec']=(np.asarray(pilot['main_centre_UV_arcsec'])+.001*c[9:11]).tolist()
    base,main=component_fields(sky,pp,sigma)
    base=base+np.expm1(.01*c[8])*main
    dx,dy=(sky-np.asarray(pp['main_centre_UV_arcsec'])).T
    base+=.001*(c[11]*np.column_stack([dx,-dy])+c[12]*np.column_stack([dy,dx]))
    rr=np.hypot(*sky.T);R=rr*pc*np.exp(-.01*c[7])
    mass=anchored_mass(R,entry,edges,dm,c[:6])*np.exp(.01*c[6])
    factor=np.divide(mass,np.pi*sigma*rr**2,out=np.zeros_like(rr),where=rr>0)
    return sky-base-sky*factor[:,None]


def shell_centres(edges):
    return ((edges[:-1]**3+edges[1:]**3)/2)**(1/3)


def centre_log_tangent(edges,edge_tangent):
    """Map d ln(edge radius) to d ln(volume-midpoint shell radius)."""
    cube=edges**3;denom=cube[:-1]+cube[1:]
    return (cube[:-1,None]*edge_tangent[:-1]+cube[1:,None]*edge_tangent[1:])/denom[:,None]
