"""Cored native convergence -> deflection, with explicit mathematical axes.

Angles here are counterclockwise from +x; centres are subtracted. This does not
assert that PRONTO's tabulated angles/translation parameters use this mapping.
Lengths and deflections are arcsec. The finite rc in the published convergence
is retained; no numerical floor is substituted for the physical core.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss


@lru_cache(maxsize=8)
def _rule(order):
    x,w=leggauss(order)
    return (x+1)/2,w/2


def native_cored_deflection(x,y,*,kappa0,q,gamma,rc,rp=1.,
                            centre=(0.,0.),phi_rad=0.,order=96,chunk=8192):
    """Homoeoidal integral for the native softened elliptical power law.

    kappa=A*(rc^2+x'^2+y'^2/q^2)^(-t/2),
    A=kappa0*(1-gamma/4)*q^(-1/2)*rp^t, t=gamma-1.
    alpha_x=q*x'*int_0^1 kappa(zeta(u))/sqrt(D) du,
    alpha_y=q*y'*int_0^1 kappa(zeta(u))/D^(3/2) du,
    zeta^2=u*(x'^2+y'^2/D), D=1-(1-q^2)*u.
    Integrate the radial core power analytically in the change of variable;
    its zero-core limit is u=s^[2/(2-t)]. This resolves rc/r <<1 without
    losing the small finite-core mass deficit at the integration endpoint.
    """
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    if (not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite([kappa0,q,gamma,rc,rp,phi_rad,*centre]).all()
            or not (kappa0>0 and 0<q<=1 and 1<gamma<3 and rc>=0 and rp>0)
            or not isinstance(order,int) or order<8):
        raise ValueError('Finite physical native lens parameters required')
    c,s=np.cos(phi_rad),np.sin(phi_rad)
    dx=x-centre[0]; dy=y-centre[1]
    xx=(c*dx+s*dy).ravel(); yy=(-s*dx+c*dy).ravel()
    if rc==0 and np.any((xx==0)&(yy==0)):
        raise ValueError('Zero-core deflection undefined at exact central cusp')
    t=gamma-1; exponent=1-t/2
    nodes,weight=_rule(order)
    amplitude=kappa0*(1-gamma/4)/np.sqrt(q)*rp**t
    ax=np.empty_like(xx); ay=np.empty_like(yy)
    for start in range(0,len(xx),chunk):
        stop=min(start+chunk,len(xx))
        radius2=xx[start:stop]**2+yy[start:stop]**2
        if rc==0:
            u=np.broadcast_to(nodes**(1/exponent),(stop-start,order))
            radial_integral=radius2**(-t/2)/exponent
        else:
            ratio=radius2/(rc*rc)
            difference=np.expm1(exponent*np.log1p(ratio))
            u=np.divide(np.expm1(np.log1p(difference[:,None]*nodes)/exponent),
                        ratio[:,None],out=np.broadcast_to(nodes,(stop-start,order)).copy(),
                        where=ratio[:,None]>0)
            radial_integral=np.divide(rc**(2-t)*difference,radius2*exponent,
                                      out=np.full_like(radius2,rc**(-t)),where=radius2>0)
        denominator=1-(1-q*q)*u
        zeta2=u*(xx[start:stop,None]**2+yy[start:stop,None]**2/denominator)
        radial_ratio=(rc*rc+u*radius2[:,None])/(rc*rc+zeta2)
        integrand=amplitude*radial_integral[:,None]*radial_ratio**(t/2)*weight
        ax[start:stop]=q*xx[start:stop]*np.sum(integrand/np.sqrt(denominator),axis=1)
        ay[start:stop]=q*yy[start:stop]*np.sum(integrand/denominator**1.5,axis=1)
    return ((c*ax-s*ay).reshape(x.shape),(s*ax+c*ay).reshape(y.shape))


def multipole_deflection(x,y,*,gamma,m,a,b,rp=1.,centre=(0.,0.)):
    """kappa=(r/rp)^(1-gamma)*(a sin(m theta)+b cos(m theta)).

    Coefficients refer to the explicit +x/+y axes, and m is an integer >=3.
    Derived by solving 2 kappa=laplacian(psi) for a separable power law.
    """
    if not isinstance(m,int) or m<3 or not 1<gamma<3 or rp<=0:
        raise ValueError('Invalid multipole')
    x,y=np.broadcast_arrays(np.asarray(x,float)-centre[0],np.asarray(y,float)-centre[1])
    r=np.hypot(x,y)
    if np.any(r==0):
        raise ValueError('Multipole cusp requires an explicit central treatment')
    theta=np.arctan2(y,x); power=3-gamma
    f=a*np.sin(m*theta)+b*np.cos(m*theta)
    df=m*(a*np.cos(m*theta)-b*np.sin(m*theta))
    factor=2*rp**(gamma-1)*r**(power-1)/(power*power-m*m)
    radial=factor*power*f; angular=factor*df
    return radial*np.cos(theta)-angular*np.sin(theta),radial*np.sin(theta)+angular*np.cos(theta)


def circular_mass_deflection(x,y,*,projected_mass,sigma_crit,centre):
    """Require an explicit projected mass function for each A/V/halo component.

    projected_mass(r_arcsec) in Msun and sigma_crit in Msun/arcsec^2. Does not
    silently replace an extended component by its total mass or a point lens.
    """
    x,y=np.broadcast_arrays(np.asarray(x,float)-centre[0],np.asarray(y,float)-centre[1])
    r=np.hypot(x,y)
    if sigma_crit<=0 or np.any(r==0):
        raise ValueError('Positive critical density and noncentral points required')
    mass=np.asarray(projected_mass(r),float)
    if not np.isfinite(mass).all() or np.any(mass<0):
        raise ValueError('Nonnegative finite aperture mass required')
    coefficient=mass/(np.pi*sigma_crit*r*r)
    return coefficient*x,coefficient*y
