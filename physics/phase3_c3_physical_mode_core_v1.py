"""Physical lens derivatives, including complete pixel and compact source.

All radii/masses passed to the shell derivative are in pc/Msun. The analytic
cylindrical-volume derivative conserves individual shell masses exactly.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from phase3_profiled_source_gain import source_interpolation
from phase3_gm068_elastic_shape_visibility import component_fields, halo_field, interp_mass

CENTRES=np.array([.125,.5,2.,8.,32.,128.])
NAMES=[f'radial_{r:g}pc_1percent' for r in CENTRES]+[
    'halo_log_amplitude_0.01','halo_log_scale_0.01',
    'main_field_1percent','main_x_1mas','main_y_1mas',
    'shear_g1_0.001','shear_g2_0.001',
    'clock_0.01Myr_full','clock_0.01Myr_half']


def displacement_basis(edges):
    answer=np.zeros((len(edges),6));use=edges>0
    answer[use]=np.exp(-.5*(np.log(edges[use,None]/CENTRES)/np.log(2))**2)
    answer*=np.maximum(0,1-(edges[:,None]/edges[-1])**2)
    return answer/answer.max(axis=0)


def projected_derivative(edges,dm,radii,basis):
    """d M_cyl / d a for r_j(a)=r_j exp(a b_j); fixed dm."""
    r=np.asarray(edges,float);R=np.asarray(radii,float)
    z=np.minimum(R[:,None]/np.maximum(r[None,:],1e-300),1.)
    u=np.sqrt(np.maximum(0,1-z*z))
    sphere=r[None,:]**3*z*z*(1+u+u*u)/(1+u)
    derivative=3*r[None,:]**3*z*z/(1+u)
    volume=np.diff(r**3)
    fraction=np.diff(sphere,axis=1)/volume
    dvolume=3*np.diff(r[:,None]**3*basis,axis=0)
    out=np.zeros((len(R),basis.shape[1]))
    for k in range(basis.shape[1]):
        change=np.diff(derivative*basis[None,:,k],axis=1)
        out[:,k]=((change-fraction*dvolume[:,k])/volume)@dm
    return out


def radial_table(edges,dm,points=32769):
    radius=np.unique(np.r_[np.geomspace(1e-8,edges[-1],points),edges[edges>0]])
    basis=displacement_basis(edges)
    value=np.concatenate([projected_derivative(edges,dm,radius[i:i+1024],basis)
                          for i in range(0,len(radius),1024)])
    return radius,value,basis


def radial_interpolator(radius,values):
    """Signed derivative with regular R^2 central asymptote and zero outside."""
    f=PchipInterpolator(np.log(radius),values/radius[:,None]**2,axis=0,extrapolate=False)
    def evaluate(R):
        out=np.zeros((len(R),values.shape[1]));inside=(R>=radius[0])&(R<=radius[-1])
        out[inside]=f(np.log(R[inside]))*R[inside,None]**2
        low=R<radius[0];out[low]=values[0]*(R[low,None]/radius[0])**2
        return out
    return evaluate


def beta_derivatives(sky,pilot,pc,sigma,entry,radial,clock_full,clock_half,clock_step):
    base,main=component_fields(sky,pilot,sigma)
    halo=halo_field(sky,entry,pc,sigma);beta=sky-base-halo
    rr=np.hypot(*sky.T);R=rr*pc
    factor=np.divide(radial(R),np.pi*sigma*rr[:,None]**2,
        out=np.zeros((len(rr),6)),where=rr[:,None]>0)
    deriv=[-.01*sky[:,None,:]*factor[:,:,None]]
    h=1e-4
    # Scale transformation is M(R)->M(R exp(-a)); no amplitude rescaling.
    scale=(interp_mass(R*np.exp(-h),entry)-interp_mass(R*np.exp(h),entry))/(2*h)
    denom=np.pi*sigma*rr**2
    scale=np.divide(scale,denom,out=np.zeros_like(rr),where=rr>0)
    cols=[-.01*halo,-.01*sky*scale[:,None],-.01*main]
    for axis in (0,1):
        pp=dict(pilot);pm=dict(pilot)
        pp['main_centre_UV_arcsec']=list(pilot['main_centre_UV_arcsec'])
        pm['main_centre_UV_arcsec']=list(pilot['main_centre_UV_arcsec'])
        pp['main_centre_UV_arcsec'][axis]+=1e-6
        pm['main_centre_UV_arcsec'][axis]-=1e-6
        cols.append(-.001*(component_fields(sky,pp,sigma)[1]-component_fields(sky,pm,sigma)[1])/(2e-6))
    dx,dy=(sky-np.asarray(pilot['main_centre_UV_arcsec'])).T
    cols.extend([-.001*np.column_stack([dx,-dy]),-.001*np.column_stack([dy,dx])])
    for entries,step in [(clock_full,clock_step),(clock_half,clock_step/2)]:
        cols.append(-.01*(halo_field(sky,entries[0],pc,sigma)-halo_field(sky,entries[1],pc,sigma))/(2*step))
    return beta,np.concatenate([deriv[0],np.stack(cols,axis=1)],axis=1)


def pixel_flux(beta,area,theta,centre,derivatives):
    keep,L,gx,gy=source_interpolation(beta,centre,[21,15],.004,1.)
    flux=np.zeros((len(beta),len(NAMES)+1))
    flux[keep,0]=(L@theta)*area[keep]
    flux[keep,1:]=area[keep,None]*((gx@theta)[:,None]*derivatives[keep,:,0]+
                                               (gy@theta)[:,None]*derivatives[keep,:,1])
    return flux


def knot_flux(beta,area,amplitude,centre,derivatives,width=.00025):
    delta=beta-centre
    reference=amplitude*np.exp(-np.sum(delta*delta,axis=1)/(2*width**2))/(2*np.pi*width**2)*area
    gradient=-reference[:,None]*delta/width**2
    return np.column_stack([reference,np.einsum('ni,nki->nk',gradient,derivatives)])


def brightness(beta,area,theta,centre):
    keep,L,_,_=source_interpolation(beta,centre,[21,15],.004,1.)
    value=np.zeros(len(beta));value[keep]=(L@theta)*area[keep]
    return value


def normalized_basis(J,cutoff=1e-6):
    norm=np.linalg.norm(J,axis=0);keep=norm>0
    U,s,_=np.linalg.svd(J[:,keep]/norm[keep],full_matrices=False)
    return U[:,s>s[0]*cutoff],s


def realify(a,weight):
    value=a*weight if a.ndim==1 else a*weight[:,None]
    return np.r_[value.real,value.imag]
