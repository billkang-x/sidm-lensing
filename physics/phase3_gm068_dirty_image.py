"""Full-data IF-centre natural dirty image for coordinate QA, not lens inference.

Raw positive weights are preserved. RR/LL are pooled under the unpolarized
intensity convention. No extra RFI or baseline/time cuts, no CLEAN, no selfcal.
The centre-frequency/coplanar diagnostic must not enter a calibrated likelihood.
"""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time
import numpy as np
from astropy.io import fits
import finufft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'observation_products/gm068_coordinate'
ARCSEC=np.pi/(180*3600)
FREQUENCIES=np.array([1630615000,1638365000,1646615000,1654365000,
                      1662615000,1670365000,1678615000,1686365000],float)


def check_transform():
    uv=np.array([[.012,-.01],[.003,.02],[-.009,-.015]])*1.63e9
    pixel=.0015*ARCSEC
    flux=np.array([1+2j,3-1j,-.4+.3j])
    actual=finufft.nufft2d1(2*np.pi*uv[:,0]*pixel,2*np.pi*uv[:,1]*pixel,
                            flux,(9,11),isign=1,eps=1e-12,nthreads=2)
    kx=np.arange(9)-4; ky=np.arange(11)-5
    expected=np.sum(flux[:,None,None]*np.exp(2j*np.pi*pixel*(
        uv[:,0,None,None]*kx[None,:,None]+uv[:,1,None,None]*ky[None,None,:])),axis=0)
    error=float(np.max(np.abs(actual-expected)))
    if error>1e-9:
        raise ValueError('Dirty image coordinate/phase convention failed direct test')
    return error


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    direct_error=check_transform()
    path=ROOT/'observational_data/gm068/gm068_B1938+666.UVDATA.FITS'
    # Original provenance required before reading actual data.
    expected='4d78a1d81e39d819318714faac7a1901fab907ec5a090a9175c9260967537982'
    sha=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
    if sha!=expected:
        raise ValueError('Input changed')
    n=801; pixel_arcsec=.0015; pixel=pixel_arcsec*ARCSEC
    total=np.zeros((n,n),complex); beam=np.zeros((n,n),complex)
    weightsum=0.; samples=0; records=[]
    start=time.monotonic()
    with fits.open(path,memmap=True) as hdus:
        group=hdus[0].data
        u=group.par('UU---SIN').astype(float)
        v=group.par('VV---SIN').astype(float)
        w=group.par('WW---SIN').astype(float)
        raw=group.data[:,0,0,:,0,:,:]
        for j,freq in enumerate(FREQUENCIES):
            values=np.asarray(raw[:,j,:,:],float)
            valid=np.isfinite(values).all(axis=-1)&(values[:,:,2]>0)
            wt=np.where(valid,values[:,:,2],0.)
            vis=np.where(valid,values[:,:,0]+1j*values[:,:,1],0.)
            coefficient=np.ascontiguousarray(np.sum(wt*vis,axis=1))
            sumwt=np.ascontiguousarray(wt.sum(axis=1))
            use=sumwt>0
            x=np.ascontiguousarray(2*np.pi*u[use]*freq*pixel)
            y=np.ascontiguousarray(2*np.pi*v[use]*freq*pixel)
            total+=finufft.nufft2d1(x,y,np.ascontiguousarray(coefficient[use]),
                                     (n,n),isign=1,eps=1e-9,nthreads=4)
            beam+=finufft.nufft2d1(x,y,np.ascontiguousarray(sumwt[use],dtype=complex),
                                    (n,n),isign=1,eps=1e-9,nthreads=4)
            weightsum+=float(sumwt.sum()); samples+=int(valid.sum())
            records.append(dict(IF=j+1,frequency_hz=freq,groups=int(use.sum()),
                                hand_samples=int(valid.sum()),raw_weight_sum=float(sumwt.sum())))
            print(json.dumps(records[-1]),flush=True)
        maxw=float(np.max(np.abs(w)))
        phase_ra=float(hdus[0].header['CRVAL6'])
        phase_dec=float(hdus[0].header['CRVAL7'])
    # axis0=east (l), axis1=north (m); write an explicitly labelled numerical grid.
    dirty=(total.real/weightsum).T; psf=(beam.real/weightsum).T
    axis=(np.arange(n)-n//2)*pixel_arcsec
    np.savez_compressed(OUT/'ifcentre_dirty.npz',dirty=dirty,psf=psf,
                        east_arcsec=axis,north_arcsec=axis)
    peak=np.unravel_index(np.argmax(dirty),dirty.shape)
    radius_sq=2*(n//2*pixel)**2
    w_bound=float(2*np.pi*FREQUENCIES.max()*maxw*radius_sq/(1+np.sqrt(1-radius_sq)))
    result=dict(status='coordinate_diagnostic_only',created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha,groups=len(u),positive_hand_samples=samples,IFs=records,
        grid_size=n,pixel_arcsec=pixel_arcsec,phase_ra_deg=phase_ra,phase_dec_deg=phase_dec,
        convention='V=sum(flux*exp(-2pi*i*nu*(u*l+v*m+w*(n-1)))); diagnostic adjoint is +phase',
        direct_transform_test_max_abs=direct_error,
        peak=dict(east_arcsec=float(axis[peak[1]]),north_arcsec=float(axis[peak[0]]),
                  raw_pipeline_flux_units=float(dirty[peak])),
        ignored_w_phase_bound_rad=w_bound,psf_origin=float(psf[n//2,n//2]),
        elapsed_seconds=time.monotonic()-start,
        averaging='one IF centre only; not the band-averaged forward/adjoint',
        no_additional_flags_or_selfcal=True,source_reconstruction=False,
        flux_scale_independently_validated=False,real_visibility_gate_ready=False,
        production_calibrated=False,
        versions={name:importlib.metadata.version(name) for name in ('numpy','astropy','finufft','lenstronomy')})
    if samples!=30173833 or abs(psf[n//2,n//2]-1)>1e-8:
        raise ValueError('Full-data accounting or beam normalization failed')
    (ROOT/'phase3_gm068_dirty_image.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    extent=[axis[0]-pixel_arcsec/2,axis[-1]+pixel_arcsec/2]*2
    fig,axes=plt.subplots(1,2,figsize=(13,5.4))
    vmax=np.max(dirty)
    im=axes[0].imshow(dirty,origin='lower',extent=extent,cmap='inferno',vmin=-.05*vmax,vmax=vmax)
    axes[0].scatter([axis[peak[1]]],[axis[peak[0]]],s=35,facecolors='none',edgecolors='cyan')
    axes[0].set_title('Original visibilities: IF-centre dirty image')
    fig.colorbar(im,ax=axes[0],label='Raw pipeline flux units; not an independent Jy scale')
    im=axes[1].imshow(psf,origin='lower',extent=extent,cmap='RdBu_r',vmin=-.2,vmax=.2)
    axes[1].set_title('Natural dirty beam (clipped colour scale)')
    fig.colorbar(im,ax=axes[1],label='Normalized beam response')
    for ax in axes:
        ax.set(xlabel='SIN east l offset [arcsec]',ylabel='SIN north m offset [arcsec]')
        ax.invert_xaxis()
    fig.suptitle('Coordinate QA only: no deconvolution, no selfcal; averaging not inverted',fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT/'ifcentre_dirty.png',dpi=160)
    plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
