"""First conditional positive pixel-source fit to actual GM068 visibilities.

This initializes the full lens/source path at low spatial frequency. Frozen
macro parameters, assumed A cutoff/V origin, no fitted gains and a coarse
image/source quadrature preclude physical posterior interpretation.
"""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy import sparse
from scipy.optimize import nnls
from astropy.io import fits
from phase3_cored_macro_lens import native_cored_deflection,multipole_deflection,circular_mass_deflection
from phase3_gm068_model_conventions import uniform_disk_point_aperture_mass
from phase3_registered_visibility_operator import response_matrix
from phase3_gm068_dirty_image import FREQUENCIES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'observation_products/gm068_source_pilot'
ARCSEC=np.pi/(180*3600)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def lens_alpha(x,y,phi,design):
    centre=tuple(design['main_centre_UV_arcsec'])
    ax,ay=native_cored_deflection(x,y,kappa0=.622,q=.811,gamma=1.747,
        rc=1e-4,centre=centre,phi_rad=np.deg2rad(phi),order=96)
    # Native axes assumed X=-l+constant, Y=m+constant for this pilot only.
    dx=-(x-centre[0]); dy=y-centre[1]
    for m,a,b in ((3,-.0046,.0025),(4,-.0004,-.0044)):
        mx,my=multipole_deflection(dx,dy,gamma=1.747,m=m,a=a,b=b)
        ax-=mx; ay+=my
    # Tie the shear angle transform to the four discrete angle hypotheses.
    native_theta=-18.6; native_shear=80.5
    angle_case=design['angle_hypotheses_deg'].index(phi)
    maps=(lambda a:-a,lambda a:a,lambda a:90+a,lambda a:90-a)
    if abs(maps[angle_case](native_theta)-phi)>1e-12:
        raise ValueError('Main lens and shear angle hypotheses are inconsistent')
    shearphi=np.deg2rad(maps[angle_case](native_shear))
    g1=.0494*np.cos(2*shearphi); g2=.0494*np.sin(2*shearphi)
    dx=x-centre[0]; dy=y-centre[1]
    ax+=g1*dx+g2*dy; ay+=g2*dx-g1*dy
    sigma=design['sigma_crit_Msun_per_arcsec2']
    rt=design['A_assumed_rt_arcsec']
    # Stable pseudo-Jaffe M_cyl/Mtot = r/rt - (r/rt)^2/(sqrt(1+(r/rt)^2)+1).
    massA=lambda r:7.83e7*((r/rt)-(r/rt)**2/(np.hypot(1,r/rt)+1))
    aax,aay=circular_mass_deflection(x,y,projected_mass=massA,sigma_crit=sigma,
                                    centre=tuple(design['A_centre_UV_arcsec']))
    massV=lambda r:uniform_disk_point_aperture_mass(r*design['pc_per_arcsec'],1.76e6,98.,4.25e5)
    vax,vay=circular_mass_deflection(x,y,projected_mass=massV,sigma_crit=sigma,
                                    centre=tuple(design['V_assumed_centre_UV_arcsec']))
    return ax+aax+vax,ay+aay+vay


def bilinear_source_map(beta,centre,shape,pixel,flux_area):
    ny,nx=shape
    x=(beta[:,0]-centre[0])/pixel+(nx-1)/2
    y=(beta[:,1]-centre[1])/pixel+(ny-1)/2
    ix=np.floor(x).astype(int); iy=np.floor(y).astype(int)
    keep=(ix>=0)&(ix<nx-1)&(iy>=0)&(iy<ny-1)
    rows=np.flatnonzero(keep); fx=x[keep]-ix[keep]; fy=y[keep]-iy[keep]
    cols=np.column_stack([iy[keep]*nx+ix[keep],iy[keep]*nx+ix[keep]+1,
                          (iy[keep]+1)*nx+ix[keep],(iy[keep]+1)*nx+ix[keep]+1])
    coefficients=np.column_stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy])*flux_area
    matrix=sparse.csr_matrix((coefficients.ravel(),(np.repeat(np.arange(len(rows)),4),cols.ravel())),shape=(len(rows),nx*ny))
    if not np.allclose(np.asarray(matrix.sum(axis=1)).ravel(),flux_area,atol=1e-16):
        raise ValueError('Source interpolation does not preserve brightness')
    return rows,matrix


def gradient_root(shape):
    ny,nx=shape; rows=[]; cols=[]; values=[]; k=0
    for y in range(ny):
        for x in range(nx):
            index=y*nx+x
            for neighbour in ([index+1] if x<nx-1 else [])+([index+nx] if y<ny-1 else []):
                rows.extend([k,k]); cols.extend([index,neighbour]); values.extend([-1.,1.]); k+=1
    gradient=sparse.csr_matrix((values,(rows,cols)),shape=(k,ny*nx)).toarray()
    return np.vstack([gradient,np.eye(ny*nx)*.01])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    design=dict(version=1,strategic_step=3,scope='coarse conditional source initialization only',
        selection='previous 4096 fixed groups; UV radius <=6e6 wavelengths, then at most 1024 equally spaced eligible IF rows',
        max_uv_wavelengths=6e6,max_IF_rows=1024,
        main_centre_UV_arcsec=[.439,-.2049],A_centre_UV_arcsec=[.4386,.3698],
        V_assumed_centre_UV_arcsec=[0.,0.],
        angle_hypotheses_deg=[18.6,-18.6,71.4,108.6],
        A_assumed_rt_arcsec=.05,A_total_mass_Msun=7.83e7,
        V_profile='published UD+PM summary, frozen; V origin set to bright UV peak only as an initialization hypothesis',
        pc_per_arcsec=7962.089686,sigma_crit_Msun_per_arcsec2=1.5010514469e11,
        image_shape=[256,256],image_pixel_arcsec=.00625,image_lower_edges_arcsec=[-.45,-1.],
        image_quadrature='2x2 Gauss-Legendre per cell; brightness ray traced at each node',
        source_shape=[21,15],source_pixel_arcsec=.004,
        source_centre='back-projection of UV image point (0,.01) arcsec separately for each angle hypothesis',
        source_constraint='nonnegative brightness; first-gradient quadratic regularization plus .01 ridge root',
        regularization_relative_strengths=[.01,.1],reference_regularization_relative_strength=.1,
        spectral_response='uniform original 32 centre nodes per IF; flat source spectrum',
        w_phase='exact reference SIN phase',time_response='exported centre-time UVW only',
        gains='fixed identity, not claimed calibrated',
        split='earlier/later than midpoint of selected 4096-group time range; model initialized using published same-data summaries',
        not_independent_validation=True,posterior_or_evidence=False,production_calibrated=False)
    design_bytes=(json.dumps(design,indent=2,sort_keys=True)+'\n').encode()
    designpath=ROOT/'phase3_gm068_source_pilot_design.json'
    if designpath.exists() and designpath.read_bytes()!=design_bytes:
        raise ValueError('Preserve the frozen design; use a new version instead')
    designpath.write_bytes(design_bytes)
    designsha=hashlib.sha256(design_bytes).hexdigest()
    cachepath=ROOT/'observation_products/gm068_coordinate/clean_visibility_pilot.npz'
    cache=np.load(cachepath)
    raw=cache['raw']; uvw0=cache['uvw_seconds']; jd0=cache['jd']; indices0=cache['group_indices']
    valid=np.isfinite(raw).all(axis=-1)&(raw[:,:,:,2]>0)
    wt=np.where(valid,raw[:,:,:,2],0.)
    vis=np.where(valid,raw[:,:,:,0]+1j*raw[:,:,:,1],0.)
    uvw=np.repeat(uvw0,8,axis=0); meanfreq=np.tile(FREQUENCIES,len(uvw0))
    weight=wt.sum(axis=2).ravel(); sumdata=(wt*vis).sum(axis=2).ravel(); sumabs=(wt*np.abs(vis)**2).sum(axis=2).ravel()
    nhand=valid.sum(axis=2).ravel()
    jd=np.repeat(jd0,8)
    uv_radius=np.hypot(uvw[:,0],uvw[:,1])*meanfreq
    eligible=np.flatnonzero((uv_radius<=design['max_uv_wavelengths'])&(weight>0))
    chosen=eligible[np.linspace(0,len(eligible)-1,min(len(eligible),design['max_IF_rows']),dtype=int)]
    if len(chosen)<500:
        raise ValueError('Insufficient actual low-frequency support for registered pilot')
    uvw=uvw[chosen]; meanfreq=meanfreq[chosen]; weight=weight[chosen]
    sumdata=sumdata[chosen]; sumabs=sumabs[chosen]; nhand=nhand[chosen]; jd=jd[chosen]
    observed=sumdata/weight
    early=jd<(jd0.min()+jd0.max())/2
    scale=json.loads((ROOT/'phase3_gm068_noise_holdout.json').read_text(encoding='utf-8'))['global_early_scale']
    pix=design['image_pixel_arcsec']; ny,nx=design['image_shape']
    xedge,yedge=design['image_lower_edges_arcsec']
    xy=[]
    for ox in (-1/np.sqrt(3),1/np.sqrt(3)):
        for oy in (-1/np.sqrt(3),1/np.sqrt(3)):
            xx,yy=np.meshgrid(xedge+(np.arange(nx)+.5+ox/2)*pix,yedge+(np.arange(ny)+.5+oy/2)*pix)
            xy.append(np.column_stack([xx.ravel(),yy.ravel()]))
    sky=np.concatenate(xy); area=pix*pix/4
    freq=meanfreq[:,None]+(np.arange(32)-15.5)*250000
    root=gradient_root(design['source_shape'])
    results=[]; images={}; sources={}; predictions={}; start=time.monotonic()
    for phi in design['angle_hypotheses_deg']:
        alpha=np.column_stack(lens_alpha(sky[:,0],sky[:,1],phi,design))
        beta=sky-alpha
        refx,refy=lens_alpha(np.array([0.]),np.array([.01]),phi,design)
        centre=np.array([-refx[0],.01-refy[0]])
        keep,L=bilinear_source_map(beta,centre,design['source_shape'],design['source_pixel_arcsec'],area)
        matrix=np.empty((len(chosen),np.prod(design['source_shape'])),complex)
        for row in range(0,len(chosen),32):
            stop=min(row+32,len(chosen))
            response=response_matrix(uvw[row:stop],freq[row:stop],1.,1.,sky[keep]*ARCSEC)
            matrix[row:stop]=(L.T@response.T).T
        if not np.isfinite(matrix).all():
            raise ValueError('Nonfinite source response')
        weighted=matrix[early]*np.sqrt(weight[early,None])/scale
        data=observed[early]*np.sqrt(weight[early])/scale
        areal=np.vstack([weighted.real,weighted.imag]); breal=np.r_[data.real,data.imag]
        normalization=float(np.sum(areal**2)/np.sum(root**2))
        for relative in design['regularization_relative_strengths']:
            lam=relative*normalization
            aug=np.vstack([areal,np.sqrt(lam)*root]); target=np.r_[breal,np.zeros(root.shape[0])]
            source,residual=nnls(aug,target,maxiter=20*areal.shape[1])
            gradient=aug.T@(aug@source-target)
            gradientscale=max(float(np.max(np.abs(aug.T@target))),1e-30)
            kkt=max(float(np.max(np.maximum(-gradient,0))),
                    float(np.max(np.abs(gradient[source>1e-6*max(float(source.max()),1e-30)]),initial=0)))/gradientscale
            pred=matrix@source
            record=dict(main_phi_UV_deg=phi,relative_regularization=relative,lambda_native=lam,
                        active_image_quadrature_nodes=len(keep),source_centre_UV_arcsec=centre.tolist(),
                        source_positive_pixels=int(np.sum(source>0)),
                        nnls_KKT_relative_violation=kkt,early_augmented_residual_norm=float(residual),
                        source_brightness_max_pipeline_flux_per_arcsec2=float(source.max()))
            for label,select in (('early',early),('late',~early)):
                rawres=float(np.sum(sumabs[select]-2*(pred[select].conj()*sumdata[select]).real
                                   +weight[select]*np.abs(pred[select])**2))
                record[label]=dict(IF_rows=int(select.sum()),positive_hand_samples=int(nhand[select].sum()),
                    conditional_chi_squared_per_real_component=rawres/scale**2/(2*nhand[select].sum()),
                    weighted_residual_fraction_of_zero_model=rawres/float(sumabs[select].sum()))
            key=f'phi{phi}_lambda{relative}'
            sources[key]=source.reshape(design['source_shape']); predictions[key]=pred
            image=np.zeros(len(sky)); image[keep]=np.asarray(L@source)/area
            images[key]=image.reshape(4,ny,nx).mean(axis=0)
            results.append(record)
            print(json.dumps(record),flush=True)
    checks=dict(nonnegative_sources=all(np.all(x>=0) and np.isfinite(x).all() for x in sources.values()),
        nnls_stationarity=all(r['nnls_KKT_relative_violation']<1e-5 for r in results),
        no_test_data_in_source_solve=bool(np.any(early) and np.any(~early)),
        all_candidates_and_regularizations_complete=len(results)==8,
        all_finite_residuals=all(np.isfinite(r['late']['conditional_chi_squared_per_real_component']) for r in results))
    if not all(checks.values()):
        raise ValueError(checks)
    best=min((r for r in results if r['relative_regularization']==.1),key=lambda r:r['early']['weighted_residual_fraction_of_zero_model'])
    record=dict(status='first_conditional_low_resolution_pixel_source_fit_complete',
        created_utc=datetime.now(timezone.utc).isoformat(),strategic_step=3,checks=checks,all_checks_passed=all(checks.values()),
        design_sha256=designsha,input_cache_sha256=digest(cachepath),selected_IF_rows=len(chosen),
        selected_positive_hand_samples=int(nhand.sum()),source_pixel_count=int(np.prod(design['source_shape'])),
        results=results,reference_early_minimum_candidate=best,elapsed_seconds=time.monotonic()-start,
        lens_and_source_globally_optimized=False,antenna_gains_fitted=False,macro_coordinate_mapping_validated=False,
        source_reconstruction_converged=False,spectral_calibration_validated=False,independent_validation=False,
        excluded_initial_attempt='observation_products/gm068_source_pilot/initial_attempt_shear_mapping_error/preservation.json',
        real_visibility_gate_ready=False,production_calibrated=False,
        caveats=['The low UV cut and coarse image/source grids are initialization controls, not a measurement of V.',
                 'A cutoff, V origin, coordinate/angle mapping and all macro parameters are conditional assumptions.',
                 'Source support is centred separately by a back-projected bright-arc initialization; candidate fits are not Bayesian evidences.',
                 'Regularization normalization uses early data only; no source covariance, marginal likelihood or dark-matter posterior is reported.',
                 'Same-observation published summaries initialize the model: the time split is descriptive, not independent confirmation.'],
        source_sha256={name:digest(ROOT/name) for name in ('phase3_gm068_source_pilot.py','phase3_gm068_source_pilot_design.json',
            'phase3_cored_macro_lens.py','phase3_registered_visibility_operator.py','phase3_gm068_model_conventions.py')})
    np.savez_compressed(OUT/'source_fits.npz',chosen_IF_rows=chosen,original_group_indices=indices0[chosen//8],
        IF_number=chosen%8+1,uvw_seconds=uvw,frequencies_hz=freq,jd=jd,early=early,weight=weight,
        observed=observed,**{f'source_{k}':v for k,v in sources.items()},
        **{f'image_{k}':v for k,v in images.items()},**{f'prediction_{k}':v for k,v in predictions.items()})
    (ROOT/'phase3_gm068_source_pilot.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for j,phi in enumerate(design['angle_hypotheses_deg']):
        key=f'phi{phi}_lambda0.1'
        source=sources[key]; image=images[key]
        r=next(r for r in results if r['main_phi_UV_deg']==phi and r['relative_regularization']==.1)
        sx=design['source_pixel_arcsec']; sn,sm=design['source_shape']
        axes[0,j].imshow(source,origin='lower',cmap='inferno',extent=[-sm*sx/2,sm*sx/2,-sn*sx/2,sn*sx/2])
        axes[0,j].set_title(f'Fixed phi={phi} deg; positive source')
        axes[0,j].set(xlabel='Source offset x [arcsec]',ylabel='Source offset y [arcsec]')
        axes[1,j].imshow(image,origin='lower',cmap='inferno',extent=[xedge,xedge+nx*pix,yedge,yedge+ny*pix])
        axes[1,j].invert_xaxis()
        axes[1,j].set(xlabel='UV east l [arcsec]',ylabel='UV north m [arcsec]',
                      title=f'Late conditional chi2/component={r["late"]["conditional_chi_squared_per_real_component"]:.2f}')
    fig.suptitle('First coarse same-data source pilot: fixed macro/A/V, no gain fit, no posterior',fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT/'coarse_source_and_images.png',dpi=150)
    plt.close(fig)
    print(json.dumps(dict(status=record['status'],checks=checks,reference_candidate=best,elapsed_seconds=record['elapsed_seconds']),indent=2))


if __name__=='__main__':
    main()
