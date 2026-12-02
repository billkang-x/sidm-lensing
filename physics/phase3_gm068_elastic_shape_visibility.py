"""Conditional elastic evolution shapes on a baseline-stratified GM068 subset.

Replace the entire published V component. The same-observation aperture
summaries initialize scales only and are never added to the UV likelihood.
All conclusions remain conditional on the registered source and macro family.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.optimize import nnls

from phase3_cored_macro_lens import circular_mass_deflection
from phase3_elastic_gm068_aperture_scale import mass_and_slope
from phase3_gm068_dirty_image import FREQUENCIES
from phase3_gm068_model_conventions import uniform_disk_point_aperture_mass
from phase3_gm068_source_pilot import lens_alpha, gradient_root, ARCSEC
from phase3_profiled_source_gain import source_interpolation, uniform_channel_response
from phase3_registered_visibility_operator import registered_directions, response_matrix

ROOT=Path(__file__).resolve().parent
NAME='phase3_gm068_elastic_shape_visibility_v1'
OUT=ROOT/'observation_products'/NAME
AGES=(30,40,50,80,90,100)
CONFIGS=(
    dict(name='coarse',shape=[17,13],pixel_arcsec=.005,offset_pixels=[0.,0.]),
    dict(name='reference',shape=[21,15],pixel_arcsec=.004,offset_pixels=[0.,0.]),
    dict(name='fine_shifted',shape=[29,21],pixel_arcsec=.0028,offset_pixels=[.5,-.5]),
)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def freeze():
    inputs=['phase3_elastic_gm068_aperture_scale_v2.json',
            'phase3_elastic_gm068_aperture_scale_v2_audit.json',
            'observation_products/phase3_elastic_gm068_aperture_scale_v2/physical_profiles.npz',
            'observation_products/gm068_coordinate/clean_visibility_pilot.npz',
            'observation_products/gm068_source_pilot/source_fits.npz',
            'phase3_gm068_source_pilot.json','phase3_gm068_source_pilot_design.json',
            'phase3_gm068_noise_holdout.json','phase3_gm068_elastic_shape_visibility_plan.md']
    sources=[Path(__file__).name,'phase3_cored_macro_lens.py',
             'phase3_elastic_gm068_aperture_scale.py','phase3_gm068_source_pilot.py',
             'phase3_profiled_source_gain.py','phase3_registered_visibility_operator.py',
             'phase3_gm068_model_conventions.py','phase3_gm068_dirty_image.py']
    d=dict(name=NAME,strategic_step=3,ages_tr0=list(AGES),reference_age_tr0=40,
        source_configs=list(CONFIGS),relative_regularization=.1,
        observation=dict(selection='Sort finite positive paired IF rows of the 4096-group cache by UV radius; divide sorted ranks into eight equal-count strata; take 256 equally spaced ranks per stratum, inclusive of endpoints; final order by flattened cache index',
                         strata=8,rows_per_stratum=256,max_rows=2048,
                         intensity='(RR+LL)/2',variance='rho=+1 envelope: weight=4/(1/sqrt(wR)+1/sqrt(wL))^2',
                         scale='frozen global_early_scale; descriptive and conditional',
                         split='group JD below versus above midpoint of all 4096 cache groups; not independent validation',
                         calibration='Existing pipeline calibration already applied; identity residual gains, no second calibration'),
        lens=dict(V='Remove published V UD+PM using the exact old units; add full elastic mass deflection centred at old V origin',
                  A='Remove old A and restore the same published A mass and rt at the new registered Sigma_crit',
                  macro='Published phi=18.6 native main lens, m3/m4, shear and centres frozen; coordinate hypothesis remains conditional',
                  scales='Each age uses its audited fitted A and rs. The two aperture summaries are initialization only, never an extra likelihood',
                  profile='Uniform 3D shells, interpolated log(M)-log(R) on 32769 log nodes plus all shell edges; central R^2 and outer constant continuation',
                  profile_validation='Independent direct shell evaluation at 2048 radii and 65537-node lookup; relative mass error <2e-6'),
        source=dict(support='Continuous zero ring one pixel outside free-node centres; zero-extended bilinear brightness',
                    centre='Frozen pilot phi18.6 backprojection, plus registered grid shifts; not recentered for each age',
                    penalty='0.1 * trace(Aw_ref40^H Aw_ref40)/trace(root^T root), early rows only, one shared lambda per grid across all ages',
                    constraint='Nonnegative source; NNLS at all 18 age-grid combinations'),
        quadrature=dict(crop_lower_arcsec=[-.45,-1.],crop_width_arcsec=1.6,
                        main=dict(side=512,gauss=4),fine=dict(side=1024,gauss=3),
                        central_patch_halfwidth_arcsec=.025,
                        patch='Replace complete cells inside central square by 2x2 Gauss quadtree: side_pc <=max(.0025/refine,nearest_radius_pc/(4*refine)); refine=1 main,2 fine',
                        fine_control='Same source at each age/grid; compare both absolute predictions and age-minus40 responses',
                        limits='Two quadratures are a finite sensitivity check, not a rigorous convergence bound'),
        operator=dict(channels=32,spacing_hz=250000.,frequency_average='Uniform original channel centres',
                      w_phase='registered exact SIN sqrt convention',time='Exported centre-time UVW',kernel_row_chunk=32),
        nuisance=dict(reference_age=40,halo=['ln mass unit','ln scale radius'],
                      macro=['main deflection amplitude','main centre x','main centre y','external shear g1','external shear g2'],
                      additional=['common real gain','common imaginary gain'],
                      derivative_step=1e-4,projection='Column-normalized SVD; relative singular cutoff 1e-8, all subset rows',
                      source='Unconstrained real source tangent including zero pixels is an absorption diagnostic; not NNLS marginalization'),
        thresholds=dict(kkt=1e-7,operator_abs=1e-10,profile_relative=2e-6,
                        shape_refinement_noise_norm=.01,absolute_refinement_noise_norm=.1),
        budget='18 observed source fits; two whole-image quadratures; local reference tangents; no extra ages, mass grid, noise injections or nonlinear optimization in this unit',
        stop_rule='Interpret physical response only with quadrature sensitivity reported. If oracle subset response is weak, calculate an all-baseline conditional upper bound before ruling out full observation information.',
        no_particle_mass_labels=True,posterior_computed=False,step2_closed=True,
        input_sha256={n:sha(ROOT/n) for n in inputs},source_sha256={n:sha(ROOT/n) for n in sources})
    path=ROOT/(NAME+'_design.json')
    if path.exists():
        old=read(path.name)
        if old != d: raise ValueError('Frozen design changed; preserve and version')
    else: save(path,d)
    return d


def select_data(design):
    z=np.load(ROOT/'observation_products/gm068_coordinate/clean_visibility_pilot.npz')
    raw=z['raw'].reshape(-1,2,3)
    valid=np.isfinite(raw).all(axis=(1,2)) & np.all(raw[:,:,2]>0,axis=1)
    uvw=np.repeat(z['uvw_seconds'],8,axis=0)
    centres=np.tile(np.asarray(FREQUENCIES),len(z['uvw_seconds']))
    uv=np.hypot(uvw[:,0],uvw[:,1])*centres
    eligible=np.flatnonzero(valid)
    ranks=eligible[np.argsort(uv[eligible],kind='stable')]
    blocks=np.array_split(ranks,design['observation']['strata'])
    chosen=np.sort(np.concatenate([b[np.linspace(0,len(b)-1,design['observation']['rows_per_stratum'],dtype=int)] for b in blocks]))
    r=raw[chosen].astype(float)
    weight=4/(1/np.sqrt(r[:,0,2])+1/np.sqrt(r[:,1,2]))**2
    observed=(r[:,0,0]+r[:,1,0]+1j*(r[:,0,1]+r[:,1,1]))/2
    jd=np.repeat(z['jd'],8)[chosen]
    early=jd<(z['jd'].min()+z['jd'].max())/2
    return dict(chosen=chosen,raw_hands=r,uvw=uvw[chosen],frequency_centres=centres[chosen],
                frequency=centres[chosen,None]+(np.arange(32)-15.5)*250000,
                uv_radius=uv[chosen],weight=weight,observed=observed,early=early,jd=jd,
                group_indices=z['group_indices'][chosen//8],eligible_rows=np.array(len(eligible)))


def load_family():
    result=read('phase3_elastic_gm068_aperture_scale_v2.json')
    if not read('phase3_elastic_gm068_aperture_scale_v2_audit.json')['all_checks_passed']:
        raise ValueError('Physical family audit required')
    z=np.load(ROOT/result['artifact'])
    family={}
    for age in AGES:
        i=int(np.flatnonzero(z['times']==age)[0])
        family[age]=dict(edges=z['r'][i],dm=z['dm'],rs=float(z['fitted_rs_pc'][i]),A=float(z['fitted_mass_unit_msun'][i]))
    return family,result['pc_per_arcsec'],result['sigma_critical_msun_arcsec2']


def table(family,points=32769):
    tables={}
    for age,p in family.items():
        physical_edges=p['edges']*p['rs']
        R=np.unique(np.r_[np.geomspace(1e-8,physical_edges[-1],points),physical_edges[physical_edges>0]])
        values=[]
        for start in range(0,len(R),2048):
            values.append(mass_and_slope(p['edges'],p['dm'],R[start:start+2048]/p['rs'])[0]*p['A'])
        tables[age]=(R,np.concatenate(values))
    return tables


def interp_mass(radius,entry):
    r,m=entry
    logradius=np.log(np.maximum(radius,1e-300))
    value=np.exp(np.interp(logradius,np.log(r),np.log(m)))
    return np.where(radius<r[0],m[0]*(radius/r[0])**2,value)


def component_fields(sky,pilot,sigma):
    original=np.column_stack(lens_alpha(sky[:,0],sky[:,1],18.6,pilot))
    v=lambda r:uniform_disk_point_aperture_mass(r*pilot['pc_per_arcsec'],1.76e6,98.,4.25e5)
    vold=np.column_stack(circular_mass_deflection(sky[:,0],sky[:,1],projected_mass=v,
        sigma_crit=pilot['sigma_crit_Msun_per_arcsec2'],centre=tuple(pilot['V_assumed_centre_UV_arcsec'])))
    rt=pilot['A_assumed_rt_arcsec']
    am=lambda r:7.83e7*((r/rt)-(r/rt)**2/(np.hypot(1,r/rt)+1))
    anew=np.column_stack(circular_mass_deflection(sky[:,0],sky[:,1],projected_mass=am,
        sigma_crit=sigma,centre=tuple(pilot['A_centre_UV_arcsec'])))
    aold=anew*(sigma/pilot['sigma_crit_Msun_per_arcsec2'])
    main=original-vold-aold
    return main+anew,main


def halo_field(sky,entry,pc,sigma,lnA=0.,lnrs=0.):
    rr=np.hypot(sky[:,0],sky[:,1])
    mass=interp_mass(rr*pc*np.exp(-lnrs),entry)*np.exp(lnA)
    factor=np.divide(mass,np.pi*sigma*rr**2,out=np.zeros_like(rr),where=rr>0)
    return sky*factor[:,None]


def patch_nodes(pc,refine):
    pending=[(0.,0.,.05)]; leaves=[]
    while pending:
        x,y,side=pending.pop()
        near=np.hypot(max(abs(x)-side/2,0),max(abs(y)-side/2,0))*pc
        if side*pc<=max(.0025/refine,near/(4*refine)):
            leaves.append((x,y,side))
        else:
            for sx in [-1,1]:
                for sy in [-1,1]: pending.append((x+sx*side/4,y+sy*side/4,side/2))
    c=np.array(leaves); skies=[];areas=[]
    for ox in [-1/np.sqrt(3),1/np.sqrt(3)]:
        for oy in [-1/np.sqrt(3),1/np.sqrt(3)]:
            skies.append(c[:,:2]+c[:,2,None]*np.array([ox,oy])/2)
            areas.append(c[:,2]**2/4)
    return np.concatenate(skies),np.concatenate(areas)


def prepare_geometry(design,label,pilot,entries,pc,sigma,centre):
    """Stream all crop nodes, retaining only the union of source supports."""
    q=design['quadrature'][label]; n=q['side']; pix=1.6/n
    x=-.45+(np.arange(n)+.5)*pix; y=-1.+(np.arange(n)+.5)*pix
    xx,yy=np.meshgrid(x,y); cells=np.column_stack([xx.ravel(),yy.ravel()])
    inside=(np.abs(cells[:,0])<.025-1e-10)&(np.abs(cells[:,1])<.025-1e-10)
    outside=cells[~inside]
    g,w=leggauss(q['gauss']); skies=[];areas=[];bases=[];mains=[]
    area_sum=0.;total=0;start_time=time.monotonic()

    def consume(sky,area):
        nonlocal area_sum,total
        base,main=component_fields(sky,pilot,sigma)
        union=np.zeros(len(sky),bool)
        for age in AGES:
            beta=sky-base-halo_field(sky,entries[age],pc,sigma)
            for cfg in CONFIGS:
                c=centre+np.asarray(cfg['offset_pixels'])*cfg['pixel_arcsec']
                ny,nx=cfg['shape']; pad=np.array([(nx+1)/2,(ny+1)/2])*cfg['pixel_arcsec']
                union |= np.all(abs(beta-c)<=pad,axis=1)
        skies.append(sky[union]);areas.append(area[union]);bases.append(base[union]);mains.append(main[union])
        area_sum+=float(area.sum()); total+=len(sky)

    for i in range(len(g)):
        for j in range(len(g)):
            offset=np.array([g[i],g[j]])*pix/2
            for begin in range(0,len(outside),32768):
                sky=outside[begin:begin+32768]+offset
                consume(sky,np.full(len(sky),pix**2*w[i]*w[j]/4))
    psky,pa=patch_nodes(pc,1 if label=='main' else 2)
    for begin in range(0,len(psky),32768): consume(psky[begin:begin+32768],pa[begin:begin+32768])
    sky=np.concatenate(skies);area=np.concatenate(areas);base=np.concatenate(bases);main=np.concatenate(mains)
    if abs(area_sum-2.56)>1e-10: raise ValueError('Crop partition failed')
    return sky,area,base,main,dict(total_nodes=total,union_active_nodes=len(sky),total_area_arcsec2=area_sum,
                                minimum_radius_pc=float(np.min(np.hypot(*sky.T))*pc),
                                active_nodes_below_1pc=int(np.sum(np.hypot(*sky.T)*pc<1)),
                                elapsed_seconds=time.monotonic()-start_time)


def make_maps(sky,area,base,entries,pc,sigma,centre):
    maps={}
    for age in AGES:
        beta=sky-base-halo_field(sky,entries[age],pc,sigma)
        for cfg in CONFIGS:
            c=centre+np.asarray(cfg['offset_pixels'])*cfg['pixel_arcsec']
            keep,L,dx,dy=source_interpolation(beta,c,cfg['shape'],cfg['pixel_arcsec'],1.)
            maps[(cfg['name'],age)]=(keep,L.multiply(area[keep,None]).tocsr(),dx,dy)
    return maps


def build_matrices(data,sky,maps):
    directions=registered_directions(sky*ARCSEC)
    matrices={key:np.zeros((len(data['uvw']),m[1].shape[1]),complex) for key,m in maps.items()}
    for begin in range(0,len(data['uvw']),32):
        end=min(begin+32,len(data['uvw']))
        kernel=uniform_channel_response(data['uvw'][begin:end]@directions.T,data['frequency_centres'][begin:end,None])
        for key,(keep,L,dx,dy) in maps.items():
            matrices[key][begin:end]=(L.T@kernel[:,keep].T).T
    probe=np.linspace(0,len(sky)-1,64,dtype=int)
    direct=response_matrix(data['uvw'][:4],data['frequency'][:4],1.,1.,sky[probe]*ARCSEC)
    test=uniform_channel_response(data['uvw'][:4]@directions[probe].T,data['frequency_centres'][:4,None])
    return matrices,float(np.max(abs(direct-test)))


def fit(A,y,weight,early,scale,root,lam):
    sw=np.sqrt(weight[early])/scale; Aw=A[early]*sw[:,None]
    matrix=np.vstack([Aw.real,Aw.imag,np.sqrt(lam)*root])
    target=np.r_[y[early].real*sw,y[early].imag*sw,np.zeros(root.shape[0])]
    s,_=nnls(matrix,target,maxiter=30*matrix.shape[1])
    g=matrix.T@(matrix@s-target); norm=max(float(np.max(abs(matrix.T@target))),1e-30)
    positive=s>max(float(s.max()),1e-30)*1e-7
    kkt=max(float(np.max(np.maximum(-g,0))),float(np.max(abs(g[positive]),initial=0)))/norm
    return s,A@s,kkt,float(lam*np.sum((root@s)**2))


def score(p,y,weight,mask,scale):
    p=p[mask];y=y[mask];w=weight[mask]
    gain=np.vdot(p*w,y)/max(float(np.sum(w*abs(p)**2)),1e-300)
    return dict(chi2=float(np.sum(w*abs(p-y)**2)/scale**2),
                gain_chi2=float(np.sum(w*abs(gain*p-y)**2)/scale**2),
                gain=[float(gain.real),float(gain.imag)],real_components=int(2*mask.sum()))


def project(delta,basis):
    norms=np.linalg.norm(basis,axis=0);keep=norms>1e-30
    u,s,v=np.linalg.svd(basis[:,keep]/norms[keep],full_matrices=False)
    rank=int(np.sum(s>s[0]*1e-8)) if len(s) else 0
    return delta-u[:,:rank]@(u[:,:rank].T@delta),rank


def nuisance_predictions(data,sky,area,base,main,maps,entries,pc,sigma,pilot,sources,h):
    # Derivatives of beta with respect to nuisance coordinates.
    derivs=[]
    for lnA,lnrs in [(h,0),(0,h)]:
        plus=halo_field(sky,entries[40],pc,sigma,lnA,lnrs)
        minus=halo_field(sky,entries[40],pc,sigma,-lnA,-lnrs)
        derivs.append(-(plus-minus)/(2*h))
    derivs.append(-main)
    for axis in [0,1]:
        pp=dict(pilot);pm=dict(pilot)
        pp['main_centre_UV_arcsec']=list(pilot['main_centre_UV_arcsec'])
        pm['main_centre_UV_arcsec']=list(pilot['main_centre_UV_arcsec'])
        pp['main_centre_UV_arcsec'][axis]+=h;pm['main_centre_UV_arcsec'][axis]-=h
        plus=component_fields(sky,pp,sigma)[1];minus=component_fields(sky,pm,sigma)[1]
        derivs.append(-(plus-minus)/(2*h))
    dx=sky[:,0]-pilot['main_centre_UV_arcsec'][0]
    dy=sky[:,1]-pilot['main_centre_UV_arcsec'][1]
    derivs.extend([-np.column_stack([dx,-dy]),-np.column_stack([dy,dx])])
    derivs=np.stack(derivs,axis=1)
    integrands=[]
    for cfg in CONFIGS:
        keep,L,gx,gy=maps[(cfg['name'],40)]
        sx=gx@sources[(cfg['name'],40)];sy=gy@sources[(cfg['name'],40)]
        tmp=np.zeros((len(sky),7))
        tmp[keep]=area[keep,None]*(sx[:,None]*derivs[keep,:,0]+sy[:,None]*derivs[keep,:,1])
        integrands.append(tmp)
    total=np.concatenate(integrands,axis=1)
    directions=registered_directions(sky*ARCSEC)
    pred=np.empty((len(data['uvw']),21),complex)
    for b in range(0,len(pred),32):
        e=min(b+32,len(pred))
        kernel=uniform_channel_response(data['uvw'][b:e]@directions.T,data['frequency_centres'][b:e,None])
        pred[b:e]=kernel@total
    return {cfg['name']:pred[:,i*7:(i+1)*7] for i,cfg in enumerate(CONFIGS)}


def main():
    started=time.monotonic(); design=freeze();OUT.mkdir(parents=True,exist_ok=True)
    if (ROOT/(NAME+'.json')).exists(): raise ValueError('Completed unit exists')
    data=select_data(design)
    family,pc,sigma=load_family(); entries=table(family)
    pilot=read('phase3_gm068_source_pilot_design.json')
    centre=np.array(read('phase3_gm068_source_pilot.json')['reference_early_minimum_candidate']['source_centre_UV_arcsec'])
    scale=float(read('phase3_gm068_noise_holdout.json')['global_early_scale'])
    np.savez_compressed(OUT/'selected_data.npz',**data,scale=np.array(scale),source_centre=centre)
    validations=[]
    for age,p in family.items():
        r=np.geomspace(1e-7,15000,2048)
        exact=p['A']*mass_and_slope(p['edges'],p['dm'],r/p['rs'])[0]
        err=float(np.max(abs(interp_mass(r,entries[age])/exact-1)))
        validations.append(dict(age=age,table_relative_error=err))
    print(json.dumps(dict(stage='registered_selection',rows=len(data['chosen']),uv_range=data['uv_radius'][[np.argmin(data['uv_radius']),np.argmax(data['uv_radius'])]].tolist(),profile_validation=validations)),flush=True)
    all_matrices={};geometries={};operator={};geometry=None
    for label in ['main','fine']:
        path=OUT/(label+'_matrices.npz')
        if path.exists():
            z=np.load(path)
            all_matrices[label]={(cfg['name'],age):z[f'matrix_{cfg["name"]}_{age}'] for cfg in CONFIGS for age in AGES}
            meta=read(str((OUT/(label+'_geometry.json')).relative_to(ROOT)))
            geometries[label]=meta['geometry'];operator[label]=meta['operator_error']
            continue
        sky,area,base,mainfield,geo=prepare_geometry(design,label,pilot,entries,pc,sigma,centre)
        maps=make_maps(sky,area,base,entries,pc,sigma,centre)
        print(json.dumps(dict(stage='geometry',label=label,**geo)),flush=True)
        matrices,error=build_matrices(data,sky,maps)
        np.savez_compressed(path,**{f'matrix_{cfg}_{age}':A for (cfg,age),A in matrices.items()})
        save(OUT/(label+'_geometry.json'),dict(geometry=geo,operator_error=error))
        all_matrices[label]=matrices;geometries[label]=geo;operator[label]=error
        if label=='fine': geometry=(sky,area,base,mainfield,maps)
        print(json.dumps(dict(stage='matrices_complete',label=label,elapsed_seconds=time.monotonic()-started)),flush=True)
    # Fine quadrature defines source solves; main is a registered sensitivity check.
    matrices=all_matrices['fine']; sources={};preds={};rows=[];lambdas={}
    arrays={}
    sw=np.sqrt(data['weight'])/scale
    truth=np.load(ROOT/'observation_products/gm068_source_pilot/source_fits.npz')['source_phi18.6_lambda0.1'].ravel()
    refinement=[];pairs=[]
    for cfg in CONFIGS:
        name=cfg['name'];root=gradient_root(cfg['shape'])
        ref=matrices[(name,40)][data['early']]*sw[data['early'],None]
        lam=.1*float(np.sum(abs(ref)**2)/np.sum(root**2));lambdas[name]=lam
        for age in AGES:
            s,p,kkt,reg=fit(matrices[(name,age)],data['observed'],data['weight'],data['early'],scale,root,lam)
            sources[(name,age)]=s;preds[(name,age)]=p
            arrays[f'source_{name}_{age}']=s;arrays[f'prediction_{name}_{age}']=p
            rows.append(dict(source_config=name,age_tr0=age,lambda_native=lam,kkt=kkt,source_minimum=float(s.min()),
                             regularization=reg,early=score(p,data['observed'],data['weight'],data['early'],scale),
                             late=score(p,data['observed'],data['weight'],~data['early'],scale)))
        print(json.dumps(dict(stage='source_fits_complete',grid=name)),flush=True)
        frozen=sources[(name,40)]
        for age in AGES:
            f=matrices[(name,age)];m=all_matrices['main'][(name,age)]
            df=(f-matrices[(name,40)])@frozen
            dm=(m-all_matrices['main'][(name,40)])@frozen
            refinement.append(dict(source_config=name,age_tr0=age,
                absolute_prediction_difference_noise_norm=float(np.linalg.norm(sw*((f-m)@frozen))),
                shape_response_noise_norm=float(np.linalg.norm(sw*df)),
                shape_refinement_difference_noise_norm=float(np.linalg.norm(sw*(df-dm)))))
        for i,age1 in enumerate(AGES):
            for age2 in AGES[i+1:]:
                delta=(matrices[(name,age2)]-matrices[(name,age1)])@frozen
                pairs.append(dict(source_config=name,age1=age1,age2=age2,
                                  fixed_source_noise_distance=float(np.linalg.norm(sw*delta))))
    # Save fits before tangent calculations; resume is deterministic from matrices.
    np.savez_compressed(OUT/'source_fits.npz',**arrays)
    if geometry is None:
        sky,area,base,mainfield,geo=prepare_geometry(design,'fine',pilot,entries,pc,sigma,centre)
        maps=make_maps(sky,area,base,entries,pc,sigma,centre)
    else: sky,area,base,mainfield,maps=geometry
    derivatives=nuisance_predictions(data,sky,area,base,mainfield,maps,entries,pc,sigma,pilot,sources,design['nuisance']['derivative_step'])
    projected=[]; tangent_arrays={}
    for cfg in CONFIGS:
        name=cfg['name']; A=matrices[(name,40)]*sw[:,None]
        source_basis=np.vstack([A.real,A.imag])
        p=preds[(name,40)]; d=derivatives[name]
        physical=np.column_stack([d,p,1j*p])*sw[:,None]
        realphysical=np.vstack([physical.real,physical.imag])
        tangent_arrays[f'derivatives_{name}']=d
        for age in AGES:
            dc=(matrices[(name,age)]-matrices[(name,40)])@sources[(name,40)]*sw
            delta=np.r_[dc.real,dc.imag]
            rsource,rank1=project(delta,source_basis)
            rall,rank2=project(delta,np.column_stack([source_basis,realphysical]))
            projected.append(dict(source_config=name,age_tr0=age,raw_noise_distance=float(np.linalg.norm(delta)),
                                  source_projected_noise_distance=float(np.linalg.norm(rsource)),
                                  source_macro_scale_gain_projected_noise_distance=float(np.linalg.norm(rall)),
                                  source_rank=rank1,total_rank=rank2))
            tangent_arrays[f'residual_{name}_{age}']=rall
    np.savez_compressed(OUT/'tangents.npz',**tangent_arrays)
    artifacts=[OUT/n for n in ['selected_data.npz','main_matrices.npz','fine_matrices.npz','source_fits.npz','tangents.npz','main_geometry.json','fine_geometry.json']]
    checks=dict(frozen_provenance=all(sha(ROOT/n)==h for key in ['source_sha256','input_sha256'] for n,h in design[key].items()),
                selected_2048_unique=len(np.unique(data['chosen']))==2048,
                positive_paired_weights=bool(np.all(data['weight']>0)),
                high_baselines_included=float(data['uv_radius'].max())>5e7,
                profile_accuracy=max(v['table_relative_error'] for v in validations)<design['thresholds']['profile_relative'],
                exact_operator=max(operator.values())<design['thresholds']['operator_abs'],
                area_partition=all(abs(g['total_area_arcsec2']-2.56)<1e-10 for g in geometries.values()),
                subpc_resolved=all(g['active_nodes_below_1pc']>1000 for g in geometries.values()),
                eighteen_source_fits=len(rows)==18,
                source_stationarity=max(r['kkt'] for r in rows)<design['thresholds']['kkt'],
                nonnegative_source=min(r['source_minimum'] for r in rows)>=0,
                projection_contracts=all(r['source_macro_scale_gain_projected_noise_distance']<=r['source_projected_noise_distance']+1e-10 and r['source_projected_noise_distance']<=r['raw_noise_distance']+1e-10 for r in projected))
    numerical=dict(shape_refinement_target_met=max(r['shape_refinement_difference_noise_norm'] for r in refinement)<.01,
                   absolute_refinement_target_met=max(r['absolute_prediction_difference_noise_norm'] for r in refinement)<.1)
    result=dict(name=NAME,created_utc=datetime.now(timezone.utc).isoformat(),strategic_step=3,
                design_sha256=sha(ROOT/(NAME+'_design.json')),input_sha256=design['input_sha256'],source_sha256=design['source_sha256'],
                artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in artifacts},
                checks=checks,all_integrity_checks_passed=all(checks.values()),numerical_targets=numerical,
                selected_rows=len(data['chosen']),eligible_cache_rows=int(data['eligible_rows']),
                early_rows=int(data['early'].sum()),late_rows=int((~data['early']).sum()),
                uv_range_wavelengths=[float(data['uv_radius'].min()),float(data['uv_radius'].max())],
                selected_weight_sum=float(data['weight'].sum()),scale=scale,pc_per_arcsec=pc,sigma_crit=sigma,
                profile_validation=validations,geometries=geometries,operator_error=operator,
                results=rows,refinement=refinement,pairwise_fixed_source=pairs,tangent_response=projected,
                elapsed_seconds=time.monotonic()-started,step2_closed=True,
                age_posterior_computed=False,particle_mass_posterior_computed=False,production_calibrated=False,
                full_observation_information_test=False,
                scope='Baseline-stratified subset, conditional macro/coordinates/crop/noise/source family. Fitted age scores and tangent projections are diagnostics, not evidences or physical age/mass preferences.')
    save(ROOT/(NAME+'.json'),result)
    print(json.dumps(dict(checks=checks,numerical_targets=numerical,pairwise_max=max(p['fixed_source_noise_distance'] for p in pairs),
                          elapsed_seconds=result['elapsed_seconds']),indent=2),flush=True)
    if not all(checks.values()): raise SystemExit(1)


if __name__=='__main__':
    main()
