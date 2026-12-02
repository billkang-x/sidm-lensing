"""Conditional forward fits to restored ALMA spectral-window maps of PJ011646."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
from scipy.special import hyp2f1
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM
from profile_test import PROFILES

HERE=Path(__file__).resolve().parent
PIX=.019
CEN=(775.48,737.22)
CAND=(850.39,798.50)
# Coordinates of published northern candidate from Fig. 4 contour registration.
xx,yy=np.meshgrid(np.arange(567,982,2),np.arange(529,944,2))
X=(xx-CEN[0])*PIX
Y=(yy-CEN[1])*PIX
rad=np.hypot(X,Y)
sel=(rad>1.35)&(rad<3.30)&(xx%6==3)&(yy%6==1)
iy,ix=np.where(sel)
rsub=np.hypot(xx[sel]-CAND[0],yy[sel]-CAND[1])*PIX
freqs=[]; images=[]; beams=[]

def read_maps():
    for spw in [5,7,9,11]:
        with fits.open(HERE/'data'/f'pj_spw{spw}.fits') as hd:
            h=hd[0].header; data=hd[0].data.squeeze()
            assert abs(h['CDELT2']*3600-PIX)<1e-6 and h['CRPIX1']==769
            freqs.append(h['CRVAL3']/1e9)
            # mJy per square arcsecond, with the same reference-frequency scaling.
            area=np.pi/(4*np.log(2))*h['BMAJ']*h['BMIN']*3600**2
            images.append(np.array(data[yy[sel],xx[sel]],float)*1000/area)
            phi=np.radians(h['BPA'])
            pri=np.array([-np.sin(phi),np.cos(phi)])
            sec=np.array([np.cos(phi),np.sin(phi)])
            sigma=np.array([h['BMAJ'],h['BMIN']])*3600/2.35482
            dx,dy=np.meshgrid(np.arange(-6,7),np.arange(-6,7))
            dr=2*PIX*np.stack([dx.ravel(),dy.ravel()],axis=1)
            k=np.exp(-.5*((dr@pri/sigma[0])**2+(dr@sec/sigma[1])**2))
            k/=k.sum(); valid=k>1e-5; k=k[valid]; k/=k.sum()
            cols=(iy[:,None]+dy.ravel()[valid])*xx.shape[1]+ix[:,None]+dx.ravel()[valid]
            rows=np.broadcast_to(np.arange(len(iy))[:,None],cols.shape)
            beams.append(sparse.csr_matrix((np.tile(k,len(iy)),(rows.ravel(),cols.ravel())),shape=(len(iy),xx.size)))

def ray_host(h,c,b,variant):
    e1,e2,t,g1,g2 = ((-.176,.162,.627,.065,-.096) if variant=='fiducial' else (-.207,.171,.626,.070,-.118))
    e=np.hypot(e1,e2);q=(1-e)/(1+e)
    phi=.5*np.arctan2(e1,e2)
    z=(X-h+1j*(Y-c))*np.exp(-1j*phi)
    w=q*z.real+1j*z.imag
    rr=np.maximum(abs(w),1e-8)
    phase=w/rr
    # Area-preserving circularised Einstein radius b (Tessore & Metcalf 2015).
    ba=b*np.sqrt(q)
    alph=2*ba/(1+q)*(ba/rr)**(t-1)*phase*hyp2f1(1,t/2,2-t/2,-(1-q)/(1+q)*phase**2)*np.exp(1j*phi)
    return (X+1j*Y-alph-(g1+1j*g2)*np.conj((X-h)+1j*(Y-c))).ravel()

def deflections():
    row=json.loads((HERE/'results.json').read_text())['systems']['PJ']
    cos=FlatLambdaCDM(67.8,.308)
    dl=cos.angular_diameter_distance(.555).value*1e3
    ratio=cos.angular_diameter_distance_z1z2(.555,2.125).value/cos.angular_diameter_distance(2.125).value
    v=((xx-CAND[0])+1j*(yy-CAND[1])).ravel()*PIX
    ang=np.maximum(abs(v),1e-12)
    r=dl*ang/206264.806
    profiles={'smooth':np.zeros_like(v)}
    for name,p in PROFILES.items():
        scale=row['models'][name]['scale_kpc']['marker']
        m=row['mass']*p(r/scale)[0]/p(np.asarray(row['pivot_kpc']/scale))[0]
        profiles[name]=4*4.30091727e-6/299792.458**2*ratio*m/r*206264.806*v/ang
    return profiles

def design(source,n):
    # Bilinear interpolation on a zero-padded source, knots in arcsec.
    z=(source+1.65*(1+1j))*(n-1)/3.30
    i=np.floor(z.real).astype(int);j=np.floor(z.imag).astype(int)
    ok=(i>=0)&(j>=0)&(i<n-1)&(j<n-1)
    u=z.real[ok]-i[ok];v=z.imag[ok]-j[ok]
    cols=n*j[ok]+i[ok]
    return sparse.csr_matrix((np.r_[(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],
        (np.tile(np.flatnonzero(ok),4),np.r_[cols,cols+1,cols+n,cols+n+1])),shape=(len(z),n*n))

def regularizer(n):
    d=sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n))
    g=sparse.vstack([sparse.kron(d,sparse.eye(n)),sparse.kron(sparse.eye(n),d)]).tocsr()
    return .18*(g.T@g)+.015*sparse.eye(n*n)

def solve(lensing,n,train,maps,pen):
    a=[beams[j]@lensing for j in range(4)]
    h=pen.copy();rhs=np.zeros(n*n)
    for j in train:
        h=h+a[j].T@a[j];rhs+=a[j].T@maps[j]
    s=spsolve(h.tocsc(),rhs)
    loss=[np.asarray((mat@s-d)**2) for mat,d in zip(a,maps)]
    return loss, sum(sum(loss[j]) for j in train)+s@(pen@s)

def main():
    read_maps(); halos=deflections(); output=[]
    f=np.array(freqs)
    for fold,train in enumerate(((0,2),(1,3))):
        test=[j for j in range(4) if j not in train]
        maps=np.asarray(images)/(f[:,None]/f.mean())**3
        for variant in ('fiducial','alternate'):
            b=2.215 if variant=='fiducial' else 2.225
            for n in (25,39):
                pen=regularizer(n)
                for offset in [(0.,0.),(.10,0.),(-.10,0.),(0.,.10),(0.,-.10)]:
                    for name,alpha in halos.items():
                        # HST F160W light centroid registered to Band 7 through Fig. 1.
                        centre=(np.array([745.33,752.69])-CEN)*PIX+np.array(offset)
                        lens=design(ray_host(*centre,b,variant)-alpha,n)
                        loss,_=solve(lens,n,train,maps,pen)
                        score=np.mean([loss[j] for j in test],axis=0)
                        output.append(dict(fold=fold,macro=variant,grid=n,profile=name,
                            macro_fit=centre.tolist(),centre_offset=list(offset),
                            heldout_mse=float(score.mean()),nearby_mse=float(score[rsub<.55].mean())))
                print(fold,variant,n,flush=True)
    (HERE/'pj_image_results.json').write_text(json.dumps(dict(frequencies_GHz=f.tolist(),pixel_samples=len(iy),
          near_samples=int(sum(rsub<.55)),rows=output),indent=2))
if __name__=='__main__':main()

