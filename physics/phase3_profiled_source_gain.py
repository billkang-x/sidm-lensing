"""Conditional source profiling, uniform-channel response and gain graph.

Frequency-independent antenna phases commute exactly with the spectral
average. This restricted nuisance model does not stand in for frequency-
dependent delays, time-variable gains, amplitude calibration or astrometry.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import nnls


def uniform_channel_response(delay, centre_hz, spacing_hz=250000., count=32):
    """Exact arithmetic mean of equally spaced channel-centre phasors."""
    delay=np.asarray(delay,float)
    centre=np.asarray(centre_hz,float)
    if (not np.isfinite(delay).all() or not np.isfinite(centre).all()
            or np.any(centre <= 0) or spacing_hz <= 0 or count < 1):
        raise ValueError('Finite delays and physical channel grid required')
    z=delay*spacing_hz
    denominator=np.sinc(z)
    factor=np.divide(np.sinc(count*z),denominator,
        out=np.zeros_like(z),where=np.abs(denominator)>1e-8)
    singular=np.abs(denominator)<=1e-8
    if np.any(singular):
        offsets=np.arange(count)-(count-1)/2
        factor[singular]=np.exp(-2j*np.pi*z[singular,None]*offsets).mean(axis=1).real
    return np.exp(-2j*np.pi*delay*centre)*factor


def source_interpolation(beta,centre,shape,pixel,area):
    """Zero boundary ring around free source pixels gives continuous support.

    `shape` counts free interior pixels. Boundary brightness is zero one
    pixel outside their centres. Source values are surface brightness.
    """
    beta=np.asarray(beta,float); centre=np.asarray(centre,float)
    ny,nx=shape
    if (beta.ndim!=2 or beta.shape[1]!=2 or pixel<=0 or area<=0
            or min(shape)<2 or not np.isfinite(beta).all()):
        raise ValueError('Finite source coordinates and positive grid required')
    x=(beta[:,0]-centre[0])/pixel+(nx+1)/2
    y=(beta[:,1]-centre[1])/pixel+(ny+1)/2
    ix=np.floor(x).astype(int); iy=np.floor(y).astype(int)
    keep=np.flatnonzero((ix>=0)&(ix<nx+1)&(iy>=0)&(iy<ny+1))
    fx=x[keep]-ix[keep]; fy=y[keep]-iy[keep]
    cx=np.column_stack([ix[keep],ix[keep]+1,ix[keep],ix[keep]+1])
    cy=np.column_stack([iy[keep],iy[keep],iy[keep]+1,iy[keep]+1])
    coefficients=np.column_stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy])
    dx=np.column_stack([-(1-fy),1-fy,-fy,fy])/pixel
    dy=np.column_stack([-(1-fx),-fx,1-fx,fx])/pixel
    active=(cx>=1)&(cx<=nx)&(cy>=1)&(cy<=ny)
    rows=np.broadcast_to(np.arange(len(keep))[:,None],cx.shape)[active]
    columns=((cy-1)*nx+cx-1)[active]
    matrices=[sparse.csr_matrix((values[active],(rows,columns)),
        shape=(len(keep),ny*nx)) for values in (area*coefficients,dx,dy)]
    return keep,*matrices


def phase_gain_graph(antenna_a,antenna_b,early):
    """Fix one phase per *training* component; identify supported test edges."""
    a=np.asarray(antenna_a,int); b=np.asarray(antenna_b,int); early=np.asarray(early,bool)
    if a.shape!=b.shape or early.shape!=a.shape or np.any(a==b):
        raise ValueError('Distinct antennas and matching row masks required')
    stations=sorted(set(a[early])|set(b[early]))
    parent={int(s):int(s) for s in stations}
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]; k=parent[k]
        return k
    for i,j in zip(a[early],b[early]):
        i,j=find(int(i)),find(int(j))
        parent[max(i,j)]=min(i,j)
    components={}
    for station in stations:
        components.setdefault(find(int(station)),[]).append(int(station))
    groups=sorted(components.values())
    reference=[min(group) for group in groups]
    free=[int(s) for s in stations if s not in reference]
    mapping={station:groupid for groupid,group in enumerate(groups) for station in group}
    B=np.zeros((len(a),len(free)))
    for k,station in enumerate(free):
        B[:,k]=(a==station).astype(float)-(b==station).astype(float)
    supported=np.array([int(i) in mapping and int(j) in mapping
        and mapping.get(int(i))==mapping.get(int(j)) for i,j in zip(a,b)])
    return B,supported,dict(training_components=groups,reference_antennas=reference,
        fitted_antennas=free,unseen_antennas=sorted(map(int,(set(a)|set(b))-set(stations))),
        phase_dimension=len(free),training_design_rank=int(np.linalg.matrix_rank(B[early])))


def profile_source(matrix,phase_design,phases,observed,root_weight,early,root,lam):
    """Profile a nonnegative source at fixed nonlinear lens/gain parameters."""
    gain=np.exp(1j*(phase_design@phases))
    effective=gain[:,None]*matrix
    weighted=effective[early]*root_weight[early,None]
    data=observed[early]*root_weight[early]
    A=np.vstack([weighted.real,weighted.imag,np.sqrt(lam)*root])
    target=np.r_[data.real,data.imag,np.zeros(root.shape[0])]
    source,_=nnls(A,target,maxiter=30*A.shape[1])
    pred=effective@source
    residual=np.zeros_like(pred)
    residual[early]=(pred[early]-observed[early])*root_weight[early]
    regularization=lam*np.sum((root@source)**2)
    objective=float(np.sum(np.abs(residual)**2)+regularization)
    source_gradient=A.T@(A@source-target)
    scale=max(float(np.max(np.abs(A.T@target))),1e-30)
    positive=source>max(float(source.max()),1e-30)*1e-7
    kkt=max(float(np.max(np.maximum(-source_gradient,0))),
        float(np.max(np.abs(source_gradient[positive]),initial=0)))/scale
    phase_gradient=2*phase_design.T@np.real(np.conj(residual)*1j*pred*root_weight)
    return dict(source=source,prediction=pred,gain=gain,residual=residual,
        objective=objective,regularization=float(regularization),
        phase_gradient=phase_gradient,kkt=float(kkt))
