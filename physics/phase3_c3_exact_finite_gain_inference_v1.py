"""Portable endpoint MAP and halo-score geometry from Hermitian moments.

MAP objectives are conditional diagnostics, never marginal evidence. The
data-space chord is not a physical interpolation of microscopic parameters.
"""
import numpy as np
from scipy.optimize import minimize


def upper_block(upper,left,right,p=684):
    left=np.asarray(left);right=np.asarray(right)
    lo=np.minimum(left[:,None],right[None,:]);hi=np.maximum(left[:,None],right[None,:])
    index=lo*p-lo*(lo+1)//2+hi
    value=upper[...,index]
    return np.where(left[:,None]>right[None,:],value.conj(),value)


def endpoint_indices(state):
    if state not in range(27):raise ValueError('Unregistered knot state')
    return np.r_[np.arange(315),630+state],np.r_[np.arange(315,630),657+state]


def endpoint_moments(upper,h,c,mass_gev,state,batch=8):
    if mass_gev not in (30,50):raise ValueError('Endpoint only')
    base,diff=endpoint_indices(state);eta=int(mass_gev==50)
    G=np.empty((len(h),316,316),float)
    for start in range(0,len(h),batch):
        stop=min(start+batch,len(h));u=upper[start:stop]
        H=upper_block(u,base,base)
        if eta:
            mixed=upper_block(u,base,diff)
            H+=mixed+mixed.swapaxes(-1,-2).conj()+upper_block(u,diff,diff)
        G[start:stop]=H.real
    return G,h[:,base]+eta*h[:,diff],np.asarray(c)


def combine_folds(G,h,c,Dgroup,fold=None):
    n=len(Dgroup);assert len(c)==2*n
    if fold is None:
        return G.reshape(n,2,316,316).sum(axis=1),h.reshape(n,2,316).sum(axis=1),c.reshape(n,2).sum(axis=1),Dgroup
    if fold not in (0,1):raise ValueError('Unknown fold')
    return G[fold::2],h[fold::2],c[fold::2],Dgroup


def likelihood(theta,g,D,G,h,c):
    mult=np.exp(D@g)
    Gtheta=np.einsum('bij,j->bi',G,theta,optimize=True)
    q=Gtheta@theta;t=h@theta;weight=abs(mult)**2
    value=float(np.sum(weight*q-2*np.real(np.conj(mult)*t)+c))
    gs=2*np.sum(weight[:,None]*Gtheta-np.real(np.conj(mult[:,None])*h),axis=0)
    gg=2*np.real(D.conj().T@(weight*q-np.conj(mult)*t))
    return value,np.r_[gs,gg]


def objective(x,D,G,h,c,P,gain_sigma,scale):
    v=x*scale;theta=v[:316];g=v[316:]
    value,gradient=likelihood(theta,g,D,G,h,c)
    value+=float(theta@P@theta+g@g/gain_sigma**2)
    gradient[:316]+=2*P@theta;gradient[316:]+=2*g/gain_sigma**2
    return value,gradient*scale


def projected_gradient(x,gradient,tolerance=1e-10):
    result=gradient.copy()
    at_bound=(x[:316]<=tolerance)&(result[:316]>0)
    result[:316][at_bound]=0
    return result


def fit(D,G,h,c,P,initial,gain_sigma=.05,initial_gain=None,maxiter=6000):
    g0=np.zeros(D.shape[1]) if initial_gain is None else np.asarray(initial_gain)
    source_diag=2*(np.diagonal(G,axis1=1,axis2=2).sum(axis=0)+np.diag(P))
    intrinsic_Q=np.einsum('i,bij,j->b',initial,G,initial,optimize=True)
    gain_diag=2*(np.sum(intrinsic_Q[:,None]*abs(D)**2,axis=0)+1/gain_sigma**2)
    scale=1/np.sqrt(np.maximum(np.r_[source_diag,gain_diag],1e-30))
    x0=np.r_[initial,g0]/scale
    options=dict(maxiter=maxiter,maxfun=maxiter*2,maxls=40,ftol=1e-15,gtol=1e-6,maxcor=30)
    ans=minimize(objective,x0,args=(D,G,h,c,P,gain_sigma,scale),jac=True,
        bounds=[(0.,None)]*316+[(None,None)]*D.shape[1],method='L-BFGS-B',options=options)
    v=ans.x*scale;theta,g=v[:316],v[316:]
    data_Q,gradient=likelihood(theta,g,D,G,h,c)
    value,gradient_scaled=objective(ans.x,D,G,h,c,P,gain_sigma,scale)
    pg=projected_gradient(ans.x,gradient_scaled)
    return dict(source_and_knot=theta,gain=g,scale=scale,
        summary=dict(objective=float(value),data_Q=data_Q,prior_Q=float(theta@P@theta+g@g/gain_sigma**2),
            maximum_scaled_projected_gradient=float(np.max(abs(pg))),
            stationary=bool(np.max(abs(pg))<=1e-4),optimizer_success=bool(ans.success),
            optimizer_message=str(ans.message),iterations=int(ans.nit),function_calls=int(ans.nfev),
            source_minimum=float(theta.min()),positive_source_and_knot=int(np.count_nonzero(theta>1e-10)),
            gain_rms=float(np.sqrt(np.mean(g*g))),maximum_gain_coordinate=float(np.max(abs(g))),
            gain_sigma=gain_sigma,is_marginal_evidence=False))


def lift(theta,mass_gev,state):
    base,diff=endpoint_indices(state);v=np.zeros(684);v[base]=theta
    if mass_gev==50:v[diff]=theta
    return v


def endpoint_vector(value,mass_gev,state):
    base,diff=endpoint_indices(state)
    return value[...,base]+int(mass_gev==50)*value[...,diff]


def halo_geometry(upper,h,c,Dcell,theta,g,mass_gev,state,batch=8):
    """Raw chord norms and complete real Jacobian metric without visibilities."""
    v=lift(theta,mass_gev,state);delta=lift(theta,50,state)-lift(theta,30,state)
    tri=np.triu_indices(684);Hsum=np.zeros((684,684),complex)
    sg=np.zeros((316,len(g)),float);gg=np.zeros((len(g),len(g)),float)
    source_d=np.zeros(316);gain_d=np.zeros(len(g));source_r=np.zeros(316);gain_r=np.zeros(len(g))
    rawI=0.;rawcross=0.;residQ=0.
    for start in range(0,len(h),batch):
        stop=min(start+batch,len(h));u=upper[start:stop]
        H=np.zeros((stop-start,684,684),complex)
        H[:,tri[0],tri[1]]=u;H[:,tri[1],tri[0]]=u.conj()
        hs=h[start:stop];D=Dcell[start:stop];mult=np.exp(D@g);weight=abs(mult)**2
        Hv=np.einsum('bij,j->bi',H,v,optimize=True)
        Hd=np.einsum('bij,j->bi',H,delta,optimize=True)
        q=np.real(Hv@v);t=hs@v;vd=Hd@v;hd=hs@delta
        Hsum+=np.einsum('b,bij->ij',weight,H,optimize=True)
        ev=endpoint_vector(Hv,mass_gev,state);ed=endpoint_vector(Hd,mass_gev,state)
        eh=endpoint_vector(hs,mass_gev,state)
        sg+=np.real(np.einsum('b,bi,bj->ij',weight,ev,D,optimize=True))
        gg+=np.real(D.conj().T@((weight*q)[:,None]*D))
        source_d+=np.real(np.sum(weight[:,None]*ed,axis=0))
        gain_d+=np.real(D.conj().T@(weight*vd))
        source_r+=np.sum(weight[:,None]*ev.real-np.real(np.conj(mult[:,None])*eh),axis=0)
        gain_r+=np.real(D.conj().T@(weight*q-np.conj(mult)*t))
        rawI+=float(np.real(np.sum(weight*(Hd@delta))))
        rawcross+=float(2*np.real(np.sum(weight*vd-np.conj(mult)*hd)))
        residQ+=float(np.sum(weight*q-2*np.real(np.conj(mult)*t)+c[start:stop]))
    base,diff=endpoint_indices(state);eta=int(mass_gev==50)
    ss=Hsum[np.ix_(base,base)].copy()
    if eta:
        mixed=Hsum[np.ix_(base,diff)]
        ss+=mixed+mixed.conj().T+Hsum[np.ix_(diff,diff)]
    F=np.block([[ss.real,sg],[sg.T,gg]])
    return dict(fisher=(F+F.T)/2,nuisance_dot_response=np.r_[source_d,gain_d],
        nuisance_dot_residual=np.r_[source_r,gain_r],raw_response_Q=rawI,
        residual_cross_Q=rawcross,residual_Q=residQ)


def project_geometry(geometry,theta,eigen_cutoffs=(1e-8,1e-10,1e-12)):
    """Gram cutoffs correspond to squared normalized-Jacobian SVD cutoffs."""
    F=geometry['fisher'];b=geometry['nuisance_dot_response'];a=geometry['nuisance_dot_residual']
    masks=dict(positive_active_face_gain=np.r_[theta>1e-10,np.ones(len(F)-len(theta),bool)],
        full_signed_source_gain=np.ones(len(F),bool))
    records=[]
    for label,mask in masks.items():
        sub=F[np.ix_(mask,mask)];scale=np.sqrt(np.maximum(np.diag(sub),1e-300))
        metric=sub/scale[:,None]/scale[None,:]
        eigen,U=np.linalg.eigh((metric+metric.T)/2)
        bb=(U.T@(b[mask]/scale));aa=(U.T@(a[mask]/scale))
        for cutoff in eigen_cutoffs:
            keep=eigen>eigen[-1]*cutoff;ll=eigen[keep]
            I=geometry['raw_response_Q']-np.sum(bb[keep]**2/ll)
            S=-geometry['residual_cross_Q']/2+np.sum(aa[keep]*bb[keep]/ll)
            Q=geometry['residual_Q']-np.sum(aa[keep]**2/ll)
            records.append(dict(projection=label,normalized_gram_eigen_cutoff=cutoff,
                equivalent_jacobian_singular_cutoff=float(np.sqrt(cutoff)),nuisance_rank=int(keep.sum()),
                retained_response_Q=float(I),retained_response_fraction=float(I/geometry['raw_response_Q']),
                negative_residual_response_score=float(S),projected_residual_Q=float(Q),
                affine_chord_optimum=float(S/I),
                minimum_normalized_gram_eigenvalue=float(eigen[0])))
    return records
