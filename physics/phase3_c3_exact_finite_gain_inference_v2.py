"""Profile the positive quadratic source before optimizing finite gains.

The likelihood, priors and stationarity scale are identical to v1. Only the
optimizer changes. A piecewise exact profile Hessian is used on the current
positive source face, with a descent line search when that face changes.
"""
import time
import numpy as np
from scipy.linalg import cholesky, solve_triangular, cho_solve
from scipy.optimize import nnls
from phase3_c3_exact_finite_gain_inference_v1 import (
    upper_block, endpoint_indices, endpoint_moments, combine_folds, likelihood,
    objective, projected_gradient, lift, endpoint_vector, halo_geometry,
    project_geometry)


def conditional_source(g,D,G,h,P):
    """Solve the strictly convex nonnegative source problem at fixed gain."""
    mult=np.exp(D@g);a=abs(mult)**2
    H=np.einsum('b,bij->ij',a,G,optimize=True)+P
    H=(H+H.T)/2
    b=np.real(np.conj(mult)@h)
    norm=np.sqrt(np.diag(H))
    metric=H/norm[:,None]/norm[None,:]
    L=cholesky(metric,lower=True,check_finite=False)
    target=solve_triangular(L,b/norm,lower=True,check_finite=False)
    z,_=nnls(L.T,target,maxiter=20*len(b))
    theta=z/norm
    return theta,H,mult


def profile_point(g,D,G,h,c,P,gain_sigma,hessian=True):
    theta,H,mult=conditional_source(g,D,G,h,P)
    val,gradient=likelihood(theta,g,D,G,h,c)
    val+=float(theta@P@theta+g@g/gain_sigma**2)
    gradient[:316]+=2*P@theta
    gradient[316:]+=2*g/gain_sigma**2
    result=dict(value=val,theta=theta,gradient=gradient)
    if not hessian:return result
    U,V=D.real,D.imag;a=abs(mult)**2
    Gtheta=np.einsum('bij,j->bi',G,theta,optimize=True)
    q=Gtheta@theta;t=h@theta;bt=np.conj(mult)*t
    gg=4*U.T@((a*q)[:,None]*U)
    gg-=2*U.T@(bt.real[:,None]*U)
    gg-=2*U.T@(bt.imag[:,None]*V)+2*V.T@(bt.imag[:,None]*U)
    gg+=2*V.T@(bt.real[:,None]*V)+2*np.eye(len(g))/gain_sigma**2
    bh=np.conj(mult[:,None])*h
    sg=4*Gtheta.T@(a[:,None]*U)-2*bh.real.T@U-2*bh.imag.T@V
    face=theta>0
    L=cholesky(2*H[np.ix_(face,face)],lower=True,check_finite=False)
    schur=gg-sg[face].T@cho_solve((L,True),sg[face],check_finite=False)
    result.update(profile_hessian=(schur+schur.T)/2,source_hessian=2*H,
        joint_gain_hessian=(gg+gg.T)/2,source_gain_hessian=sg)
    return result


def fit(D,G,h,c,P,initial,gain_sigma=.05,initial_gain=None,maxiter=200):
    """Exact conditional source + damped Newton on the profiled gains.

    No optimizer success flag substitutes for the common joint projected
    gradient. Returning a nonstationary result is an explicit failed fit.
    """
    started=time.monotonic()
    g=np.zeros(D.shape[1]) if initial_gain is None else np.array(initial_gain,copy=True)
    source_diag=2*(np.diagonal(G,axis1=1,axis2=2).sum(axis=0)+np.diag(P))
    q0=np.einsum('i,bij,j->b',initial,G,initial,optimize=True)
    gain_diag=2*(np.sum(q0[:,None]*abs(D)**2,axis=0)+1/gain_sigma**2)
    scale=1/np.sqrt(np.maximum(np.r_[source_diag,gain_diag],1e-30))
    trace=[];calls=0;message='Iteration limit reached';success=False
    for iteration in range(maxiter+1):
        point=profile_point(g,D,G,h,c,P,gain_sigma);calls+=1
        theta=point['theta'];v=np.r_[theta,g]
        pg=projected_gradient(v/scale,point['gradient']*scale)
        maxpg=float(np.max(abs(pg)))
        trace.append(dict(iteration=iteration,objective=point['value'],
            maximum_scaled_projected_gradient=maxpg,positive_coordinates=int(np.count_nonzero(theta))))
        if maxpg<=3e-6:
            message='Common joint projected gradient reached';success=True;break
        if iteration==maxiter:break
        # Prior units keep the gain problem comparable between data volumes.
        grad=point['gradient'][316:]*gain_sigma
        Hess=point['profile_hessian']*gain_sigma**2
        eig,Q=np.linalg.eigh(Hess)
        floor=max(1e-5,float(np.max(abs(eig)))*1e-7)
        direction=-(Q@((Q.T@grad)/np.maximum(eig,floor)))*gain_sigma
        # A trust cap avoids exponential overflow far from the current face.
        ratio=float(np.max(abs(D@direction)))
        if ratio>.5:direction*=.5/ratio
        slope=float(point['gradient'][316:]@direction)
        if not slope<0:
            message='No profiled descent direction';break
        accepted=False
        for trial in range(35):
            alpha=2.**(-trial);candidate=g+alpha*direction
            other=profile_point(candidate,D,G,h,c,P,gain_sigma,hessian=False);calls+=1
            # Absolute roundoff allowance is only for the last Newton step;
            # stationarity remains an independent required check.
            allowance=32*np.finfo(float).eps*max(1.,abs(point['value']))
            if other['value']<=point['value']+1e-4*alpha*slope+allowance:
                g=candidate;accepted=True;break
        trace[-1].update(line_search_trials=trial+1,minimum_profile_eigenvalue=float(eig[0]))
        if not accepted:
            message='Profile line search failed';break
    value=point['value'];theta=point['theta']
    data_Q=likelihood(theta,g,D,G,h,c)[0]
    return dict(source_and_knot=theta,gain=g,scale=scale,optimizer_trace=trace,
        summary=dict(objective=float(value),data_Q=data_Q,
            prior_Q=float(theta@P@theta+g@g/gain_sigma**2),
            maximum_scaled_projected_gradient=maxpg,stationary=bool(maxpg<=1e-4),
            optimizer_success=bool(success),optimizer_message=message,
            iterations=iteration,function_calls=calls,
            source_minimum=float(theta.min()),positive_source_and_knot=int(np.count_nonzero(theta>1e-10)),
            gain_rms=float(np.sqrt(np.mean(g*g))),maximum_gain_coordinate=float(np.max(abs(g))),
            gain_sigma=gain_sigma,is_marginal_evidence=False,
            optimizer='Positive-source variable projection; damped exact-profile Newton',
            optimizer_seconds=time.monotonic()-started))
