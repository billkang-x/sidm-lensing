"""Compact exact raw-row budgets for fixed endpoint predictions."""
import numpy as np

FIT_LABELS=('all','train0','train1')
SCORE_LABELS=('Q30','Q50','endpoint_distance_Q','residual_cross_Q','delta_Q50_minus_30')
FIXED_LABELS=('fixed_source_response_Q','fixed_source_residual_cross_Q')
UV_EDGES=np.array([0.,5e6,10e6,20e6,40e6,80e6,160e6,np.inf])
BIN_SHAPE=(2,4,8,len(UV_EDGES)-1)  # fold, time, IF, uv


def gain_time_blocks(Dgroup,coordinates):
    blocks=np.asarray([c['time_block'] for c in coordinates],int)
    result=np.empty(len(Dgroup),int)
    for i,row in enumerate(Dgroup):
        active=np.unique(blocks[np.flatnonzero(row)])
        if len(active)!=1:raise ValueError('Gain group must have one registered time block')
        result[i]=active[0]
    return result


def bin_ids(fold,time_block,if_index,uvw,frequency):
    radius=np.linalg.norm(uvw[:,:2],axis=1)*frequency
    uv_bin=np.searchsorted(UV_EDGES,radius,side='right')-1
    index=np.ravel_multi_index((fold,time_block,if_index,uv_bin),BIN_SHAPE)
    return index,radius


def accumulate(y,w,mu,fixed_mu50,index,raw_weight):
    """mu has [row, fit (all/train0/train1), endpoint (30/50)]."""
    if mu.shape!=(len(y),3,2):raise ValueError('All three fixed fitted pairs required')
    n=int(np.prod(BIN_SHAPE));binc=lambda values:np.bincount(index,weights=values,minlength=n)
    scores=np.empty((3,5,n))
    for k in range(3):
        r=mu[:,k,0]-y;delta=mu[:,k,1]-mu[:,k,0]
        q30=w*abs(r)**2;q50=w*abs(mu[:,k,1]-y)**2
        distance=w*abs(delta)**2;cross=2*w*np.real(np.conj(r)*delta)
        for j,values in enumerate((q30,q50,distance,cross,distance+cross)):scores[k,j]=binc(values)
    response=fixed_mu50-mu[:,0,0]
    fixed=np.vstack([binc(w*abs(response)**2),binc(2*w*np.real(np.conj(mu[:,0,0]-y)*response))])
    return dict(scores=scores,fixed=fixed,counts=np.bincount(index,minlength=n),
        weight_sum=binc(raw_weight),data_c=binc(w*abs(y)**2))


def summarize(arrays):
    scores=arrays['scores'];fixed=arrays['fixed'];counts=arrays['counts']
    totals=scores.sum(axis=-1)
    raw=totals[:,1]-totals[:,0];stable=totals[:,4]
    result=dict(paired_rows=int(counts.sum()),
        all_fit_data_Q30=float(totals[0,0]),all_fit_data_Q50=float(totals[0,1]),
        all_fit_delta_data_Q50_minus_30=float(stable[0]),
        fixed_source_response_Q=float(fixed[0].sum()),
        fixed_source_residual_cross_Q=float(fixed[1].sum()),
        score_identity_max_absolute_error=float(np.max(abs(raw-stable))),
        data_Q_by_fit={label:totals[k,:2].tolist() for k,label in enumerate(FIT_LABELS)},
        data_Q_by_fit_and_fold={label:scores[k,:2].reshape((2,)+BIN_SHAPE).sum(axis=(2,3,4)).T.tolist()
            for k,label in enumerate(FIT_LABELS)},
        fold_rows=counts.reshape(BIN_SHAPE).sum(axis=(1,2,3)).tolist(),
        held_out_delta_Q_by_training_fold=[float(scores[k+1,4].reshape(BIN_SHAPE)[1-k].sum()) for k in (0,1)])
    result['summed_held_out_delta_Q50_minus_30']=sum(result['held_out_delta_Q_by_training_fold'])
    return result


def compare_reference(arrays,reference):
    """Independent raw-row sums must recover the Hermitian-moment fits."""
    summary=summarize(arrays);checks={};errors={}
    for record in reference['records']:
        label=record['fit'];mi=(record['mass_gev']-30)//20
        actual=np.asarray(summary['data_Q_by_fit_and_fold'][label])[:,mi]
        target=np.asarray(record['data_Q_by_fold'])
        err=float(np.max(abs(actual-target)))
        key=label+'_m'+str(record['mass_gev'])+'_fold_Q'
        errors[key]=err;checks[key]=bool(np.all(abs(actual-target)<1e-6+1e-10*abs(target)))
    budget=reference['response_budget']
    for name,target in [('fixed_source_response_Q',budget['raw_response_Q_at_30']),
        ('fixed_source_residual_cross_Q',budget['residual_cross_Q_at_30']),
        ('all_fit_delta_data_Q50_minus_30',budget['reoptimized_delta_data_Q_50_minus_30']),
        ('summed_held_out_delta_Q50_minus_30',reference['summed_delta_held_out_data_Q_50_minus_30'])]:
        errors[name]=abs(summary[name]-target)
        checks[name]=bool(errors[name]<1e-5+1e-9*abs(target))
    checks['paired_rows']=summary['paired_rows']==reference['paired_rows']
    checks['fold_rows']=summary['fold_rows']==reference['fold_rows']
    return checks,errors
