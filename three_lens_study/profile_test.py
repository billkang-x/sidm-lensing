"""Mass- and finite-window-slope-matched circular profiles, all radii in kpc."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator
from matplotlib.path import Path as Polygon

ROOT = Path(__file__).resolve().parent
PIVOT = {'PJ':1.92,'J0946':.63,'B1938':.09}
WINDOW = np.geomspace(.75,1.25,401)
LOGR = np.log(WINDOW)
WEIGHTS = (LOGR-LOGR.mean())/np.sum((LOGR-LOGR.mean())**2)

def nfw(x):
    x=np.asarray(x,dtype=float)
    t=x*x-1
    f=np.empty_like(x)
    mid=abs(t)<.001
    f[mid]=1-t[mid]/3+t[mid]**2/5-t[mid]**3/7+t[mid]**4/9
    hi=t>=.001
    f[hi]=np.arctan(np.sqrt(t[hi]))/np.sqrt(t[hi])
    lo=t<=-.001
    f[lo]=np.arctanh(np.sqrt(-t[lo]))/np.sqrt(-t[lo])
    mass=np.log(x/2)+f
    sigma=np.empty_like(x)
    sigma[mid]=1/3-t[mid]/5+t[mid]**2/7-t[mid]**3/9
    sigma[~mid]=(1-f[~mid])/t[~mid]
    return mass,sigma

def plummer(x):
    return x**2/(1+x**2), (1+x**2)**-2

PROFILES={'NFW':nfw,'Plummer':plummer}

def effective_index(profile,x,frac=0,window=WINDOW):
    mass=frac+(1-frac)*profile(window*x)[0]/profile(np.asarray(x))[0]
    return np.polyfit(np.log(window),np.log(mass),1)[0]-2

def inverse(profile, frac=0):
    xx=np.geomspace(.016,4000,3600)
    m=profile(xx[:,None]*WINDOW)[0]/profile(xx)[0][:,None]
    values=np.log(frac+(1-frac)*m)@WEIGHTS-2
    return PchipInterpolator(values[::-1],np.log(xx[::-1]),extrapolate=False)

def transform(name, coords, radius, frac=0):
    slopes, logs=np.asarray(coords).T
    m=10.**logs
    if name=='power law':
        ratio=2**(2+slopes)
        return np.column_stack([np.full_like(m,np.nan),ratio,m*(1/radius)**(2+slopes),slopes])
    p=PROFILES[name]
    x=np.exp(inverse(p,frac)(slopes))
    assert np.all(np.isfinite(x))
    mp=p(x)[0]
    def ratio(u):
        return frac+(1-frac)*p(x*u)[0]/mp
    # Average the logarithmic derivative uniformly in log R on [0.75,1.25] kpc.
    loc=(np.log(p(x*1.25/radius)[1])-np.log(p(x*.75/radius)[1]))/np.log(1.25/.75)
    return np.column_stack([radius/x,ratio(2.),m*ratio(1/radius),loc])

def main():
    raw=json.loads((ROOT/'data/contours.json').read_text())['systems']
    by_system={}
    for name,rp in PIVOT.items():
        if name=='B1938':
            mid=[-1.330,np.log10(1.182e6)]
            # Marginal +/-1.96 sigma rectangle is a sensitivity set. No joint density is assumed.
            lo,hi=mid[0]+np.array([-1,1])*1.96*.032
            lower,upper=np.log10(1.182e6+np.array([-1,1])*1.96*33000)
            coords=np.array([[lo,lower],[lo,upper],[hi,upper],[hi,lower]])
        else:
            mid=raw[name]['marker'];coords=np.array(raw[name]['95'])
        record={'pivot_kpc':rp,'gamma':mid[0],'mass':10**mid[1],'slope_extent':[min(coords[:,0]),max(coords[:,0])],'models':{}}
        for family in ('power law','NFW','Plummer'):
            vals=transform(family,coords,rp)
            marker=transform(family,[mid],rp)[0]
            out={}
            for j,k in enumerate(['scale_kpc','M2Rp_over_MRp','M1kpc','local_slope1kpc']):
                if np.isfinite(marker[j]):
                    out[k]={'marker':marker[j],'boundary_extent':[min(vals[:,j]),max(vals[:,j])]}
            record['models'][family]=out
        by_system[name]=record
    # Direct root-finding, mass normalisation and analytic checks of slope and inverse.
    for name,row in by_system.items():
        for family,p in PROFILES.items():
            scale=row['models'][family]['scale_kpc']['marker'];x=row['pivot_kpc']/scale
            assert abs(effective_index(p,x)-row['gamma'])<1e-8
            assert abs(brentq(lambda xx:effective_index(p,xx)-row['gamma'],.03,200)/x-1)<2e-8
    j=by_system['J0946']; coords=raw['J0946']['95']; poly=Polygon(coords)
    # Search the enclosed 95% domain, including its boundary, for a common mass and local-slope solution.
    axis=np.linspace(np.min(coords,axis=0),np.max(coords,axis=0),251)
    s,m=np.meshgrid(axis[:,0],axis[:,1]); plane=np.column_stack([s.ravel(),m.ravel()])
    samples=np.vstack([coords,plane[poly.contains_points(plane)]])
    checks={}
    for family in ('power law','NFW','Plummer'):
        vals=transform(family,samples,.63)
        match=(vals[:,2]>=2.2e9)&(vals[:,2]<=3.4e9)&(vals[:,3]<-1.75)
        checks[family]={'overlap':bool(match.any())}
        if match.any():
            valid=samples[match]; i=np.argmin(((valid[:,0]-j['gamma'])/.3)**2+((valid[:,1]-np.log10(j['mass']))/.1)**2)
            checks[family]['example_Gamma_log10M']=valid[i].tolist()
    sensitivity={}
    for f in (0,.1,.2,.3):
        v=transform('NFW',[[j['gamma'],np.log10(j['mass'])]],.63,f)[0]
        sensitivity[str(f)]=dict(zip(['scale_kpc','M2Rp_over_MRp','M1kpc','local_slope1kpc'],v))
    out={'systems':by_system,'J0946_same_data_consistency':checks,'J0946_compact_fraction_at_pivot':sensitivity}
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for n,v in by_system.items():
        print(n,v['slope_extent'],[(k,round(r['M2Rp_over_MRp']['marker'],3),round(r['M1kpc']['marker']/1e9,3),round(r['local_slope1kpc']['marker'],3)) for k,r in v['models'].items()])
    print(checks,sensitivity)
if __name__=='__main__':main()

