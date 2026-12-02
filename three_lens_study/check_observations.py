from pathlib import Path
import json
import re
import numpy as np
from scipy.optimize import brentq
from profile_test import nfw,transform
HERE=Path(__file__).resolve().parent

def j0946_release():
    folder=HERE/'data/j0946_release'
    records={}
    for urls in sorted(folder.glob('*_urls.json')):
        family=urls.name.split('_urls')[0]
        def summary(stage):
            text=(folder/f'{family}_{stage}_model.results').read_text()
            return [float(re.search(key+r'\s+(-?[\d.]+)',text)[1]) for key in ('Bayesian Evidence','Maximum Log Likelihood')]
        baseline,peak=summary(1),summary(3)
        grid=np.loadtxt(folder/f'{family}_2_results.csv',delimiter=',',skiprows=1)
        assert len(grid)==25
        best=grid[np.argmax(grid[:,3])]
        records[family]={'delta_log_evidence':peak[0]-baseline[0],'delta_max_loglikelihood':peak[1]-baseline[1],
                         'grid_max_minus_median':best[3]-np.median(grid[:,3]),'grid_best_lower_yx_arcsec':best[1:3].tolist()}
    assert len(records)>=4
    return records

def nfw_halo(coords,rp,z):
    # rho_c(z) in solar masses kpc^-3, H0=67.8, Omega_m=0.308; isolated spherical equivalent.
    rc=3*(.0678**2)*(.308*(1+z)**3+.692)/(8*np.pi*4.30091727e-6)
    coords=np.array(coords); rs=transform('NFW',coords,rp)[:,0]
    rho=10.**coords[:,1]/(4*np.pi*rs**3*nfw(rp/rs)[0])
    c=np.array([brentq(lambda x:200/3*rc*x**3/(np.log1p(x)-x/(1+x))-r,1,1e5) for r in rho])
    return c,4*np.pi/3*200*rc*(c*rs)**3

def main():
    models=json.loads((HERE/'results.json').read_text())['systems']
    contours=json.loads((HERE/'data/contours.json').read_text())['systems']
    halos={}
    for k,z in [('PJ',.555),('J0946',.222),('B1938',.881)]:
        r=models[k]; marker=[r['gamma'],np.log10(r['mass'])]
        if k in contours:domain=contours[k]['95']
        else:domain=[[s,np.log10(r['mass']+d*1.96*33000)] for s in r['slope_extent'] for d in [-1,1]]
        c,m=nfw_halo([marker]+domain,r['pivot_kpc'],z)
        halos[k]={'c200':float(c[0]),'c_boundary_extent':c[1:].min().item(), 'c_boundary_max':c[1:].max().item(),'M200_solar':float(m[0])}
    pj=json.loads((HERE/'pj_image_results.json').read_text()); fold={}
    for v in pj['rows']:
        fold.setdefault((v['fold'],v['macro'],v['grid'],tuple(v['centre_offset'])),{})[v['profile']]=v
    spread={}
    for region in ['heldout_mse','nearby_mse']:
        spread[region]=[round(100*(fs['Plummer'][region]/fs['NFW'][region]-1),4) for key,fs in fold.items() if key[-1]==(0.,0.)]
        changes=[100*(fs['Plummer'][region]/fs['NFW'][region]-1) for key,fs in fold.items() if key[-1]!=(0.,0.)]
        spread[region+'_shifted_range']=[min(changes),max(changes)]
        spread[region+'_shifted_favour_Plummer']=sum(x<0 for x in changes)
        spread[region+'_smooth_control_range']=[min(100*(fs['NFW'][region]/fs['smooth'][region]-1) for key,fs in fold.items() if key[-1]==(0.,0.)),max(100*(fs['NFW'][region]/fs['smooth'][region]-1) for key,fs in fold.items() if key[-1]==(0.,0.))]
    results={'J0946_released_searches':j0946_release(),'NFW_equivalent':halos,'PJ_percent_Plummer_minus_NFW':spread,
             'PJ_macro_centre':'fixed at registered HST light centroid'}
    print(json.dumps(results,indent=2));(HERE/'system_checks.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()

