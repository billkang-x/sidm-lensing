"""Make the two main figures from machine-readable outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from profile_test import PROFILES
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'manuscript/figures'
COL=['#33649a','#ad4e28','#297969']
def read(name):return json.loads((HERE/name).read_text())
systems=read('results.json')['systems']; contours=read('data/contours.json')['systems']
end=read('b1938_endpoints.json')['B1938_endpoints']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(7.05,2.45),layout='constrained')
titles=['PJ011646','SDSS J0946+1006','JVAS B1938+666 V']
for ax,(k,r),title,c in zip(axs,systems.items(),titles,COL):
    ax.set_title(title,fontsize=10)
    ax.set_xlabel(r'Finite-window slope $\Gamma_{\rm 2D}$')
    unit=1e6 if k=='B1938' else 1e9
    ax.set_ylabel(r'$M_{\rm 2D}$  ($10^{%d}\,M_\odot$)'%np.log10(unit))
    if k in contours:
        for conf,opacity in [('95',.16),('68',.37)]:
            g,m=np.array(contours[k][conf]).T
            ax.fill(g,10**m/unit,color=c,alpha=opacity);ax.plot(g,10**m/unit,color=c,lw=.8)
        ax.scatter(r['gamma'],r['mass']/unit,s=20,color=c,zorder=3)
    else:
        ax.errorbar(-1.33,1.182,xerr=.032,yerr=.033,fmt='o',color=c,ms=4,capsize=3,label='Power law')
        for j,v in end.items():
            ax.plot(v['window_slope_uniform_log_radius'],v['mass_msun']/unit,'x',color='black',ms=5)
        ax.plot([],[],'kx',label='Shell models');ax.legend(fontsize=7,loc='upper left',frameon=False)
        ax.set_ylim(1.10,1.27)

# Include the full contours and horizontal error bars when centring each panel.
half_span = 0.65 * max(ax.dataLim.width for ax in axs)
for ax in axs:
    centre = ax.dataLim.intervalx.mean()
    ax.set_xlim(centre - half_span, centre + half_span)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
fig.savefig(OUT/'apertures.pdf');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(7.05,2.72),sharex=True,sharey=True)
fig.subplots_adjust(bottom=.32,top=.89,left=.09,right=.985,wspace=.14)
u=np.geomspace(.4,2.55,170)
for ax,(k,r),title in zip(axs,systems.items(),titles):
    for c,style,fam in zip(COL,['--','-','-.'],['power law','NFW','Plummer']):
        if fam=='power law': y=u**(2+r['gamma'])
        else:
            p=PROFILES[fam];x=r['pivot_kpc']/r['models'][fam]['scale_kpc']['marker'];y=p(x*u)[0]/p(np.asarray(x))[0]
        ax.plot(u,y,color=c,linestyle=style,label=fam,lw=1.6)
    ax.axvspan(.75,1.25,color='0.93',zorder=-2);ax.set_title(title,fontsize=9)
    ax.set_xlabel(r'$R/R_{\rm p}$');ax.axvline(2,color='.7',lw=.7);ax.set_xlim(.4,2.51)
axs[0].set_ylabel(r'$M_{\rm 2D}(<R)/M_{\rm 2D}(<R_{\rm p})$')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.savefig(OUT/'growth.pdf');plt.close(fig)

