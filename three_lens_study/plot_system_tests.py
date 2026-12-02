"""Plot the registered-centre sensitivity and the second-aperture consistency test."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from profile_test import transform

here = Path(__file__).resolve().parent
def read(name):
    return json.loads((here / name).read_text())
rows = read('pj_image_results.json')['rows']
data = {}
for row in rows:
    key = (tuple(row['centre_offset']), row['fold'], row['macro'], row['grid'])
    data.setdefault(key, {})[row['profile']] = row['nearby_mse']
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,(left,right) = plt.subplots(1,2,figsize=(7.12,2.96),layout='constrained')
offsets = [(0,0),(.1,0),(-.1,0),(0,.1),(0,-.1)]
for i,offset in enumerate(offsets):
    changes = [100*(s['Plummer']/s['NFW']-1) for key,s in data.items() if key[0]==offset]
    left.scatter(i+np.linspace(-.14,.14,len(changes)),changes,s=12,color='#33649a',alpha=.82)
    left.plot([i-.20,i+.20],[np.median(changes)]*2,color='#14181c',lw=1)
left.set_title('PJ011646')
left.set_ylabel('Local residual change (%)')
left.set_xticks(range(5),['Light\ncentre',r'$+x$',r'$-x$',r'$+y$',r'$-y$'])
left.set_xlabel('Assumed centre (offsets of 0.10 arcsec)')
left.axhline(0,color='.4',lw=.8,ls='--',zorder=0)
j = read('results.json')['systems']['J0946']
verts = read('data/contours.json')['systems']['J0946']['95']
right.set_title('SDSS J0946+1006')
right.set_xlim(-4.15,-.85);right.set_ylim(1.6,4.4)
right.add_patch(Rectangle((-4.15,2.2),4.15-1.75,1.2,ec='none',fc='.90',zorder=0))
for family,color,style in [('power law','#33649a','--'),('NFW','#ad4e28','-'),('Plummer','#297969','-.')]:
    boundary = transform(family,verts,.63)
    right.plot(boundary[:,3],boundary[:,2]/1e9,style,lw=1.1,color=color,label=family)
    model = j['models'][family]
    right.scatter(model['local_slope1kpc']['marker'],model['M1kpc']['marker']/1e9,s=18,color=color)
right.set_xlabel('Mean local surface-density slope')
right.set_ylabel(r'$M_{\rm 2D}(<1\,{\rm kpc})$  ($10^9\,M_\odot$)')
right.legend(frameon=False,loc='upper left',fontsize=7,ncol=3,columnspacing=.65,handlelength=1.3)
fig.savefig(here.parent/'manuscript/figures/system_tests.pdf')

