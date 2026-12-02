"""Recover the vector 68/95 percent boundaries of Fig. 7 in arXiv:2610.31881v1."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent

def extract(pdf):
    with pymupdf.open(pdf) as doc:
        page = next(p for p in doc if 'Figure 7. Comparison of the projected' in ' '.join(p.get_text().split()))
        paths = page.get_drawings()
    ticks = [v['rect'] for v in paths if abs((v.get('width') or 0)-.8)<.001]
    xticks = sorted({a.x0 for a in ticks if 165<a.x0<300 and a.width<.001 and abs(a.height-3.5)<.002 and 487<a.y1<496})
    assert len(xticks)==5
    xcal = np.polyfit(xticks, [-2,-1.5,-1,-.5,0],1)
    result = {'reference':'Tekverk et al. arXiv:2610.31881v1 Fig. 7, left panels','sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'systems':{}}
    for name,low,high in [('PJ',85,219),('J0946',222,355)]:
        yticks = sorted({a.y0 for a in ticks if 164<a.x0<168 and abs(a.width-3.5)<.002 and low<a.y0<high})
        assert len(yticks)==4
        ycal = np.polyfit(yticks,[10,9,8,7],1)
        record = {}
        for item in paths:
            c = item.get('color')
            a = item['rect']
            if not(c and np.allclose(c,[128/255,0,128/255],atol=.001) and 165<a.x0<a.x1<300 and low<a.y0<a.y1<high):
                continue
            if item['type']=='fs' and len(item['items'])==8:
                record['marker'] = [np.polyval(xcal,(a.x0+a.x1)/2),np.polyval(ycal,(a.y0+a.y1)/2)]
            elif item['type']=='s' and len(item['items'])>20:
                pts = [s[1] for s in item['items']]+[item['items'][-1][2]]
                assert all(s[0]=='l' for s in item['items'])
                assert all(np.linalg.norm(np.asarray(s[2])-np.asarray(t[1]))<.002 for s,t in zip(item['items'],item['items'][1:]))
                if np.linalg.norm(np.asarray(pts[0])-np.asarray(pts[-1]))>=.002:
                    assert item['closePath'] or np.linalg.norm(np.asarray(pts[0])-np.asarray(pts[-1]))<.25
                    pts.append(pts[0])
                label='68' if item['width']>1.4 else '95'
                record[label] = [[round(np.polyval(xcal,p.x),7),round(np.polyval(ycal,p.y),7)] for p in pts]
        assert set(record)=={'marker','68','95'}
        result['systems'][name]=record
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('pdf',type=Path)
    out=extract(parser.parse_args().pdf)
    (HERE/'data'/'contours.json').write_text(json.dumps(out, separators=(',',':')))
    for name,row in out['systems'].items():
        print(name, row['marker'], np.min(row['95'],axis=0),np.max(row['95'],axis=0))

