"""Register Fig. 1 and Fig. 4 of arXiv:2605.21212v1 to the ALMA Band 7 FITS grid."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from astropy.io import fits
from scipy.ndimage import map_coordinates
from scipy.optimize import differential_evolution

HERE = Path(__file__).resolve().parent

def panel(document, page, expected_size):
    entries = [im for im in document[page].get_images() if im[2:4] == expected_size]
    entry, = entries
    data = document.extract_image(entry[0])['image']
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))

def register(pdf):
    image = fits.getdata(HERE / 'data/pj_band7.fits').squeeze()
    with pymupdf.open(pdf) as doc:
        overview = panel(doc, 2, (1200, 600))[:, :, 0].astype(float)
        contours = panel(doc, 7, (500, 800))
    y, x = np.mgrid[80:540:4, 55:570:4]
    template = overview[y, x].ravel()
    def cross_correlation(parameters):
        cx, cy, sx, sy = parameters
        values = map_coordinates(image, [cy-(y-312)*sy, cx+(x-312)*sx], order=1)
        return -np.corrcoef(template, values.ravel())[0, 1]
    fitted = differential_evolution(cross_correlation, [(740,798),(720,770),(.64,.83),(.64,.84)], seed=54, tol=1e-8)
    cx, cy, sx, sy = fitted.x
    # Equal-width panels have origins 576 pixels apart. Inverted optical grey scale.
    window = overview[255:321, 820:901]
    ly, lx = np.nonzero(window <= np.percentile(window, 4))
    host = [cx+(820+lx.mean()-576-312)*sx, cy-(255+ly.mean()-312)*sy]
    y, x = np.indices(contours.shape[:2])
    selected = (y>62) & (y<368) & (x>105) & (x<444) & ((y<280)|(x>234)) & (contours.max(axis=2)<75)
    y, x = np.nonzero(selected)
    clipped = np.minimum(image, .0007)
    def contour_intensity(parameters):
        cx, cy, sx, sy = parameters
        values = map_coordinates(clipped, [cy-(y-210)*sy, cx+(x-275)*sx], order=1)
        return -1e4 * values.mean()
    fitted_contours = differential_evolution(contour_intensity, [(748,800),(714,750),(.73,1.05),(.73,1.05)], seed=22, tol=1e-7)
    cx, cy, sx, sy = fitted_contours.x
    # Centre of the small northern red marker in the published top panel, in pixels.
    candidate = [cx+(354-275)*sx, cy-(148-210)*sy]
    return {'source_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(), 'host_xy_native_pixels':host,
            'candidate_xy_native_pixels':candidate, 'figure1_correlation':-fitted.fun,
            'origin':'zero-based FITS array coordinates before any axis reversal'}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    result = register(parser.parse_args().pdf)
    (HERE / 'registration.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

