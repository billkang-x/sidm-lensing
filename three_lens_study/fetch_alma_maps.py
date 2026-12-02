from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
OUT=Path(__file__).resolve().parent/'data'
BASE='https://almascience.nao.ac.jp/dataPortal/member.uid___A001_X2d20_X1204._PJ011646.8__sci.'
def fetch(spw):
    out=OUT/f'pj_spw{spw}.fits'
    if out.exists():return
    url=BASE+f'spw{spw}.mfs.I.pbcor.fits'
    response=requests.get(url,timeout=(15,180));response.raise_for_status()
    assert response.content.startswith(b'SIMPLE') and len(response.content)==9463680
    out.write_bytes(response.content)
    print(spw,len(response.content),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as ex:list(ex.map(fetch,[5,7,9,11]))

