"""Retrieve pinned public lens fits for J0946. Save original files and URLs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import json
import requests

BASE = 'https://api.github.com/repos/Jammy2211/autolens_subhalo'
COMMIT = '6537736571db428e01a7b04a6dfe682e3886d628'
RAW = 'https://raw.githubusercontent.com/Jammy2211/autolens_subhalo/' + COMMIT + '/'
OUT = Path(__file__).resolve().parent / 'data' / 'j0946_release'
OUT.mkdir(exist_ok=True, parents=True)

def get(url):
    for attempt in range(3):
        try:
            res = requests.get(url, timeout=(8,35))
            res.raise_for_status()
            return res
        except requests.RequestException:
            if attempt == 2:
                raise

def fetch_family(family):
    sources = OUT / (family + '_urls.json')
    if sources.exists():
        for filename, url in json.loads(sources.read_text()).items():
            target = OUT / filename
            if not target.is_file():
                target.write_bytes(get(url).content)
        return
    rel = f'slacs/output/slacs_{family}_0/slacs0946+1006/'
    entries = get(BASE + '/contents/' + quote(rel, safe='/') + '?ref=' + COMMIT).json()
    manifest = {}
    for entry in entries:
        name = entry['name']
        stage = name.split(']')[0]
        if stage not in ('subhalo[1','subhalo[2','subhalo[3') or 'stochastic' in name:
            continue
        tree = get(entry['git_url'] + '?recursive=1').json()['tree']
        suffix = 'results.csv' if stage.endswith('2') else 'model.results'
        record, = [row for row in tree if row['path'].endswith('/'+suffix)]
        url = RAW + quote(rel+name+'/'+record['path'], safe='/')
        path = OUT / (family + '_' + stage[-1] + '_' + suffix)
        import base64
        contents = base64.b64decode(get(record['url']).json()['content'])
        import hashlib
        assert hashlib.sha1(b'blob '+str(len(contents)).encode()+b'\0'+contents).hexdigest() == record['sha']
        path.write_bytes(contents)
        manifest[path.name] = url
    if len(manifest) != 3:
        raise ValueError(f'Expected three search stages for {family}, recovered {len(manifest)}')
    sources.write_text(json.dumps(manifest, indent=2))
    print(family, list(manifest), flush=True)

if __name__ == '__main__':
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch_family, ('base', 'bpl', 'clumps', 'decomp')))

