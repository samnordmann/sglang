"""Download pinned upstream aarch64/CUDA 13 wheels and validate publisher hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

root = Path(sys.argv[1])
root.mkdir(exist_ok=True)
version = '0.7.5.post1'
release = f'https://github.com/flashinfer-ai/flashinfer/releases/download/v{version}/'
wheels = {
    'flashinfer_cubin-0.7.5.post1-py3-none-any.whl': '3fe4df3160df9ec83065f9ab38c22d2b8f9cf238f803682cc8ba9b238a3737f2',
    'flashinfer_jit_cache-0.7.5.post1+cu130-cp39-abi3-manylinux_2_28_aarch64.whl': 'fdb225569a567e593b97cbb7db59228d00c54ee3d6e5b988edd264848252ea17',
    'flashinfer_jit_cache_sm100a-0.7.5.post1+cu130-cp39-abi3-manylinux_2_28_aarch64.whl': 'e51e8abc4601fba9b9d86ac68b3bf864a9774e29807037ac779701629425ba80',
}
urls = {n: release + urllib.parse.quote(n) for n in wheels}
for pkg, ver, name, digest in [('flashinfer-python',version,'flashinfer_python-0.7.5.post1-py3-none-any.whl','aadc64681cca35e1ef4e0471a46ec49190a5e32f15d74b48b06bd2972ed5dd61'),('pillow','12.2.0','pillow-12.2.0-cp312-cp312-manylinux2014_aarch64.manylinux_2_17_aarch64.whl','03e7e372d5240cc23e9f07deca4d775c0817bffc641b01e9c3af208dbd300987')]:
    with urllib.request.urlopen(f'https://pypi.org/pypi/{pkg}/{ver}/json',timeout=25) as f:
        item, = (i for i in json.load(f)['urls'] if i['filename'] == name)
    assert item['digests']['sha256'] == digest
    wheels[name] = digest
    urls[name] = item['url']

def fetch(name):
    path=root/name
    if path.exists():
        with path.open('rb') as current:
            h=hashlib.sha256()
            for b in iter(lambda: current.read(4<<20),b''): h.update(b)
            if h.hexdigest() == wheels[name]: return
    temp=path.with_suffix('.partial')
    for attempt in range(3):
        try:
            h=hashlib.sha256()
            with urllib.request.urlopen(urls[name],timeout=150) as resp, temp.open('wb') as out:
                for block in iter(lambda: resp.read(4<<20), b''):
                    h.update(block); out.write(block)
            if h.hexdigest()!=wheels[name]: raise ValueError(f'{name}: SHA256 mismatch')
            temp.replace(path)
            print(name,path.stat().st_size,flush=True)
            return
        except OSError:
            if attempt==2: raise
with ThreadPoolExecutor(5) as pool: list(pool.map(fetch,wheels))
(root/'SHA256SUMS').write_text(''.join(f'{wheels[n]}  {n}\n' for n in sorted(wheels)))
