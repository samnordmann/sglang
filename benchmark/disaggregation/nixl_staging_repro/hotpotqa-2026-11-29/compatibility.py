"""Attest the imported SGLang path, native runtime, upstream dependency constraints and GPU."""
import importlib
from importlib import metadata
import json
from pathlib import Path
import sys
import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

root = Path(sys.argv[1]).resolve()
upstream = tomllib.loads((root / 'python/pyproject.toml').read_text())['project']
critical = {'torch', 'sglang-kernel', 'transformers', 'tokenizers', 'flashinfer-python', 'cuda-python', 'nvidia-cutlass-dsl', 'urllib3', 'sgl-deepseek-recipe'}
versions, mismatches = {}, {}
for line in upstream['dependencies']:
    req = Requirement(line)
    if req.marker and not req.marker.evaluate():
        continue
    name = canonicalize_name(req.name)
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        installed = None
    versions[name] = installed
    if installed is None or not req.specifier.contains(installed, prereleases=True):
        mismatches[name] = {'required': str(req.specifier), 'installed': installed}
modules = {}
for module_name in ['sglang', 'sglang.srt.disaggregation.nixl.conn', 'torch', 'flashinfer', 'sgl_kernel', 'nixl._api']:
    module = importlib.import_module(module_name)
    modules[module_name] = str(module.__file__)
    if module_name.startswith('sglang') and not Path(module.__file__).resolve().is_relative_to(root/'python'):
        raise RuntimeError(f'SGLang imported from outside pinned checkout: {module.__file__}')
import torch
assert torch.cuda.get_device_capability(0) == (10, 0), torch.cuda.get_device_name(0)
print(json.dumps(dict(packages=versions, mismatches=mismatches, modules=modules, nixl=metadata.version('nixl'),
                      flashinfer_cubin=metadata.version('flashinfer-cubin'), torch_cuda=torch.version.cuda,
                      capability=torch.cuda.get_device_capability(0)), indent=2), flush=True)
if critical.intersection(mismatches):
    raise RuntimeError(f'Critical runtime spec mismatch: {critical.intersection(mismatches)}')
