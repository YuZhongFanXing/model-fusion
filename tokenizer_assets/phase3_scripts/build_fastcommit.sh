#!/bin/bash
# Builds the optional C++ core of committer.py (fastcommit.cpp). committer.py works without it (pure Python).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
EXT=$("$PY" -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
PY_INCLUDE=$("$PY" -c "import sysconfig; print(sysconfig.get_path('include'))")
# PyTorch already ships the pybind11 headers needed by this extension.
# Avoid changing a locked runtime just to install another header provider.
PYBIND_INCLUDE=$("$PY" - <<'PY'
import importlib.util
from pathlib import Path
if importlib.util.find_spec('pybind11') is not None:
    import pybind11
    print(pybind11.get_include())
else:
    import torch
    path = Path(torch.__file__).parent / 'include'
    if not (path / 'pybind11/pybind11.h').is_file():
        raise RuntimeError('pybind11 headers are missing')
    print(path)
PY
)
c++ -std=c++17 -O3 -march=native -shared -fPIC -I"$PY_INCLUDE" -I"$PYBIND_INCLUDE" \
  fastcommit.cpp -o "fastcommit$EXT"
echo "fastcommit OK"
