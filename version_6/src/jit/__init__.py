"""
The compiled kernels. **Their on-disk cache is kept per numba version.**

numba's default cache sits in `__pycache__` beside the source and is named by the Python version
alone, so two interpreters of one Python with different numbas -- this machine has 0.60 on LLVM 14
and 0.68 on LLVM 22 -- read and write the same files. A kernel cached by the newer one is bitcode
the older cannot parse, and it fails where it is first loaded: in M15's walk, a duel's forked
worker raised `LLVM bitcode parsing error` fourteen hours in, because a GUI had been started from
the other interpreter. Separating the caches by version makes that collision impossible rather
than something to remember. `NUMBA_CACHE_DIR`, where set, still wins.

Set here because this runs before any module in the package is imported, and a dispatcher picks
its cache directory when it is decorated.
"""
import os
import pathlib

import llvmlite
import numba

if not os.environ.get('NUMBA_CACHE_DIR'):
    numba.config.CACHE_DIR = str(pathlib.Path(__file__).resolve().parents[3] / '.numba-cache'
                                 / f'numba-{numba.__version__}-llvmlite-{llvmlite.__version__}')
