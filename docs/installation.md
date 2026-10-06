# Installation

## Pre-built wheels (TestPyPI)

While the package is in early development it is published on TestPyPI:

```bash
pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  pyhami
```

The `--extra-index-url` flag is needed so that the dependencies (`jax`, `flax`,
`optax`, `numpy`, `huggingface_hub`, `mendeleev`) are fetched from the main PyPI
index.

Wheels are provided for **macOS arm64** and **Linux x86_64**. They contain the
Python package and the compiled Fortran potentials, so no compiler toolchain is
required. Other platforms can install from source.

The pre-trained iResNet coordinate transformations are not part of the wheel:
their hyperparameters and weights are downloaded from the Hugging Face Hub the
first time a transformation is constructed, then cached. That first call needs
internet access.

## From source, Python only

Everything except the Fortran potentials (all JAX-native PESs and DMSs, the KEO,
and the coordinate transformations) works with a plain Python install:

```bash
git clone https://github.com/robochimps/pyhami.git
cd pyhami
SKIP_FORTRAN_BUILD=1 pip install -e .
```

`SKIP_FORTRAN_BUILD=1` skips compiling the Fortran libraries. Without it, a
source install runs `build_all.sh` and fails if LLVM, Flang and Enzyme are not
available.

## From source, with the Fortran potentials

To compile the Fortran/Enzyme shared libraries you need LLVM, Flang and Enzyme.
Tell the build where they are, either through environment variables or in a
file called `build_config.local.sh` in the repository root (it is gitignored).

**macOS with Homebrew** (`brew install llvm flang enzyme`):

```bash
# build_config.local.sh
export LLVM_BIN=$(brew --prefix llvm)/bin
export FLANG_BIN=$(brew --prefix flang)/bin
export ENZYME_SO=$(ls $(brew --prefix enzyme)/lib/LLVMEnzyme-*.dylib | head -1)
export FORTRAN_RT=$(ls $(brew --prefix flang)/lib/libflang_rt.runtime.dylib | head -1)
```

**Linux** (adjust the paths to your installation):

```bash
# build_config.local.sh
export LLVM_BIN=/usr/local/llvm/bin
export FLANG_BIN=/usr/local/llvm/bin        # directory containing flang (or flang-new)
export ENZYME_SO=/usr/local/lib/LLVMEnzyme.so
export FORTRAN_RT=/usr/local/lib/libflang_rt.runtime.so
```

On Linux the toolchain is also available through [nix](https://nixos.org):
`nix-shell -p enzyme llvmPackages.flang llvmPackages.llvm llvmPackages.clang`.

Then either let the install build everything:

```bash
pip install -e .
```

or install the Python package first and build the libraries separately, which
lets you rebuild a single surface:

```bash
SKIP_FORTRAN_BUILD=1 pip install -e .
bash build_all.sh                 # build every surface of every molecule
bash build_all.sh h2s             # build every surface of one molecule
bash build_all.sh h2s:tyuterev    # build one specific surface
```

Each Fortran surface produces its own pair of libraries,
`libpes_<mol>_<surface>` and `libpes_ffi_<mol>_<surface>`, so a molecule can
ship several independent surfaces. The compiled libraries are written to
`src/pyhami/build/` and are picked up automatically at import time.

## Checking the installation

```python
import jax, jax.numpy as jnp
from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.pes import Tyuterev

coords = XYZCoords(molecular_masses([Atom.S, Atom.H, Atom.H]))
print(Tyuterev(coords)(jnp.array([1.34, 1.34, 1.63])))   # about 11.69 cm⁻¹
```
