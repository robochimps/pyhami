# Installation

## From PyPI

```bash
pip install pyhami
```

This installs the pure-Python layer plus any pre-compiled Fortran backends
(`.dylib` / `.so`) that were bundled into the wheel for your platform.
No compiler toolchain required.

## From source (with Fortran backends)

Clone the repository and install the Python package in editable mode:

```bash
git clone https://github.com/your-org/pyhami.git
cd pyhami
pip install -e ".[dev]"
```

To compile the Fortran+Enzyme shared libraries you need LLVM, Flang, and
Enzyme installed on your machine.  Create a file called
`build_config.local.sh` in the repo root (it is gitignored) that exports
the paths for your installation.

**macOS with Homebrew:**

```bash
# build_config.local.sh
export LLVM_BIN=$(brew --prefix llvm)/bin
export FLANG_BIN=$(brew --prefix flang)/bin
export ENZYME_SO=$(ls $(brew --prefix enzyme)/lib/LLVMEnzyme-*.dylib | head -1)
export FORTRAN_RT=$(ls $(brew --prefix flang)/lib/libflang_rt.runtime.dylib | head -1)
```

**Linux (example — adjust paths to match your installation):**

```bash
# build_config.local.sh
export LLVM_BIN=/usr/local/llvm/bin
export FLANG_BIN=/usr/local/llvm/bin
export ENZYME_SO=/usr/local/lib/LLVMEnzyme.so
export FORTRAN_RT=/usr/local/lib/libflang_rt.runtime.so
```

Once `build_config.local.sh` is in place, run the build script from the
repo root:

```bash
bash build_all.sh                 # build every surface of every molecule
bash build_all.sh h2s             # build every surface of one molecule
bash build_all.sh h2s:tyuterev    # build one specific surface
```

Each Fortran surface produces its own pair of libraries,
`libpes_<mol>_<surface>` and `libpes_ffi_<mol>_<surface>`, so a molecule can
ship several independent surfaces.

The compiled libraries are written to `src/pyhami/build/` and are picked
up automatically at import time.
