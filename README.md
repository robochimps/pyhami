# pyhami
Python package for computing differentiable molecular kinetic energy operators and potential
energy surfaces in arbitrary coordinates. The kinetic energy operator is constructed
using JAX for automatic differentiation and just-in-time compilation, enabling
efficient and accurate computations in various coordinate systems. Potential energy
surfaces for various molecules are implemented either as pure Python functions or as
interfaces to external Fortran code. Fortran PESs are differentiated at the LLVM level
using the Enzyme plugin, which enables efficient
and accurate differentiation of Fortran code without any hand-written derivatives.

Coordinates can be replaced by optimised ones: linear maps or pre-trained iResNet
normalising flows, hosted on Hugging Face, which can be loaded frozen or
fine-tuned (`trainable=True`). 

The library currently ships kinetic and potential energy operators for nine
molecules (see the table below).

## Installation

While the package is in early development, it is available on TestPyPI:

```console
pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  pyhami
```

The `--extra-index-url` flag is needed so that dependencies such as `jax`, `flax`
and `numpy` are fetched from the main PyPI index.

Pre-built wheels are provided for **macOS arm64** and **Linux x86_64**; they
include the compiled Fortran potentials. On other platforms, or to work on the
code, install from source:

```console
git clone https://github.com/robochimps/pyhami.git
cd pyhami
SKIP_FORTRAN_BUILD=1 pip install -e .
```

`SKIP_FORTRAN_BUILD=1` installs everything except the Fortran potentials, which
need LLVM, Flang and Enzyme; see `docs/installation.md` for building them.

## Supported molecules

Backend: J = JAX-native, F = Fortran differentiated with Enzyme. Full citations
are given in the documentation (`docs/index.md`).

| Molecule | PES | Backend | DMS | Coordinates | Transformations |
|----------|-----|---------|-----|-------------|-----------------|
| CH₃F | `Owens`, `OwensFortran` — Owens et al., PCCP 21, 3496 (2019) | J, F | — | valence | — |
| H₂CO | `AlRefaie` — Al-Refaie et al., MNRAS 448, 1704 (2015) | J | — | valence | linear, iResNet |
| H₂O | `Conway` — Conway et al., Atmos. Chem. Phys. 20, 10015 (2020) | J | — | valence | — |
| H₂O₂ | `Polyansky` — Polyansky et al., JPCA 117, 7367 (2013) | J | — | valence incl. torsion | — |
| H₂S | `Azzam`, `AzzamFortran` — Azzam et al., MNRAS 460, 4063 (2016) | J, F | `Azzam` — Azzam et al., JQSRT 161, 41 (2015) | valence | linear, linear (optimised), iResNet |
| HCN | `VanMourik`, `VanMourikFortran` — van Mourik et al., JCP 115, 3706 (2001) | J, F | — | Jacobi | iResNet |
| HCOOH | `TewFortran` — Tew & Mizukami, JPCA 120, 9815 (2016) | F | — | Cartesian | — |
| NH₃ | `Polyansky`, `PolyanskyFortran` — Polyansky et al., JMS 327, 21 (2016) | J, F | — | valence (umbrella) | — |
| OCS | `Owens` (+ 3 variants) — Owens, PCCP 26, 17684 (2024) | J | `Owens` — Owens et al., MNRAS 530, 4004 (2024) | valence | — |

The iResNet transformations are those of Saleh et al., J. Chem. Theory Comput.
21, 5221 (2025).

## Quick start

```python
import jax, jax.numpy as jnp
from pyhami.masses import molecular_masses, Atom
from pyhami.coords import xy2
from pyhami.molecules.h2s.coords import H2SIResNetTransformation
from pyhami.molecules.h2s.pes import Azzam
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.core.keo import KEO

masses = molecular_masses([Atom.S, Atom.H, Atom.H])
coords = TransformedCoordinateSystem(xy2.Valence(masses), H2SIResNetTransformation())

keo, pes = KEO(coords), Azzam(coords)
q = jnp.zeros(3)                    # a geometry in the optimised coordinates
G = jax.jit(keo.Gmat)(q)            # G-matrix [cm⁻¹]
V = jax.jit(pes)(q)                 # potential energy [cm⁻¹]
```

## Examples

Examples are provided in the
[examples](https://github.com/robochimps/pyhami/tree/main/examples) directory.
They include full variational calculations of vibrational spectra (H₂S, H₂CO,
HCN), rovibrational spectra of H₂S in the Eckart, PAS or bisector frame,
fine-tuning of linear and iResNet coordinate transformations (D₂S), the use of
a PES in Z-matrix coordinates, and the computation of linear-transformation
parameters.

## Building the documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org) using the
[Furo](https://pradyunsg.me/furo/) theme and [MyST](https://myst-parser.readthedocs.io)
for Markdown support.

Install the doc dependencies and build the HTML output:

```console
pip install sphinx furo myst-parser
sphinx-build -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html` in a browser.

For iterative writing, use `sphinx-autobuild` to get a live-reloading server:

```console
pip install sphinx-autobuild
sphinx-autobuild docs docs/_build/html
```

This starts a local server at `http://127.0.0.1:8000` that rebuilds the docs
automatically whenever a source file changes.

## Authors and acknowledgment

Yahya Saleh, Álvaro Fernández Corral, Emil Vogt, Andrey Yachmenev.

## License

See [LICENSE](https://github.com/robochimps/pyhami/blob/main/LICENSE).

## Citation
If you use pyhami in your research, please cite the following paper:

```bibtex
@article{saleh2024pyhami,
  title={pyhami: A Python package for differentiable molecular kinetic energy operators and potential energy surfaces},
  author={Saleh, Yahya and Fernández Corral, Álvaro and Vogt, Emil and Yachmenev, Andrey},
  journal={TBA},
  volume={XX},
  number={XX},
  pages={XXXX},
  year={XXX},
  publisher={XXX}
}
```
