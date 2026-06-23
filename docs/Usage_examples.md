# Usage and basic examples

`pyhami` is organised by molecule. Everything that is molecule-specific —
internal coordinate systems, potential energy surfaces (PES), dipole moment
surfaces (DMS), and learned coordinate transformations — lives under
`pyhami.molecules.<molecule>`. The machinery that is common to every molecule —
the kinetic energy operator (KEO), the surface base classes, and the
coordinate-transformation interface — lives under `pyhami.core` and is built
generically from whatever coordinate system a molecule provides:

```
pyhami/
├── core/            # coords, keo, pes, dms — molecule-independent
└── molecules/
    └── h2s/
        ├── coords/  # XYZCoords, linear & iResNet transformations
        ├── pes/     # Tyuterev (JAX) + TyuterevFortran (Enzyme/FFI)
        └── dms/     # Azzam dipole surface
```

A calculation is assembled by picking a coordinate system, wrapping it in a
`KEO`, and pairing it with a `PES` (and optionally a `DipoleSurface`) built on
the same coordinates.

## Defining a molecule and computing the PES and KEO

The following defines H₂S in valence coordinates and evaluates the G-matrix, the
Watson pseudo-potential, and the potential energy at a single geometry:

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO

masses = molecular_masses([Atom.S, Atom.H, Atom.H])
coords = XYZCoords(masses)

keo = KEO(coords)
pes = Tyuterev(coords)

q = jnp.array([1.34, 1.34, 1.63])   # r1, r2 [Å], alpha [rad]

G = jax.jit(keo.Gmat)(q)            # (9, 9) G-matrix [cm⁻¹]
U = jax.jit(keo.pseudo)(q)          # Watson pseudo-potential [cm⁻¹]
V = jax.jit(pes)(q)                 # potential energy [cm⁻¹]
```

Because every object is a pure JAX callable, the same code batches over a grid of
geometries with `jax.vmap` and compiles with `jax.jit`:

```python
Q = jnp.stack([q, q + 0.01])               # (N, 3)
G_batch = jax.jit(jax.vmap(keo.Gmat))(Q)   # (N, 9, 9)
V_batch = jax.jit(jax.vmap(pes))(Q)        # (N,)
```

Swapping in the Fortran/Enzyme backend is a one-line change — `TyuterevFortran`
is a drop-in replacement for `Tyuterev` (after building the shared library, see
[Installation](installation)).

## Using a pre-trained iResNet transformation

Learned iResNet coordinate transformations are downloaded from the Hugging Face
Hub on first use and cached locally. Wrapping a base coordinate system in a
`TransformedCoordinateSystem` makes the KEO and PES work natively in the
optimised flow coordinates q̃ — no manual Jacobians required:

```python
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.core.coords import TransformedCoordinateSystem
from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO

masses        = molecular_masses([Atom.S, Atom.H, Atom.H])
base_coords   = XYZCoords(masses)
transf        = H2SIResNetTransformation()        # pulled from Hugging Face
transf_coords = TransformedCoordinateSystem(base_coords, transf)

keo = KEO(transf_coords)
pes = Tyuterev(transf_coords)

q_tilde = jnp.array([0.0, 0.0, 0.0])   # geometry in flow coordinates
G = jax.jit(keo.Gmat)(q_tilde)         # G-matrix in flow coordinates [cm⁻¹]
V = jax.jit(pes)(q_tilde)              # potential energy [cm⁻¹]
```

The PES is still fitted in physical coordinates; the transform's inverse is
applied automatically before evaluation, so `pes(q_tilde)` and
`keo.Gmat(q_tilde)` return consistent quantities in the new coordinates.

## Further examples

The [`examples/`](https://github.com/robochimps/pyhami/tree/main/examples)
directory contains complete, runnable scripts, including:

- `h2s_compute_vib_spectra.py` — full H₂S vibrational spectrum (Watson KEO,
  Gauss–Hermite quadrature, Hermite product basis, diagonalisation).
- `h2s_compute_vib_spectra_podolsky.py` — the same calculation using the
  Podolsky KEO (no pseudo-potential).
- `h2co_compute_vib_spectra.py` — formaldehyde (6-dimensional) spectrum.
- `hcn_compute_vib_spectra.py` — HCN in Jacobi coordinates.
- `h2co_compute_lin_params.py`, `hcn_compute_lin_params.py`,
  `nh3_compute_lin_params.py` — fitting linear-transformation parameters.
