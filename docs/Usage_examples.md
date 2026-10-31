# Usage and basic examples

`pyhami` is organised by molecule. Everything that is molecule-specific —
internal coordinate systems, potential energy surfaces (PES), dipole moment
surfaces (DMS), and coordinate transformations — lives under
`pyhami.molecules.<molecule>`. The machinery common to every molecule — the
kinetic energy operator (KEO), the surface base classes, and the
coordinate-transformation interface — lives under `pyhami.core` and is built
generically from whatever coordinate system a molecule provides:

```
pyhami/
├── core/            # coords, keo, pes, dms, iresnet — molecule-independent
└── molecules/
    └── h2s/
        ├── coords/  # re-exports ValenceXY2; linear & iResNet transformations
        ├── pes/     # Azzam (JAX) + AzzamFortran (Enzyme/FFI)
        └── dms/     # Azzam dipole surface
```

A calculation is assembled by picking a coordinate system, wrapping it in a
`KEO`, and pairing it with a `PES` (and optionally a DMS) built on the same
coordinates.

## Defining a molecule and computing the PES and KEO

The following defines H₂S in valence coordinates and evaluates the G-matrix, the
pseudopotential, the potential energy and the dipole moment at one geometry:

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from pyhami.masses import molecular_masses, Atom
from pyhami.coords import ValenceXY2
from pyhami.molecules.h2s.pes import Azzam
from pyhami.molecules.h2s.dms import Azzam as AzzamDipole  # PES and DMS share the first author
from pyhami.core.keo import KEO

masses = molecular_masses([Atom.S, Atom.H, Atom.H])
coords = ValenceXY2(masses)

keo = KEO(coords)
pes = Azzam(coords)
dms = AzzamDipole(coords)

q = jnp.array([1.34, 1.34, 1.63])   # r1, r2 [Å], alpha [rad]

G  = jax.jit(keo.Gmat)(q)           # (9, 9) G-matrix [cm⁻¹]
U  = jax.jit(keo.pseudo)(q)         # pseudopotential [cm⁻¹]
V  = jax.jit(pes)(q)                # potential energy [cm⁻¹]
mu = jax.jit(dms)(q)                # (3,) dipole moment [Debye]
```

`Gmat` returns the full (n+6)×(n+6) matrix for n internal coordinates:
vibrations first, then rotations and translations. The purely vibrational block
is `G[:n, :n]`.

Every object is a pure JAX callable, so the same code differentiates, batches
over a grid of geometries with `jax.vmap`, and compiles with `jax.jit`:

```python
dV = jax.grad(pes)(q)                      # (3,) gradient of the PES

Q = jnp.stack([q, q + 0.01])               # (N, 3)
G_batch = jax.jit(jax.vmap(keo.Gmat))(Q)   # (N, 9, 9)
V_batch = jax.jit(jax.vmap(pes))(Q)        # (N,)
```

## Fortran potentials

A Fortran surface is used exactly like a JAX-native one; `AzzamFortran` is a
drop-in replacement for `Azzam`:

```python
from pyhami.molecules.h2s.pes import AzzamFortran

pes_f = AzzamFortran(coords)
V  = jax.jit(pes_f)(q)
dV = jax.grad(pes_f)(q)      # derivative computed by Enzyme
```

It needs the compiled shared libraries. The pre-built wheels include them; from
a source checkout, build them with `build_all.sh` (see
[Installation](installation)).

## Using a pre-trained iResNet transformation

Pre-trained iResNet coordinate transformations are available for H₂S, H₂CO and
HCN. The architecture is part of pyhami; the hyperparameters and weights are
downloaded from the Hugging Face Hub on first use and cached locally. Wrapping a
base coordinate system in a `TransformedCoordinateSystem` makes the KEO and PES
work natively in the optimised flow coordinates q̃ — no manual Jacobians
required:

```python
from pyhami.coords import ValenceXY2
from pyhami.molecules.h2s.coords import H2SIResNetTransformation
from pyhami.core.coords import TransformedCoordinateSystem

base_coords   = ValenceXY2(masses)
transf        = H2SIResNetTransformation()        # pulled from Hugging Face
transf_coords = TransformedCoordinateSystem(base_coords, transf)

keo = KEO(transf_coords)
pes = Azzam(transf_coords)

q_tilde = jnp.array([0.0, 0.0, 0.0])   # geometry in flow coordinates
G = jax.jit(keo.Gmat)(q_tilde)         # G-matrix in flow coordinates [cm⁻¹]
V = jax.jit(pes)(q_tilde)              # potential energy [cm⁻¹]

q_phys = transf.inverse(q_tilde)       # the same geometry as (r1, r2, alpha)
```

The PES is still defined in physical coordinates; the inverse transformation is
applied automatically before evaluation, so `pes(q_tilde)` and
`keo.Gmat(q_tilde)` are consistent quantities in the new coordinates.

Linear transformations (`H2SLinearTransformation`, `H2SLinearOptTransformation`,
`H2COLinearTransformation`) are used the same way.

### Another isotopologue

A transformation acts on the internal coordinates only, so it can be reused for
a different isotopologue by changing the masses of the base coordinate system:

```python
masses_d2s = molecular_masses([Atom.S, Atom.D, Atom.D])
coords_d2s = TransformedCoordinateSystem(ValenceXY2(masses_d2s), transf)
keo_d2s    = KEO(coords_d2s)           # D2S in the coordinates trained for H2S
```

## Fine-tuning a transformation

By default a transformation is frozen. With `trainable=True` its parameters
become JAX pytree leaves: `jax.grad` of a loss with respect to the
transformation returns a transformation-shaped gradient, and optax updates the
object directly. The KEO and the PES are rebuilt on the transformed coordinates
inside the loss:

```python
import optax

transf = H2SIResNetTransformation(trainable=True)

def loss(transf):
    tc  = TransformedCoordinateSystem(base_coords, transf)
    keo = KEO(tc)
    pes = Azzam(tc)
    return my_objective(keo, pes)     # e.g. the sum of the lowest eigenvalues

opt   = optax.adam(1e-4)
state = opt.init(transf)

@jax.jit
def step(transf, state):
    value, grads = jax.value_and_grad(loss)(transf)
    updates, state = opt.update(grads, state)
    return optax.apply_updates(transf, updates), state, value

transf, state, value = step(transf, state)
```

A fine-tuned model can be saved and loaded again from the local directory, or
uploaded as a Hugging Face model repository:

```python
transf.save_pretrained("my_h2s_flow")       # config.json + flax_model.msgpack
transf = H2SIResNetTransformation.from_pretrained("my_h2s_flow")
```

Linear transformations take the same flag, for example
`H2SLinearTransformation(trainable=True)`.

With a Fortran PES, construct the surface once outside the loss and bind it to
the current coordinates with `rebind`, which avoids reopening the shared library
on every trace:

```python
pes0 = AzzamFortran(base_coords)          # once, outside the loss

def loss(transf):
    tc = TransformedCoordinateSystem(base_coords, transf)
    return my_objective(KEO(tc), pes0.rebind(tc))
```

Complete training scripts are `examples/d2s_train_lin_params.py` and
`examples/d2s_train_nlin_params.py`.

## Further examples

The [`examples/`](https://github.com/robochimps/pyhami/tree/main/examples)
directory contains complete, runnable scripts. They use helper functions from
the repository's top-level `utils/` directory, so run them from a source
checkout.

**Vibrational spectra**

- `h2s_compute_vib_spectra.py` — variational vibrational energies with the
  Watson form of the KEO in the pre-trained H₂S iResNet coordinates
  (Gauss–Hermite quadrature, Hermite product basis, diagonalisation).
- `h2s_compute_vib_spectra_podolsky.py` — H₂S with the Podolsky form of the KEO,
  which needs no pseudopotential.
- `h2co_compute_vib_spectra.py` — formaldehyde (6-dimensional).
- `hcn_compute_vib_spectra.py` — HCN in Jacobi coordinates with the iResNet
  transformation and the Podolsky KEO.

**Training coordinate transformations**

- `d2s_train_lin_params.py` — fine-tunes the linear H₂S coordinates for D₂S.
- `d2s_train_nlin_params.py` — fine-tunes the H₂S iResNet for D₂S with the
  Podolsky KEO and a sum-factorised Hamiltonian.

**Linear-transformation parameters**

- `h2co_compute_lin_params.py`, `hcn_compute_lin_params.py`,
  `nh3_compute_lin_params.py` — compute the shift (equilibrium geometry) and
  scale (harmonic-oscillator widths) of a linear transformation from the PES.
