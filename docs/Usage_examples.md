# Usage and basic examples

`pyhami` has three parts. Everything that is molecule-specific — potential
energy surfaces (PES), dipole moment surfaces (DMS) and coordinate
transformations — lives under `pyhami.molecules.<molecule>`. Coordinate systems
are shared by all molecules of the same topology and live in `pyhami.coords`
(for example `xy2.Valence` for H₂O and H₂S). Each molecule package re-exports
the coordinate system it uses. The machinery common to every molecule — the
kinetic energy operator (KEO), the surface base classes, the
coordinate-transformation interface, molecule-fixed frames and Z-matrix
coordinates — lives under `pyhami.core` and works with any coordinate system:

```
pyhami/
├── core/            # coords, keo, pes, dms, iresnet, frames, zmatrix — molecule-independent
├── coords/          # ready-made coordinate systems by topology (xy2, xyz, …, generic)
└── molecules/
    └── h2s/
        ├── coords/  # re-exports xy2.Valence; linear & iResNet transformations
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
from pyhami.coords import xy2
from pyhami.molecules.h2s.pes import Azzam
from pyhami.molecules.h2s.dms import Azzam as AzzamDipole  # PES and DMS share the first author
from pyhami.core.keo import KEO

masses = molecular_masses([Atom.S, Atom.H, Atom.H])
coords = xy2.Valence(masses)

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
from pyhami.coords import xy2
from pyhami.molecules.h2s.coords import H2SIResNetTransformation
from pyhami.core.coords import TransformedCoordinateSystem

base_coords   = xy2.Valence(masses)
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
coords_d2s = TransformedCoordinateSystem(xy2.Valence(masses_d2s), transf)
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

## Molecule-fixed frames

Each coordinate system places the molecule in the orientation given by its
geometric construction. For example, `xy2.Valence` uses the bisector frame. A
frame from `pyhami.core.frames` wraps a coordinate system and rotates its
Cartesian geometry into another molecule-fixed frame. A frame is itself a
coordinate system, so it can be passed to `KEO`, to the surfaces, and to
`TransformedCoordinateSystem`:

```python
from scipy import optimize
from pyhami.core.frames import Eckart, PAS

base_coords = xy2.Valence(masses)
q_eq = jnp.array(optimize.minimize(
    lambda q: float(Azzam(base_coords)(jnp.array(q))), x0=[1.34, 1.34, 1.6]
).x)                                            # reference geometry

eckart = Eckart(base_coords, q_eq)              # Eckart conditions w.r.t. q_eq
keo    = KEO(eckart)

# optimised coordinates on top of the Eckart frame
keo_tilde = KEO(TransformedCoordinateSystem(eckart, transf))
```

Two frames are available.

- `Eckart(base, q_ref, method="exp_kappa")` imposes the Eckart rotational
  conditions with respect to the reference geometry `base(q_ref)`. The default
  solver is the exp(−κ) method. `method="quaternion"` uses the quaternion
  method instead, and `method="exp_kappa_direct"` differentiates through the
  iterations of the exp(−κ) solver. Construction fails if the reference
  geometry is (nearly) linear.
- `PAS(base, q_ref, representation="Ir")` uses the principal axes of the
  inertia tensor at each geometry. Construction fails for symmetric tops and
  linear molecules.

A rotation leaves the internal coordinates unchanged. The vibrational block of
the G-matrix, the pseudopotential and all J = 0 results are therefore the same
in every frame. The frame changes the rotational and Coriolis blocks of the
G-matrix, which enter for J > 0.

Both frames have a `check` method that runs on a batch of geometries. Run it on
the quadrature grid you use, since the construction only tests the reference
geometry. For the PAS, a `min_gap` much smaller than at the reference geometry
means that two principal moments cross on the grid. The principal axes then
switch, and the G-matrix is wrong at those points. This happens for H₂S on a
typical Hermite grid, so use the Eckart frame there:

```python
print(eckart.check(q_grid))   # {'max_residual': ..., 'max_cond': ...}
print(PAS(base_coords, q_eq).check(q_grid))   # {'min_gap': ...}
```

Here `q_grid` holds the grid points in the coordinates of `base_coords`. For
transformed coordinates, apply `transf.inverse` to the grid first.

A frame cannot wrap coordinates with a trainable transformation, since its
reference geometry is computed once at construction. Put the frame on the
physical coordinates and the transformation on top, as in
`TransformedCoordinateSystem(Eckart(base, q_ref), transf)`.

**Surfaces in a frame.** Every PES accepts a coordinate system in a frame,
since the potential does not depend on the orientation. A dipole moment
surface returns a vector, whose components depend on the frame. Each dipole
surface computes the dipole in the default frame of its declared coordinate
system class, for example the bisector frame of `xy2.Valence`. When it is bound
to a coordinate system in another frame, the dipole is rotated into that frame
automatically, for JAX-native and Fortran surfaces alike:

```python
from pyhami.molecules.h2s.dms import Azzam as AzzamDipole

dms        = AzzamDipole(base_coords)           # bisector frame
dms_eckart = AzzamDipole(eckart)                # Eckart frame
mu, mu_eckart = dms(q), dms_eckart(q)           # same length, rotated components
```

The complete example is `examples/h2s_compute_rovib_spectra.py`. It computes
rovibrational energies of H₂S for any J in the iResNet coordinates and the
Eckart, PAS or bisector frame.

## Z-matrix coordinates

A molecule that has no ready-made coordinate system can be described by a
Z-matrix. Each row lists the reference atoms of one atom, with indices of atoms
placed earlier. Row i is `()` for the first atom, `(j,)` for the second atom
(bond to j), `(j, k)` for the third atom (bond to j and angle with k), and
`(j, k, l)` for every further atom (bond to j, angle with k and dihedral with
l). For H₂O₂ with atoms ordered [O, O, H, H]:

```python
from pyhami.coords.generic import ZMatrix

masses = molecular_masses([Atom.O, Atom.O, Atom.H, Atom.H])
coords = ZMatrix(masses, [(), (0,), (0, 1), (1, 0, 2)])
coords.coordinate_names
# ('r(1,0)', 'r(2,0)', 'a(2,0,1)', 'r(3,1)', 'a(3,1,0)', 'd(3,1,0,2)')
keo = KEO(coords)
```

The coordinates are ordered atom by atom, in Å and radians. Pass `q_ref=` at
construction to get a warning when the reference atoms of a dihedral are
(nearly) collinear at that geometry.

A PES is defined in the coordinates it was fitted in. To use it in other
coordinates, map between the two coordinate systems with `CoordinateChange`.
The map goes through the Cartesian geometry. The example below uses H₂S in a
Z-matrix where the second H is bonded to the first H instead of S:

```python
from pyhami.core.coords import CoordinateChange

masses  = molecular_masses([Atom.S, Atom.H, Atom.H])
valence = xy2.Valence(masses)                       # coordinates of the PES
zmat    = ZMatrix(masses, [(), (0,), (1, 0)])       # r(S-H1), r(H1-H2), a(H2-H1-S)

change = CoordinateChange(valence, zmat)
coords = TransformedCoordinateSystem(valence, change)
pes    = Azzam(coords)       # takes Z-matrix coordinates
keo    = KEO(coords)         # the KEO in Z-matrix coordinates

q_z = change.forward(q_eq)   # valence geometry → Z-matrix coordinates
```

The complete example is `examples/h2s_zmatrix_coordinates.py`. It checks that
the harmonic frequencies from the GF method are the same in both coordinate
systems.

## Analytic KEO in Jacobi coordinates

For a triatomic in Jacobi coordinates (`xyz.Jacobi`), `JacobiKEO` computes the
G-matrix and the pseudopotential from closed-form expressions. Unlike `KEO`, it
stays valid at the linear geometries γ = 0 and γ = π. The masses are ordered as
[single atom, diatom atom 1, diatom atom 2], for HCN [H, C, N]:

```python
from pyhami.coords import xyz
from pyhami.core.keo import JacobiKEO

keo = JacobiKEO(xyz.Jacobi(molecular_masses([Atom.H, Atom.C, Atom.N])))
```

## Further examples

The [`examples/`](https://github.com/robochimps/pyhami/tree/main/examples)
directory contains complete, runnable scripts. They use helper functions from
the repository's top-level `utils/` directory, so run them from a source
checkout.

**Vibrational spectra**

- `h2s_compute_vib_spectra.py` — variational vibrational energies in the pre-trained H₂S iResNet coordinates
  (Gauss–Hermite quadrature, Hermite product basis, diagonalisation).
- `h2s_compute_vib_spectra_podolsky.py` — H₂S with the Podolsky form of the KEO,
  which needs no pseudopotential.
- `h2co_compute_vib_spectra.py` — formaldehyde (6-dimensional).
- `hcn_compute_vib_spectra.py` — HCN in Jacobi coordinates with the iResNet
  transformation and the Podolsky KEO.

**Rovibrational spectra**

- `h2s_compute_rovib_spectra.py` — rovibrational energies of H₂S for any J in
  the pre-trained iResNet coordinates, with the Podolsky KEO, Coriolis coupling
  and a symmetric-top rotational basis. The molecule-fixed frame is the Eckart
  frame (default), the PAS or the bisector frame. Run it as
  `python examples/h2s_compute_rovib_spectra.py [J] [frame]`.

**Coordinate systems**

- `h2s_zmatrix_coordinates.py` — evaluates the H₂S PES and KEO in Z-matrix
  coordinates with a different connectivity, using `CoordinateChange`, and
  checks that the harmonic frequencies agree with those in valence
  coordinates.

**Training coordinate transformations**

- `d2s_train_lin_params.py` — fine-tunes the linear H₂S coordinates for D₂S.
- `d2s_train_nlin_params.py` — fine-tunes the H₂S iResNet for D₂S with the
  Podolsky KEO and a sum-factorised Hamiltonian.

