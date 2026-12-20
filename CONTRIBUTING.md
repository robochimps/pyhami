# Contributing to pyhami

Thank you for considering a contribution. This document describes the rules
and conventions that keep the codebase consistent and that CI will enforce
automatically.

There are five common kinds of contribution, each with its own section below:

1. [A new potential energy surface (PES)](#1-adding-a-potential-energy-surface) — Python or Fortran.
2. [A new dipole moment surface (DMS)](#2-adding-a-dipole-moment-surface) — Python or Fortran.
3. [A new coordinate system](#3-adding-a-coordinate-system).
4. [A new coordinate transformation](#4-adding-a-coordinate-transformation) — optimised / learned coordinates.
5. [Bug fixes, examples, and issues](#5-bug-fixes-examples-and-issues).

All of them end the same way: the [branch and PR workflow](#branch-and-pr-workflow).

The canonical unit convention applies everywhere and is non-negotiable:

| Quantity | Unit |
|---|---|
| Bond lengths / distances | Ångström |
| Angles | radians |
| Energy (PES output) | cm⁻¹ |
| Dipole (DMS output) | Debye |

If your underlying code uses different units (Bohr, degrees, Hartree, a.u.),
convert **inside** `__call__` — never expose a non-canonical interface.

---

## Directory layout

Every molecule lives under `src/pyhami/molecules/<molecule>/` and groups its
surfaces and coordinates into sub-packages:

```
src/pyhami/molecules/<molecule>/
    coords/                 ← coordinate systems and transformations
        __init__.py         ← re-exports the molecule's coordinate system(s)
                              from pyhami.coords
        <transform>.py      ← CoordinateTransformation subclass (optional)
    pes/                    ← potential energy surfaces (optional)
        __init__.py
        <surface>.py            ← pure-JAX PES (optional)
        <surface>.f90           ← Fortran source: one file = one surface
        <surface>_ffi.py        ← FortranPES wrapper for that surface
        <surface>/              ← OR a directory, for a multi-file Fortran surface
            <module>.f90        ←   (modules first, in sorted order)
            <surface>.f90       ←   the file exposing `poten(x, f)`
    dms/                    ← dipole moment surfaces (optional)
        __init__.py
        <surface>.py
```

Every directory must be a proper Python package (contain `__init__.py`).

Coordinate systems themselves are not molecule-specific: one class serves every
molecule of the same topology, and only the masses differ. They live in
`src/pyhami/coords/` (one module per family, e.g. `valence.py`, `jacobi.py`),
and each molecule's `coords/__init__.py` re-exports the one it uses.

**The co-location rule (CI-enforced):** a PES or DMS that declares a
`_coord_system_type` must reference a `CoordinateSystem` exported by *that same
molecule's* `coords/` package. A surface and the coordinate system it is fitted
in always live together.

---

## Naming conventions

| Item | Convention | Examples |
|---|---|---|
| Molecule package | lowercase chemical formula | `h2s`, `h2co`, `ocs`, `hcn`, `nh3` |
| PES / DMS class | surname of the first author of the paper the surface is cited from, CamelCase (multi-word surnames joined: `VanMourik`) | `Azzam`, `AlRefaie`, `VanMourik` |
| PES / DMS module file | lowercase first-author surname, words joined by `_` | `azzam.py`, `van_mourik.py` |
| Fortran backend variant | author surname + `Fortran` | `AzzamFortran`, `VanMourikFortran` |
| Fortran PES source | lowercase author surname + `.f90`/`.f` | `azzam.f90`, `van_mourik.f` |
| Fortran wrapper module | author surname + `_ffi.py` | `azzam_ffi.py`, `van_mourik_ffi.py` |
| Compiled libraries | `libpes[_ffi]_<mol>_<surface>` | `libpes_ffi_h2s_azzam` |
| Coordinate system | module `<topology>`, class `<Family>[<Variant>]`, see [below](#naming-coordinate-systems) | `xy2.Valence`, `xyz.Jacobi`, `zxy3.ValenceSymTau` |
| Coordinate transformation class | `<Molecule><Method>Transformation` | `H2SLinearTransformation`, `H2SIResNetTransformation` |

Notes:

- Use the **lowercase chemical formula** for molecule directories (`h2s`, not
  `H2S` or `hydrogen_sulfide`).
- Name a surface after the **author**, not the method or basis set. If one author
  has multiple surfaces for the same molecule, disambiguate with a year or method
  suffix (e.g. a `2013` suffix), but keep the surname as the stem.
- The pure-JAX and Fortran versions of the same surface share the surname; the
  Fortran one only adds the `Fortran` suffix, so they remain drop-in
  interchangeable.

### Naming coordinate systems

A coordinate system's name should tell the user what the coordinates are
without opening the source. The ready-made systems in `pyhami.coords` are
grouped by topology, so a name has two parts, `<topology>.<Family>[<Variant>]`
(e.g. `xy2.Valence`):

- **Module = topology**: the number of atoms and which of them are
  equivalent, in lowercase spectroscopic notation. X is the central atom (or
  the central pair), Y are equivalent atoms and Z is a distinct atom, with
  counts as suffixes: `xy2` (H₂O), `xyz` (OCS, HCN), `xy3` (NH₃), `zxy2`
  (H₂CO), `x2y2` (H₂O₂), `zxy3` (CH₃F). Systems that do not depend on the
  topology (`Cartesian`, `ZMatrix`) live in `generic`. Each topology module
  defines an abstract base (`xy2.XY2`, …) that fixes `natoms`; every class in
  the module subclasses it.
- **Class = family** of coordinates. Use one of `Valence` (bond lengths, bond
  angles, dihedrals), `Jacobi`, `Radau`, `Cartesian`, `ZMatrix`. Avoid
  families named after a program or Hamiltonian (e.g. MORBID); add a new
  family only if none of these fits.
- **Variant** is appended to the family only when the same family and
  topology admit more than one definition, e.g. `SymTau` for symmetrized
  dihedrals in `zxy3.ValenceSymTau`. Use a short CamelCase tag that names
  what differs.

The topology does not fix which atom a letter stands for beyond the
equivalences: each class sets its own `atom_order`, which may differ between
families of the same topology (`xyz.Valence` takes OCS as [C, O, S] with X
central; `xyz.Jacobi` takes HCN as [H, C, N] with X outside the YZ diatomic).
Always state the mass order in the class docstring.

Import the topology module and call the class through it
(`from pyhami.coords import xy2`, then `xy2.Valence(masses)`). Do not name a
local variable after a topology module: in particular use `cart`, not `xyz`,
for Cartesian geometries.

The name never contains the molecule (`H2S…`) or the body-fixed frame.
Molecule names belong to transformations (`H2SIResNetTransformation`), and the
frame is recorded in the `frame` attribute, see [§3](#3-adding-a-coordinate-system).
Alternative frames of an existing class are obtained with the wrappers in
`pyhami.core.frames` (`Eckart`, `PAS`), not with a new class.

| Module.Class | Example | Coordinates `q` | Masses ordered |
|---|---|---|---|
| `xy2.Valence` | H₂O, H₂S | r1, r2, alpha | X, Y1, Y2 |
| `xyz.Valence` | OCS | r1, r2, alpha | X, Y, Z |
| `xyz.Jacobi` | HCN | r, R, gamma | X, Y, Z (YZ is the diatomic) |
| `x2y2.Valence` | H₂O₂ | r0, r1, r2, alpha1, alpha2, tau | X1, X2, Y1, Y2 |
| `zxy2.Valence` | H₂CO | r0, r1, r2, alpha1, alpha2, tau | X, Z, Y1, Y2 |
| `xy3.ValenceUmbrella` | NH₃ | r1, r2, r3, s4, s5, tau | X, Y1, Y2, Y3 |
| `zxy3.ValenceSymTau` | CH₃F | r0–r3, alpha1–alpha3, stau1, stau2 | X, Z, Y1, Y2, Y3 |
| `generic.Cartesian` | HCOOH | x1, y1, z1, … | as in `q` |
| `generic.ZMatrix` | any | from the Z-matrix | as in the Z-matrix |

Until the first public release, rename public classes outright: update every
use in the repository and do not keep the old name as an alias.

---

## 1. Adding a potential energy surface

A PES contribution **must** be backed by a coordinate system in the same
molecule package. Start by locating where your surface belongs:

- **The molecule directory already exists** → add your surface file under the
  existing `pes/` package and export it from `pes/__init__.py`.
  - **A suitable coordinate system already exists** in that molecule's `coords/`
    (same internal coordinates `q` your surface expects) → reuse it; set
    `_coord_system_type` to that class. Nothing else to add on the coords side.
  - **No suitable coordinate system exists** → first add one
    (see [§3](#3-adding-a-coordinate-system)), then point your PES at it.
- **The molecule directory does not exist** → create
  `src/pyhami/molecules/<molecule>/` with both a `coords/` and a `pes/` package,
  add the coordinate system first ([§3](#3-adding-a-coordinate-system)), then the
  PES.

### 1a. A Python PES

Subclass `pyhami.core.pes.PES`, set `_coord_system_type`, implement `__call__`:

```python
from pyhami.core.pes import PES
from pyhami.coords import xy2

class MyPES(PES):
    _coord_system_type = xy2.Valence   # exported by this molecule's coords/

    def __call__(self, q):
        """Scalar energy in cm⁻¹ given internal coords q (Å, rad)."""
        r1, r2, alpha = q
        # ... pure-JAX polynomial / spline / etc. ...
        return energy_in_wavenumbers
```

`__call__` must be a pure JAX function (no value-dependent Python control flow,
no NumPy) so that `jax.grad`, `jax.jit`, and `jax.vmap` work through it. You do
**not** need to handle transformed coordinates — passing a
`TransformedCoordinateSystem` is supported transparently by the base class.

Export it:

```python
# pes/__init__.py — one import per surface; multiple surfaces coexist
from .my_surface import MyPES                # pure-JAX surface
from .my_surface_ffi import MyPESFortran     # its Fortran/FFI backend
# from .other_surface import OtherPES        # a second, independent surface
__all__ = ["MyPES", "MyPESFortran"]
```

### 1b. A Fortran PES

Use this when you already have a validated Fortran surface and want native
performance with Enzyme-generated gradients. The Python wrapper subclasses
`pyhami.core.pes.FortranPES`; the surface is compiled to a shared library by a
single **generic** Enzyme + XLA FFI bridge (`bridge/enzyme_bridge.c` and
`bridge/ffi_bridge.cpp`) — you do **not** write per-molecule bridge code.

**The unified Fortran ABI.** Your clean source must expose exactly one entry
point with this signature:

```fortran
subroutine poten(x, f)
  implicit none
  double precision, intent(in)  :: x(<dof>)   ! canonical units: Å, rad
  double precision, intent(out) :: f          ! energy in cm^-1
end subroutine poten
```

A thin shim that unpacks `x`, converts units/coordinates, and calls your
numeric kernel is the norm — see `h2s/pes/azzam.f90` (identity),
`hcn/pes/van_mourik.f` (Å→Bohr, cos(γ), Hartree→cm⁻¹ done in the shim), and
`nh3/pes/polyansky.f90` (array repack into the kernel). Enzyme
differentiates through the shim, so gradients come back in cm⁻¹ per Å/rad
automatically. The generic bridge derives `dof` from the input array, so any
arity works with no bridge changes.

**The active path must be Enzyme-clean.** The Enzyme AD pass cannot
differentiate certain constructs; keep these off the path from `poten` to `f`:

- I/O — `print`, `write`, `read`, `open`, `close`, `format`;
- string handling — `character` variables, `trim()`, `select case(trim(...))`;
- `stop` / `error stop`;
- mutable global state — `common` blocks, `save` variables, module state.

Debug `print`/`write` statements should simply be removed. Also write
floating-point literals in double-precision `D` notation (`1.5D0`, not `1.5` or
`1.5E0`), which otherwise truncate to single precision.

**One surface per source file.** Each top-level `pes/<surface>.{f,f90}` is built
as its own surface into its own pair of libraries, so a molecule can host several
independent Fortran surfaces side by side. Keep a surface self-contained: if your
kernel depends on Fortran modules, either concatenate them into the one file in
dependency order (modules before the units that `use` them — see
`nh3/pes/polyansky.f90`, which bundles its `accuracy`/`moltype` stubs, the
`MLpoten` kernel, and the `poten` shim), or place the surface in a
`pes/<surface>/` subdirectory whose Fortran files are compiled together as one
unit (name them so they sort modules-first).

**Naming (one-to-one chain).** The source stem, the wrapper, the class and the
libraries all share the surface name:

```
pes/<surface>.f90  ↔  pes/<surface>_ffi.py  ↔  class <Surface>Fortran
                   ↔  libpes_<mol>_<surface> / libpes_ffi_<mol>_<surface>
```

e.g. `azzam.f90` ↔ `azzam_ffi.py` ↔ `AzzamFortran` ↔
`libpes_ffi_h2s_azzam`. The extension selects the Fortran form: `.f90` for
free-form, `.f` for fixed-form (F77) — `build_all.sh` detects the form from the
extension, so no flags are needed. (A `tests/test_fortran_lib_naming.py` check
fails if a wrapper's library name has no matching source.)

Steps:

1. **Add your source** — `molecules/<mol>/pes/<author>.f90` (or `.f`) exposing
   `poten(x, f)`. That's the *only* build step: `build_all.sh`
   **auto-discovers** every `molecules/*/pes/*.{f,f90}` (and every
   `pes/<surface>/` subdirectory) and builds `libpes_<mol>_<surface>` /
   `libpes_ffi_<mol>_<surface>` with the generic bridges. Build just yours with
   `bash build_all.sh <mol>:<surface>`. No edits to `build_all.sh`.
2. **Write the Python wrapper** in `molecules/<mol>/pes/<surface>_ffi.py`:

   ```python
   import platform
   from pathlib import Path
   from pyhami.core.pes import FortranPES
   from pyhami.coords import xy2

   _DOF = 3
   _LIBEXT = "dylib" if platform.system() == "Darwin" else "so"
   _LIBPATH = Path(__file__).parents[3] / "build" / f"libpes_ffi_<mol>_<surface>.{_LIBEXT}"

   class MyPESFortran(FortranPES):
       _coord_system_type = xy2.Valence

       def __init__(self, coord_system):
           super().__init__(coord_system, lib_path=_LIBPATH, dof=_DOF)
   ```

   No `__call__` override is needed when `poten` already takes the coordinate
   system's canonical `q`. Only override it if the coordinate system's `q`
   differs from the surface's native coordinates by a transform you'd rather
   keep in JAX (e.g. NH₃'s MORBID→valence-angle conversion).

A Fortran wrapper should be a drop-in replacement for the pure-JAX version
(identical interface and units). Where both exist, add an
entry for the molecule to `CASES` in `tests/test_fortran_vs_jax.py`.
If the Enzyme pass fails in `build_all.sh`, an unsupported construct is almost
certainly still on the active path — see the list above.

---

## 2. Adding a dipole moment surface

A DMS works exactly like a PES, with two differences: it returns a **vector**
of shape `(n_components,)` (3 by default) in **Debye**, and the components of
that vector depend on the body-fixed frame. Base classes live in
`pyhami.core.dms`.

**The frame rule.** Every DMS **must** declare `_coord_system_type` (a DMS
without it raises `TypeError`). The declared class also fixes a default
body-fixed frame, e.g. for `xy2.Valence`: x along the bisector, molecule in the
xz plane. Your `__call__` returns the dipole components in exactly the axes of
that default frame. You never handle other frames yourself: when a user binds
the DMS to an alternative frame such as `Eckart(base, q_ref)`, `DipoleSurface`
rotates your result into that frame automatically. This holds for Python and
Fortran surfaces alike.

Decide where it belongs using the same checklist as for a PES:

- **Molecule directory exists** → add your file to the molecule's `dms/` package
  (create the `dms/` package if it is the first dipole surface) and export it.
  - **Suitable coordinate system exists** → reuse it, set `_coord_system_type`.
  - **No suitable coordinate system** → add one ([§3](#3-adding-a-coordinate-system)) first.
- **Molecule directory does not exist** → create it with `coords/` and `dms/`,
  add the coordinate system first, then the DMS.

### 2a. A Python DMS

```python
from pyhami.core.dms import DipoleSurface
from pyhami.coords import xy2

class MyDMS(DipoleSurface):
    _coord_system_type = xy2.Valence
    n_components = 3                      # override only if not 3

    def __call__(self, q):
        """Dipole vector (n_components,) in Debye, q in (Å, rad)."""
        # ... pure JAX ...
        return mu
```

If your DMS needs the Cartesian geometry (e.g. to build the dipole from bond
vectors), evaluate `self.base_coord_system(q)`. It is the declared coordinate
system in its default frame, without any frame or transformation the user may
have bound. Do **not** use `self.coord_system`: if that is in an alternative
frame, the dipole would be rotated twice. If the published fit labels its axes
differently from the default frame (e.g. z along the bisector instead of x),
reorder the components inside `__call__`. See `molecules/h2s/dms/azzam.py` and
`molecules/ocs/dms/owens.py` for the pattern. The primary derivative of a DMS
is the Jacobian (`jax.jacobian(dms)(q)` → `(n_components, n_dof)`).

### 2b. A Fortran DMS

Subclass `pyhami.core.dms.FortranDipoleSurface`. Because the output is a vector,
the native library must expose a **value** handler returning `(n_components,)`
**and** a **Jacobian** handler returning `(n_components, dof)` (row-major); the
reverse-mode rule contracts the cotangent as `Jᵀg`. The expected FFI target
names are `DmsValueHandler` / `DmsJacHandler`.

The frame rule applies unchanged: set `_coord_system_type` on your subclass,
and make sure the dipole reaching Python is in the default frame of that class
(reorder or convert components in an overriding `__call__` if needed). The
rotation into an alternative frame is then done in JAX around the FFI call.

> Note: the Fortran DMS path is currently a skeleton — there is not yet a
> compiled dipole library or the matching handlers in `bridge/`. If you are
> adding the first Fortran DMS, you will also need to extend the bridge and
> build scripts; please open an issue first so we can coordinate.

---

## 3. Adding a coordinate system

A coordinate system maps internal coordinates `q` to centre-of-mass-frame
Cartesian geometry. It is the foundation the KEO, G-matrix, PES, and DMS all
build on via JAX autodiff.

First check `pyhami.coords`: if a class with your coordinates and topology
already exists, reuse it and only export it from your molecule's
`coords/__init__.py` (below). Otherwise add a class to the topology module in
`src/pyhami/coords/` (for a new topology, a new module with its abstract base
and an entry in `pyhami/coords/__init__.py`), named as described in
[Naming coordinate systems](#naming-coordinate-systems).

Subclass the topology base of the module, which subclasses
`pyhami.core.coords.CoordinateSystem`:

```python
# src/pyhami/coords/xy2.py
import jax.numpy as jnp

class Valence(XY2):                               # XY2 fixes natoms = 3
    units = ("angstrom", "angstrom", "radian")   # one label per DOF
    coordinate_names = ("r1", "r2", "alpha")      # one name per DOF
    atom_order = ("X", "Y1", "Y2")                # expected order of the masses
    frame = "bisector"                            # body-fixed frame of to_cartesian

    def to_cartesian(self, q):
        """Internal coords q → Cartesian (natoms, 3) [Å], any origin."""
        r1, r2, alpha = q
        return jnp.array([...])                   # no centre-of-mass shift needed
```

Requirements:

- **`to_cartesian` is the only abstract method you must implement.** Calling the
  object, `coords(q)`, applies `to_cartesian` and then shifts the origin to the
  centre of mass, so `to_cartesian` must not subtract it itself. Always use
  `coords(q)` downstream. (`inverse` is optional and only needed by some
  workflows.)
- **It must be pure JAX** — no value-dependent control flow, no NumPy — so the
  KEO's autodiff and `jit`/`grad`/`vmap` work through it.
- **Set `units`** — a tuple with one entry per degree of freedom, using the
  canonical convention (`"angstrom"` for stretches, `"radian"` for angles).
- **Set `coordinate_names`, `atom_order` and `frame`.** They are printed by
  `repr(coords)` and documented in the class docstring, so users can check
  which coordinates, mass order and frame a surface expects.
- **Return shape `(natoms, 3)`**, in Ångström.

Export it from the molecule package:

```python
# src/pyhami/molecules/<molecule>/coords/__init__.py
from pyhami.coords.xy2 import Valence
__all__ = ["Valence"]
```

CI checks that every coordinate system exported by `coords/` actually implements
`to_cartesian` (an abstract leftover is caught by `inspect.isabstract`).

---

## 4. Adding a coordinate transformation

A coordinate transformation is an optimised or learned bijection between a
base (physical) coordinate set and a new one in which the PES/KEO are better
behaved (e.g. Hermite-scaled or a normalising flow). It is **not** a new
coordinate system — it composes with an existing one via
`TransformedCoordinateSystem(base_coords, transform)`, which PES, DMS, and KEO
all accept transparently.

Subclass `pyhami.core.coords.CoordinateTransformation` and implement two
JAX-differentiable, `vmap`-able methods:

- `forward(q_phys)` — base (physical) → optimised coordinates.
- `inverse(q_new)` — optimised → base; this is what the KEO uses at runtime.

Place the class in the relevant molecule's `coords/` package
(`coords/<transform>.py`) and export it from `coords/__init__.py`.

### How to serve the parameters

Choose based on how many parameters your model has:

- **A handful of parameters (e.g. a linear/diagonal transform)** → **hardcode
  them in the module.** No HuggingFace repo needed. Follow the linear example:
  `molecules/h2s/coords/linear.py` (and `linear_opt.py`) define `LINEAR_A` /
  `LINEAR_B` module constants and subclass `LinearTransformation`:

  ```python
  import numpy as np
  from pyhami.core.coords import LinearTransformation

  LINEAR_A = (0.1249..., 0.1251..., 0.1830...)   # scale
  LINEAR_B = (1.3995..., 1.3926..., 1.6227...)   # shift (Å, Å, rad)

  class MyLinearTransformation(LinearTransformation):
      def __init__(self, a=None, b=None):
          a = np.asarray(LINEAR_A if a is None else a, dtype=np.float64)
          b = np.asarray(LINEAR_B if b is None else b, dtype=np.float64)
          super().__init__(a=a, b=b)
  ```

- **A large / trained model (e.g. a neural network)** → the architecture is
  code in pyhami, the **HuggingFace repository holds data only**: a
  `config.json` of hyperparameters and the weights as `flax_model.msgpack`
  (`flax.serialization`, float64).  No code is ever downloaded, so there is no
  `trust_remote_code`.  This is the `transformers`/`timm` pattern.
  - For another iResNet, reuse `pyhami.core.flax_iresnet.IResNetFlow` — do not
    copy it.  Write the molecule class as a two-line subclass of
    `pyhami.core.iresnet.IResNetTransformation` setting `_HF_REPO` and
    `_HF_REVISION` (see `molecules/h2s/coords/iresnet.py`).
  - Create the repository contents with `transf.save_pretrained(dir)` (or
    `IResNetTransformation.from_model(config, variables).save_pretrained(dir)`),
    check them with `IResNetTransformation.from_pretrained(dir)`, then upload.
  - Pin `_HF_REVISION` to the commit hash of that upload, never `main`.
  - A new architecture gets its own flax module in `pyhami/core/` and its own
    `model_type` in `config.json`.

Whichever route you take, the runtime interface is identical: construct the
transform, wrap with `TransformedCoordinateSystem`, and build the PES/DMS/KEO on
the wrapped system.

---

## 5. Bug fixes, examples, and issues

- **Bugs** — if you can, open an issue first with a minimal reproducer
  (coordinates, expected vs actual). Fixes should come with a regression test
  under `tests/` so the bug cannot return.
- **Examples** — runnable scripts go in `examples/`; keep them self-contained
  and fast. The `examples/h2s_compute_vib_spectra*.py` files are good templates.
- **Issues** — feature requests, surfaces you'd like to see added, or questions
  about the abstractions are all welcome. For anything that touches the build
  toolchain or the Fortran/FFI bridges, open an issue before a large PR so we can
  coordinate.

---

## Before opening a PR

**You do not need LLVM / flang / Enzyme to contribute.** Almost everything is
checkable with just Python + JAX, and the actual Fortran compilation is done for
you by CI. Both paths below start from a pytest install:

```bash
pip install pytest
```

### If you are contributing a Python (pure-JAX) PES / DMS / coordinate system / transformation

Install the package **without** the Fortran build, then exercise your surface
directly — that *is* your check that it works:

```bash
SKIP_FORTRAN_BUILD=1 pip install -e .    # numpy, jax, flax, optax, huggingface_hub
```

`SKIP_FORTRAN_BUILD=1` skips compiling the Fortran libraries (the only part that
needs LLVM/flang/Enzyme). Your Python surface is just Python — installed and
importable normally. Without the flag a source install tries to run
`build_all.sh` and fails when the toolchain is absent.

Then verify it imports, evaluates, and differentiates:

```bash
python -c "
import jax, jax.numpy as jnp
from pyhami.masses import molecular_masses, Atom
from pyhami.coords import <FamilyTopology>
from pyhami.molecules.<mol>.pes import <YourPES>
pes = <YourPES>(<FamilyTopology>(molecular_masses([...])))
q = jnp.array([...])
print('E   =', float(pes(q)))            # finite, in cm^-1
print('grad=', jax.grad(pes)(q).shape)   # jax.grad / jax.hessian / jax.vmap all work
"
```

### If you are contributing a Fortran PES

You almost certainly don't have LLVM/flang/Enzyme locally, and you don't need
them. Static-check your source with the lint (no compiler required) before
pushing:

```bash
PYTHONPATH=src pytest tests/test_fortran_lint.py -v
```

It verifies each `molecules/*/pes/*.{f,f90}` exposes the unified ABI
`subroutine poten(x, f)`, flags Enzyme-hostile constructs on the active path
(I/O, `trim()`/`select case(trim(...))`, `stop`), and warns about
single-precision float literals — the most common reasons a Fortran build fails.
Then push the PR: CI compiles your surface on Linux x86_64 with the full
toolchain and smoke-tests it by constructing and evaluating the backend, so you
get a real build + evaluation check without installing anything. (If you *do*
want to build locally without hand-installing compilers, use
[nix](https://nixos.org): `nix-shell -p enzyme llvmPackages.flang
llvmPackages.llvm llvmPackages.clang --run 'bash build_all.sh'` — see
`build_wheels_linux.yml` for the env setup.)

### Both paths — run the structural + lint suite

```bash
PYTHONPATH=src pytest tests/test_structure.py tests/test_fortran_lint.py -v
```

The structural tests enforce that every PES/DMS is paired with a coordinate
system in its own molecule package, that every `CoordinateSystem` implements
`to_cartesian`, and that all `coords`/`pes`/`dms` packages import cleanly. For
numerical changes also run the full suite, `PYTHONPATH=src pytest tests -v`.

### Useful tips

- **Units are non-negotiable**: Å for stretches, radians for angles, **cm⁻¹**
  for PES output, **Debye** for DMS output. Convert internally, never at the
  interface.
- **Co-location rule (CI-enforced)**: a surface's `_coord_system_type` must be a
  coordinate system exported by the *same* molecule's `coords/` package.
- **Naming**: lowercase molecule directories; surfaces named after the first author of
  the cited paper (`azzam`, `van_mourik`, `polyansky`); the Fortran backend class adds a
  `Fortran` suffix.
- **Keep `__call__` pure JAX** (no value-dependent Python control flow, no NumPy)
  so `jit`/`grad`/`vmap` work through it.
- **If both backends exist**, add the molecule to `CASES` in
  `tests/test_fortran_vs_jax.py`, which checks that the Fortran and pure-JAX
  surfaces agree (energy and gradient) at sample geometries.
- **Add a regression test** with any bug fix, and a runnable `examples/` script
  for a new surface where it helps.

## CI checks

The whole test suite runs on every pull request and every push to `main`
(`.github/workflows/test.yml`, Python 3.12–3.14). This includes the structural
and lint tests you run locally above: a PR that adds a PES or DMS without the
matching `coords/` package (or with a `_coord_system_type` that lives in another
molecule), or a Fortran source that fails the lint, will fail them and cannot be
merged.

The wheel workflows (`build_wheels_{linux,macos}.yml`) compile the Fortran PESs
with the full LLVM/flang/Enzyme toolchain, install the wheel into a fresh
environment and run `tests/test_fortran_vs_jax.py` against it. See
`.github/workflows/README.md`.

---

## Branch and PR workflow

This is the same for every contribution above.

1. Fork the repository (external contributors) and create a feature branch from
   `main`:
   ```bash
   git checkout -b feature/<short-description>
   ```
2. Implement your changes. Add or update tests and, for new surfaces, an example
   if helpful.
3. Run the checks locally (the structural and lint tests are fast; the full
   suite is what CI runs):
   ```bash
   PYTHONPATH=src pytest tests/test_structure.py tests/test_fortran_lint.py -v
   PYTHONPATH=src pytest tests
   ```
4. Commit and push your branch, then open a pull request targeting `main`.
   Describe what you added and reference any related issue.
5. CI (`.github/workflows/test.yml`) runs automatically on the PR.
6. Once CI is green and the PR is reviewed, a maintainer merges it.

Version tags (`v0.1.0`, `v0.2.0`, …) are created by the maintainers after
merging one or more features. Tagging triggers the wheel build and publish
workflows automatically.
