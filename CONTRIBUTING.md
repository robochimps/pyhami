# Contributing to pyhami

Thank you for considering a contribution. This document describes the rules
and conventions that keep the codebase consistent and that CI will enforce
automatically.

---

## Adding a new potential energy surface

Every PES contribution **must** include a coordinate system that links the
internal coordinates to Cartesian geometry.  This is a hard requirement — it
is what allows the kinetic energy operator (KEO) and all JAX-based machinery
to work with your surface without any extra user setup.

### Required directory structure

```
src/pyhami/molecules/<molecule>/
    coords/
        __init__.py          ← exports your CoordinateSystem subclass
        <topology>.py        ← implementation
    pes/
        __init__.py          ← exports your PES subclass(es)
        <surface_name>.py    ← implementation
```

Both `coords/` and `pes/` must be proper Python packages (i.e. contain
`__init__.py`).

### Step 1 — implement the coordinate system

Subclass `pyhami.core.coords.CoordinateSystem` and implement
`to_cartesian`:

```python
from pyhami.core.coords import CoordinateSystem
import jax.numpy as jnp

class MyCoords(CoordinateSystem):
    units = ("angstrom", "angstrom", "radian")  # one entry per DOF

    def to_cartesian(self, q):
        """Map internal coords q → Cartesian (natoms, 3) in CoM frame [Å]."""
        r1, r2, alpha = q
        # ... build xyz array ...
        com = jnp.dot(self.masses, xyz) / jnp.sum(self.masses)
        return xyz - com[None, :]
```

`to_cartesian` is the **only** abstract method you must implement.
`__call__` is inherited automatically and delegates to `to_cartesian`,
so `coords(q)` and `coords.to_cartesian(q)` are equivalent.

**Important:** `to_cartesian` must be a pure JAX function —
no Python control flow that depends on array values, no NumPy calls.
This is what makes `jax.grad`, `jax.jit`, and `jax.vmap` work through it.

Export your class from `coords/__init__.py`:

```python
from .my_topology import MyCoords
__all__ = ["MyCoords"]
```

### Step 2 — implement the PES

Subclass `pyhami.core.pes.PES`, set `_coord_system_type` to your
coordinate system class, and implement `__call__`:

```python
from pyhami.core.pes import PES
from pyhami.molecules.mymolecule.coords import MyCoords

class MyPES(PES):
    _coord_system_type = MyCoords   # ← must match your coords/ class

    def __call__(self, q):
        """Return scalar energy in cm⁻¹ given internal coords q."""
        r1, r2, alpha = q
        # ...
        return energy_in_wavenumbers
```

Setting `_coord_system_type` does two things:

1. The base-class constructor validates at instantiation time that the
   user passes the correct coordinate system — wrong-type errors are
   caught immediately, not at evaluation time.
2. The CI structural test (`tests/test_structure.py`) verifies that
   `_coord_system_type` is exported by the **same molecule's** `coords/`
   package, enforcing the co-location rule.

### Step 3 — unit convention

All PES subclasses must obey the canonical unit convention:

| Quantity | Unit |
|---|---|
| Bond lengths / distances | Ångström |
| Angles | radians |
| Output energy | cm⁻¹ |

If your Fortran or Python code uses different units (e.g. Bohr, degrees,
Hartree) convert internally inside `__call__` — never expose a non-canonical
interface to the user.

---

## CI checks

Two automated tests run on every push and pull request:

- **`tests/test_sanity.py`** — import checks and basic numerical sanity
  (energy finite, gradient shape correct, JAX transforms work).
- **`tests/test_structure.py`** — structural checks:
  - every molecule with `pes/` has a `coords/` package,
  - every `CoordinateSystem` subclass exported by `coords/` implements `to_cartesian` (is not abstract), and
  - each PES's `_coord_system_type` is exported by that molecule's own `coords/`.

A PR that adds a PES without the matching `coords/` package will fail
`test_structure.py` and cannot be merged.

Run both locally before opening a PR:

```bash
PYTHONPATH=src pytest tests/test_sanity.py tests/test_structure.py -v
```

---

## Branch and PR workflow

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feature/<short-description>
   ```
2. Implement your changes, add tests if applicable.
3. Open a pull request targeting `main`.
4. CI (`.github/workflows/test.yml`) runs automatically on the PR.
5. Once CI is green and the PR is reviewed, it is merged.

Version tags (`v0.1.0`, `v0.2.0`, …) are created by the maintainers after
merging one or more features.  Tagging triggers the wheel build and TestPyPI
publish workflows automatically.
