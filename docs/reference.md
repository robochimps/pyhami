# API Reference

## Implemented molecules

The table below summarises what is available for each molecule.
"FFI" means a Fortran shared-library backend is also provided (requires
building the shared library with `build_all.sh`).

| Molecule | Formula | Coordinates | PES | DMS | Coord. transformations |
|----------|---------|-------------|-----|-----|------------------------|
| Hydrogen sulfide | H₂S | `XYZCoords` (r₁, r₂, α) | `Tyuterev` (2013) · `TyuterevFortran` (FFI) | `ALYT2013` | `H2SLinearTransformation` · `H2SIResNetTransformation` |
| Water | H₂O | `XYZCoords`-style (r₁, r₂, θ) | `Conway` (2020) | — | — |
| Hydrogen peroxide | H₂O₂ | XYZT (r_OO, r_OH1, r_OH2, α₁, α₂, τ) | `Polyansky` (2013) | — | — |
| Formaldehyde | H₂CO | `X2YZCoords` (r_CO, r_CH1, r_CH2, α₁, α₂, τ) | `AlRefaie` / AYTY (2015) | — | — |
| Hydrogen cyanide | HCN | `JacobiCoords` (r, R, γ) | `Harris` (2002) · `HarrisFortran` (FFI) | — | — |
| Ammonia | NH₃ | `X3YCoords` (r₁, r₂, r₃, s₄, s₅, τ) | `Polyansky` (2016) · `PolyanskiFortran` (FFI) | — | — |
| Carbonyl sulfide | OCS | `XYZCoords`-style (r_CO, r_CS, α) | `Owens` / CBS+HL (2024) — 4 variants | `OCS_Owens_DMS` | — |
| Methyl fluoride | CH₃F | `RAlphaSymTau` (r, α, sym-τ) | `OwensPCCP21` (2019) · `OwensPCCP21Fortran` (FFI) | — | — |
| Formic acid | HCOOH | `Cartesian` (15 Cartesian coords) | `TewJPCA120Fortran` (FFI) | — | — |

**Coordinate conventions** (all molecules): bond lengths in Å, angles in radians.
All PES classes return energies in cm⁻¹.

---

## Coordinate transformations (H₂S)

Two learned/analytical maps q → q̃ are provided for H₂S to improve basis convergence:

| Class | Type | Description |
|-------|------|-------------|
| `H2SLinearTransformation` | Linear | Shifts by equilibrium geometry, scales by Hermite oscillator widths derived from the Tyuterev PES Hessian. Parameters stored in `params/linear_transf.npz`. |
| `H2SIResNetTransformation` | Nonlinear (iResNet) | Trained invertible residual network mapping physical coords to near-Gaussian flow coords. Inverse differentiated via the inverse function theorem (custom JAX JVP — no fixed-point unrolling). Architecture: the flax module `pyhami.core.flax_iresnet.IResNetFlow`; `config.json` and `flax_model.msgpack` are downloaded from the pinned HuggingFace repository. `trainable=True` exposes the parameters for fine-tuning. |

Both implement the `CoordinateTransformation` interface and can be passed to
`TransformedCoordinateSystem` to make KEO and PES work natively in q̃.

---

## Core

### Coordinate systems

```{eval-rst}
.. automodule:: pyhami.core.coords
   :members:
   :undoc-members:
   :show-inheritance:
```

### Kinetic energy operator

```{eval-rst}
.. automodule:: pyhami.core.keo
   :members:
   :undoc-members:
   :show-inheritance:
```

### Potential energy surface (base)

```{eval-rst}
.. automodule:: pyhami.core.pes
   :members:
   :undoc-members:
   :show-inheritance:
```

### Atomic masses

```{eval-rst}
.. automodule:: pyhami.masses
   :members:
   :undoc-members:
```

---

## H₂S — hydrogen sulfide

**Coordinates:** (r₁ [Å], r₂ [Å], α [rad]) — S–H bond lengths and H–S–H angle.

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.coords.xyz.XYZCoords
   :members:
   :show-inheritance:
```

**Coordinate transformations:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.coords.linear.H2SLinearTransformation
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.coords.iresnet.H2SIResNetTransformation
   :members:
   :show-inheritance:
```

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.pes.tyuterev.Tyuterev
   :members:
   :show-inheritance:
```

**Dipole moment surface:**

```{eval-rst}
.. automodule:: pyhami.molecules.h2s.dms.alyt2013
   :members:
   :undoc-members:
```

---

## H₂O — water

**Coordinates:** (r₁ [Å], r₂ [Å], θ [rad]) — O–H bond lengths and H–O–H angle.

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2o.pes.hot_wat.Conway
   :members:
   :show-inheritance:
```

---

## H₂O₂ — hydrogen peroxide

**Coordinates:** (r_OO [Å], r_OH1 [Å], r_OH2 [Å], α₁ [rad], α₂ [rad], τ [rad])
— O–O bond, two O–H bonds, two H–O–O angles, torsional angle.

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2o2.pes.polyansky.Polyansky
   :members:
   :show-inheritance:
```

---

## H₂CO — formaldehyde

**Coordinates:** (r_CO [Å], r_CH1 [Å], r_CH2 [Å], α₁ [rad], α₂ [rad], τ [rad])
— C=O bond, two C–H bonds, two O–C–H angles, out-of-plane angle.

```{eval-rst}
.. autoclass:: pyhami.molecules.h2co.coords.x2yz.X2YZCoords
   :members:
   :show-inheritance:
```

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2co.pes.AlRefaie.AlRefaie
   :members:
   :show-inheritance:
```

---

## HCN — hydrogen cyanide

**Coordinates:** Jacobi (r [Å], R [Å], γ [rad]) — C–N bond length, H-to-CN-CoM
distance, angle (γ=0: linear HCN, γ=π: linear CNH).

```{eval-rst}
.. autoclass:: pyhami.molecules.hcn.coords.jacobi.JacobiCoords
   :members:
   :show-inheritance:
```

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.hcn.pes.harris.Harris
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.hcn.pes.harris_ffi.HarrisFortran
   :members:
   :show-inheritance:
```

---

## NH₃ — ammonia

**Coordinates:** MORBID-style (r₁ [Å], r₂ [Å], r₃ [Å], s₄ [rad], s₅ [rad], τ [rad])
— three N–H bond lengths, two symmetry-adapted bending coordinates, umbrella angle.

```{eval-rst}
.. autoclass:: pyhami.molecules.nh3.coords_x3y.X3YCoords
   :members:
   :show-inheritance:
```

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.nh3.pes.polyansky.Polyansky
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.nh3.pes.polyansky_ffi.PolyanskiFortran
   :members:
   :show-inheritance:
```

---

## OCS — carbonyl sulfide

**Coordinates:** (r_CO [Å], r_CS [Å], α [rad]) — C=O bond, C–S bond, O–C–S angle.

**Potential energy surface** (four variants differing in basis set and geometry):

```{eval-rst}
.. automodule:: pyhami.molecules.ocs.pes.ocs_owens
   :members:
   :undoc-members:
   :show-inheritance:
```

**Dipole moment surface:**

```{eval-rst}
.. automodule:: pyhami.molecules.ocs.dms.ocs_dipole_owens
   :members:
   :undoc-members:
```

---

## CH₃F — methyl fluoride

**Coordinates:** valence (r [Å], α [rad], symmetrised torsion) via `RAlphaSymTau`.

**Potential energy surface** (`owens.py` pure-JAX, `owens.f90`/`owens_ffi.py`
Enzyme/FFI — library `libpes_ffi_ch3f_owens`):

```{eval-rst}
.. autoclass:: pyhami.molecules.ch3f.pes.owens.OwensPCCP21
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.ch3f.pes.owens_ffi.OwensPCCP21Fortran
   :members:
   :show-inheritance:
```

---

## HCOOH — formic acid

**Coordinates:** Cartesian (15 coordinates) for atoms C, H1, O1, O2, H2.

**Potential energy surface** (`tew.f90`/`tew_ffi.py` Enzyme/FFI — library
`libpes_ffi_hcooh_tew`):

```{eval-rst}
.. autoclass:: pyhami.molecules.hcooh.pes.tew_ffi.TewJPCA120Fortran
   :members:
   :show-inheritance:
```

---

## Utilities

### Hermite product basis

```{eval-rst}
.. automodule:: utils.hermite_basis
   :members:
   :undoc-members:
```

### KEO matrix assembly (fast BLAS)

```{eval-rst}
.. automodule:: utils.keo_assembly
   :members:
   :undoc-members:
```
