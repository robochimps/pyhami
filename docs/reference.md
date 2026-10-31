# API Reference

## Implemented molecules

Class names are the ones exported from `pyhami.molecules.<mol>.coords`, `.pes`
and `.dms`. Coordinate systems are shared by all molecules of the same
topology and live in `pyhami.coords`, named `<Family><Topology>[<Variant>]`
(see CONTRIBUTING.md). "Fortran" marks a Fortran/Enzyme backend, which needs the compiled
shared libraries (bundled in the pre-built wheels, or built with `build_all.sh`).
Full citations are on the [front page](index).

| Molecule | `<mol>` | Coordinates | PES | DMS | Coordinate transformations |
|----------|---------|-------------|-----|-----|----------------------------|
| Methyl fluoride CH₃F | `ch3f` | `ValenceZXY3SymTau` (r, α, symmetrised τ) | `Owens` · `OwensFortran` (Fortran) | — | — |
| Formaldehyde H₂CO | `h2co` | `ValenceZXY2` (r_CO, r_CH1, r_CH2, α₁, α₂, τ) | `AlRefaie` | — | `H2COLinearTransformation` · `H2COIResNetTransformation` |
| Water H₂O | `h2o` | `ValenceXY2` (r₁, r₂, θ) | `Conway` | — | — |
| Hydrogen peroxide H₂O₂ | `h2o2` | `ValenceX2Y2` (r_OO, r_OH1, r_OH2, α₁, α₂, τ) | `Polyansky` | — | — |
| Hydrogen sulfide H₂S | `h2s` | `ValenceXY2` (r₁, r₂, α) | `Azzam` · `AzzamFortran` (Fortran) | `Azzam` | `H2SLinearTransformation` · `H2SLinearOptTransformation` · `H2SIResNetTransformation` |
| Hydrogen cyanide HCN | `hcn` | `JacobiXYZ` (r, R, γ) | `VanMourik` · `VanMourikFortran` (Fortran) | — | `HCNIResNetTransformation` |
| Formic acid HCOOH | `hcooh` | `Cartesian` (15 Cartesian coordinates) | `TewFortran` (Fortran) | — | — |
| Ammonia NH₃ | `nh3` | `ValenceXY3Umbrella` (r₁, r₂, r₃, s₄, s₅, τ) | `Polyansky` · `PolyanskyFortran` (Fortran) | — | — |
| Carbonyl sulfide OCS | `ocs` | `ValenceXYZ` (r_CO, r_CS, α) | `Owens` · `OwensHlRef` · `OwensVqzF12Ai` · `OwensVqzF12Ref` | `Owens` | — |

**Conventions** (all molecules): bond lengths in Å, angles in radians. PES
classes return energies in cm⁻¹; DMS classes return dipoles in Debye.

---

## Coordinate transformations

A coordinate transformation is a bijection q → q̃ between a molecule's physical
internal coordinates and new coordinates in which a simple product basis
converges faster. Wrapping a coordinate system in
`TransformedCoordinateSystem(base_coords, transf)` makes the KEO, PES and DMS
work natively in q̃.

| Kind | Classes | Description |
|------|---------|-------------|
| Linear | `H2SLinearTransformation`, `H2COLinearTransformation` | q̃ = (q − b) / a with b the equilibrium geometry and a the harmonic-oscillator widths from the PES Hessian. Parameters are hard-coded in the module (`LINEAR_A`, `LINEAR_B`). |
| Linear (optimised) | `H2SLinearOptTransformation` | The same map with a and b optimised by minimising the lowest 100 vibrational energy levels. |
| iResNet | `H2SIResNetTransformation`, `H2COIResNetTransformation`, `HCNIResNetTransformation` | Pre-trained invertible residual network (normalising flow). The architecture is the flax module `pyhami.core.flax_iresnet.IResNetFlow`; `config.json` and `flax_model.msgpack` are downloaded from a pinned Hugging Face repository on first use and cached. The inverse is differentiated with the inverse function theorem, so the fixed-point iteration is never unrolled. |

Every transformation is **frozen** by default: it is an inert constant under JAX
transformations. Constructed with `trainable=True`, its parameters become pytree
leaves, so `jax.grad(loss)(transf)` returns a transformation-shaped gradient and
an optax update can be applied to the object directly.
`IResNetTransformation` additionally offers `from_pretrained` (another
repository, revision or a local directory), `from_model` (build from a config,
optionally freshly initialised) and `save_pretrained`.

---

## Core

### Coordinate systems and transformations

```{eval-rst}
.. automodule:: pyhami.core.coords
   :members:
   :undoc-members:
   :show-inheritance:
```

### Ready-to-use coordinate systems

```{eval-rst}
.. automodule:: pyhami.coords
```

```{eval-rst}
.. automodule:: pyhami.coords.valence
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: pyhami.coords.jacobi
   :members:
   :show-inheritance:
```

```{eval-rst}
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: pyhami.coords.cartesian
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.core.zmatrix.ZMatrix
   :members:
   :show-inheritance:
```

### iResNet transformations

```{eval-rst}
.. automodule:: pyhami.core.iresnet
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: pyhami.core.flax_iresnet
   :members: IResNetFlow, from_config, make_flow_fns, ift_inverse, load_config, save_config, load_variables, save_variables, init_variables, check_variables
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

### Dipole moment surface (base)

```{eval-rst}
.. automodule:: pyhami.core.dms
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

## CH₃F — methyl fluoride

**Coordinates:** valence (r [Å], α [rad], symmetrised torsions).

Class: {class}`pyhami.coords.ValenceZXY3SymTau`, masses ordered [C, F, H, H, H].

**Potential energy surface** (JAX-native and Fortran/Enzyme, library
`libpes_ffi_ch3f_owens`):

```{eval-rst}
.. autoclass:: pyhami.molecules.ch3f.pes.owens.Owens
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.ch3f.pes.owens_ffi.OwensFortran
   :members:
   :show-inheritance:
```

---

## H₂CO — formaldehyde

**Coordinates:** (r_CO [Å], r_CH1 [Å], r_CH2 [Å], α₁ [rad], α₂ [rad], τ [rad])
— C=O bond, two C–H bonds, two O–C–H angles, out-of-plane angle.

Class: {class}`pyhami.coords.ValenceZXY2`, masses ordered [C, O, H, H].

**Coordinate transformations:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2co.coords.linear.H2COLinearTransformation
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.h2co.coords.iresnet.H2COIResNetTransformation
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

## H₂O — water

**Coordinates:** (r₁ [Å], r₂ [Å], θ [rad]) — O–H bond lengths and H–O–H angle.

Class: {class}`pyhami.coords.ValenceXY2`, masses ordered [O, H, H].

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

Class: {class}`pyhami.coords.ValenceX2Y2`, masses ordered [O, O, H, H].

**Potential energy surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2o2.pes.polyansky.Polyansky
   :members:
   :show-inheritance:
```

---

## H₂S — hydrogen sulfide

**Coordinates:** (r₁ [Å], r₂ [Å], α [rad]) — S–H bond lengths and H–S–H angle.

Class: {class}`pyhami.coords.ValenceXY2`, masses ordered [S, H, H].

**Coordinate transformations:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.coords.linear.H2SLinearTransformation
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.coords.linear_opt.H2SLinearOptTransformation
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.coords.iresnet.H2SIResNetTransformation
   :members:
   :show-inheritance:
```

**Potential energy surface** (JAX-native and Fortran/Enzyme, library
`libpes_ffi_h2s_azzam`):

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.pes.azzam.Azzam
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.pes.azzam_ffi.AzzamFortran
   :members:
   :show-inheritance:
```

**Dipole moment surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.h2s.dms.azzam.Azzam
   :members:
   :show-inheritance:
```

---

## HCN — hydrogen cyanide

**Coordinates:** Jacobi (r [Å], R [Å], γ [rad]) — C–N bond length, H-to-CN-CoM
distance, angle (γ=0: linear HCN, γ=π: linear CNH).

Class: {class}`pyhami.coords.JacobiXYZ`, masses ordered [H, C, N].

**Coordinate transformation:**

```{eval-rst}
.. autoclass:: pyhami.molecules.hcn.coords.iresnet.HCNIResNetTransformation
   :members:
   :show-inheritance:
```

**Potential energy surface** (JAX-native and Fortran/Enzyme, library
`libpes_ffi_hcn_van_mourik`):

```{eval-rst}
.. autoclass:: pyhami.molecules.hcn.pes.van_mourik.VanMourik
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.hcn.pes.van_mourik_ffi.VanMourikFortran
   :members:
   :show-inheritance:
```

---

## HCOOH — formic acid

**Coordinates:** Cartesian (15 coordinates) for atoms C, H1, O1, O2, H2.

Class: {class}`pyhami.coords.Cartesian`, masses ordered [C, H, O, O, H].

**Potential energy surface** (Fortran/Enzyme only, library
`libpes_ffi_hcooh_tew`):

```{eval-rst}
.. autoclass:: pyhami.molecules.hcooh.pes.tew_ffi.TewFortran
   :members:
   :show-inheritance:
```

---

## NH₃ — ammonia

**Coordinates:** umbrella valence (r₁ [Å], r₂ [Å], r₃ [Å], s₄ [rad], s₅ [rad], τ [rad])
— three N–H bond lengths, two symmetry-adapted bending coordinates, umbrella angle.

Class: {class}`pyhami.coords.ValenceXY3Umbrella`, masses ordered [N, H, H, H].

**Potential energy surface** (JAX-native and Fortran/Enzyme, library
`libpes_ffi_nh3_polyansky`):

```{eval-rst}
.. autoclass:: pyhami.molecules.nh3.pes.polyansky.Polyansky
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.nh3.pes.polyansky_ffi.PolyanskyFortran
   :members:
   :show-inheritance:
```

---

## OCS — carbonyl sulfide

**Coordinates:** (r_CO [Å], r_CS [Å], α [rad]) — C=O bond, C–S bond, O–C–S angle.

Class: {class}`pyhami.coords.ValenceXYZ`, masses ordered [C, O, S].

**Potential energy surface** (four variants differing in level of theory and
reference geometry; `Owens` is the recommended default):

```{eval-rst}
.. autoclass:: pyhami.molecules.ocs.pes.owens.Owens
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.ocs.pes.owens.OwensHlRef
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.ocs.pes.owens.OwensVqzF12Ai
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: pyhami.molecules.ocs.pes.owens.OwensVqzF12Ref
   :show-inheritance:
```

**Dipole moment surface:**

```{eval-rst}
.. autoclass:: pyhami.molecules.ocs.dms.owens.Owens
   :members:
   :show-inheritance:
```

---

## Utilities

These helpers live in the repository's top-level `utils/` directory (used by the
examples); they are not part of the installed `pyhami` package.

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
