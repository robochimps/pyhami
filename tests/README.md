# Tests

Every file here is a pytest test module (`test_*.py`). Performance studies
live in `benchmarks/performance/`, not here; see [Moved out](#moved-out) below.

## Running

From the repository root:

```bash
PYTHONPATH=src pytest tests                          # everything
PYTHONPATH=src pytest tests/test_frames.py -v        # one file
PYTHONPATH=src pytest tests -k "h2s and not hcn"     # by name
```

`test_keo_ad_vs_chain_rule.py` imports `utils.hermite_basis` from the repository
root. pytest puts the root on `sys.path` because `tests/` is a package, so this
works when pytest is run from a checkout. It does not work against an installed
wheel alone.

## What each file checks

**Tests** is the number of collected test items (after parametrization).
**Needs** lists anything beyond the core dependencies: *Fortran* means the
compiled XLA FFI libraries `src/pyhami/build/libpes_ffi_*` (built by
`bash build_all.sh`); *network* means downloading iResNet weights from
HuggingFace. Those tests skip themselves when the requirement is missing.
**Time** is the total wall time measured on a 2-core x86-64 Linux CPU with
JAX 0.12.1 (December 2026), including JIT compilation.

### Package layout and conventions (static, fast)

| File | Tests | Needs | Time | Checks |
|---|---:|---|---:|---|
| `test_structure.py` | 29 | — | <1 s | Every molecule with a `pes/` or `dms/` package has a `coords/` package. Every exported coordinate system implements `to_cartesian`. Every surface's `_coord_system_type` is exported by its own molecule's `coords/`. Enforces the co-location rule in CONTRIBUTING.md. |
| `test_coord_naming.py` | 80 | — | 1 s | `pyhami.coords` exports only topology modules (`xy2`, `xyz`, `xy3`, …). Class names follow the naming scheme and subclass their topology base. Metadata (coordinate names, units, number of degrees of freedom) is consistent. A wrong number of masses raises. Transformed and framed systems keep the metadata. Old class and module names are gone. The docs list every molecule. |
| `test_fortran_lint.py` | 11 | — | <1 s | Static lint of the Fortran PES sources, no compiler: each surface exposes the unified ABI `subroutine poten(x, f)`, and the active path avoids Enzyme-hostile constructs (I/O, `trim`, `select case`, …). |
| `test_fortran_lib_naming.py` | 6 | — | <1 s | The library name hard-coded in each `*_ffi.py` wrapper matches an existing Fortran surface (`pes/<surface>.f90` ↔ `<Surface>Fortran` ↔ `libpes_ffi_<mol>_<surface>`). |

### Coordinate systems, frames and transformations

| File | Tests | Needs | Time | Checks |
|---|---:|---|---:|---|
| `test_frames.py` | 78 | `vibrojet` (optional, 3 tests) | 288 s | Eckart and principal-axis (PAS) frames: the frame conditions hold (centre of mass, Eckart conditions, diagonal inertia tensor, proper rotations); PAS refuses symmetric tops and Eckart refuses linear references; the vibrational G-matrix block, det g and the pseudopotential are frame-invariant (J = 0); first to third derivatives against finite differences, forward vs reverse mode and Taylor mode (`jet`); the Eckart solvers agree; vibration-rotation coupling vanishes at the Eckart reference; `jit`/`vmap`; composition with transformed coordinates. Three tests compare against the `vibrojet` reference implementation when it is installed. |
| `test_zmatrix.py` | 17 | — | 84 s | `ZMatrix` and `CoordinateChange`: input validation, names and units, placement conventions and the IUPAC dihedral sign, geometry reproduces q, round trip, agreement with the hand-written H2S/H2O2/H2CO classes (same geometry; G-matrix transforms as G_z = J G J^T), derivatives against finite differences, `jit`/`vmap`, use inside a frame, a PES evaluated in a new Z-matrix. |
| `test_transformed_keo.py` | 7 | — | 7 s | H2S PES and kinetic energy operator (KEO) built on a `TransformedCoordinateSystem` (linear transformation): forward/inverse round trip; a PES accepts a transformed system of the right base, rejects a wrong base and is unchanged on the base; PES values agree between the two routes; `jit`/`vmap`/`grad`; KEO in transformed coordinates. |
| `test_surface_transform_binding.py` | 6 | — | <1 s | A surface on a transformed coordinate system applies the inverse transform exactly once, including when a subclass overrides `__call__` and calls `super().__call__` (the `FortranPES` pattern). `rebind` matches construction, does not call `__init__`, and rebinds back to plain coordinates. |
| `test_trainable_linear_coords.py` | 10 | — | 3 s | Trainable linear transformations as pytrees: the frozen path reproduces recorded values bit for bit; frozen and trainable paths agree bit for bit; only `trainable=True` exposes parameters as leaves; `unflatten` does not call `__init__`; an optax update round-trips; the transformation survives `jit` as an argument. |
| `test_trainable_transformations.py` | 42 | network (3 tests) | 18 s | The trainable-transformation contract for every published transformation (linear: H2S, H2CO; iResNet: H2S, H2CO, HCN): frozen by default and inert under JAX, parameters exposed as leaves when trainable, frozen and trainable agree bit for bit, round trip, optax update. For iResNet: repository pinned to a commit hash, inverse derivatives against finite differences, `save_pretrained`/`from_pretrained` round trip, config validation. Most tests use randomly initialised flows offline; three load the pretrained checkpoints and skip when HuggingFace is unreachable. |

### Surfaces and Hamiltonians

| File | Tests | Needs | Time | Checks |
|---|---:|---|---:|---|
| `test_sanity.py` | 37 | — | 269 s | Smoke tests: public classes import; H2S (Azzam) and HCN (VanMourik) PES are finite near equilibrium with gradients of the right shape; H2S and HCN G-matrices are finite, square and symmetric; the H2S linear transformation round-trips; a transformed PES agrees with the base PES; Hessians and second derivatives through `jax`. The HCN tests account for most of the time (see [Known issues](#known-issues)). |
| `test_dms_frames.py` | 15 | — | 34 s | Dipole moment surfaces (H2S Azzam, OCS Owens) in molecule-fixed frames: values on plain and transformed valence coordinates reproduce recorded values; the dipole rotates with the frame; Eckart rotation is non-trivial; the dipole in a frame matches the frame's Cartesians; rebinding to a frame and back; `jit`/`vmap`/`jacobian` in the Eckart frame; frame-unaware surfaces refuse a frame; wrong layouts raise. |
| `test_keo_ad_vs_chain_rule.py` | 3 | — | 29 s | H2S vibrational Hamiltonian matrix in iResNet flow coordinates (random flow, 30 Hermite basis functions), built two ways: AD through `TransformedCoordinateSystem` vs the explicit chain rule with the flow Jacobian. Podolsky form: matrices agree to 1e-12 relative. Watson form: agree to 1e-10 relative. Watson vs Podolsky energy levels agree to 1e-6 cm⁻¹. |
| `test_fortran_vs_jax.py` | 8 | Fortran | not measured | For H2S, HCN, NH3 and CH3F: energies and gradients of the JAX-native and Fortran/Enzyme surfaces agree on 256 sampled geometries. The gradient check compares JAX autodiff with Enzyme. On the JAX side alone, the HCN gradient takes about 100 s to trace on the machine above. |
| `test_h2s_fortran_trainable.py` | 3 | Fortran | not measured | H2S under a trainable linear transformation: values, gradients with respect to q, and gradients of a loss with respect to the transformation parameters agree between the JAX and Fortran backends. |

**Total:** 335 tests, about 12 minutes on the machine above.

## Current status

Full run on the machine above (December 2026): **308 passed, 19 skipped,
8 failed**. All eight failures were already there before the test refactor;
none involves a file added or renamed in it. They went unnoticed because CI runs
only `test_structure.py` and `test_fortran_lint.py`.

### Known issues

| Test | Failure | Likely cause |
|---|---|---|
| `test_sanity.py::TestHCNPES::test_energy_near_equilibrium` | E = 31630 cm⁻¹ at the "equilibrium" geometry | The fixture puts the Jacobi angle at γ = π/2. In the VanMourik convention γ = 0 is linear H-CN, so π/2 is far from the minimum. |
| `test_sanity.py::TestJAXCompatibility::test_hcn_hessian_positive_diagonal` | Negative Hessian diagonal | Same fixture: at γ = π/2 the angle is not at a minimum. This test also takes 143 s. |
| `test_sanity.py::TestH2SKEO::test_gmat_shape`, `::test_vmap` | G-matrix shape (9, 9), expected (3, 3) | `KEO.Gmat` now returns the full vibration-rotation-translation matrix; the vibrational block is `[:3, :3]`. Stale assertion. |
| `test_trainable_linear_coords.py::test_frozen_path_unchanged` (×2), `::test_trainable_transform_survives_jit_as_an_argument` | `G[0, 0]` off by about 0.1 % | The recorded reference values predate the correction of the sulphur mass in `pyhami.masses` (33S → 32S). The forward and inverse transformations still match bit for bit. |
| `test_frames.py::test_taylor_mode_matches_nested_forward_mode` | Second-order Taylor coefficient off by up to 13 % | Depends on the JAX version: passes with JAX 0.6.2, fails with 0.12.1. `pyproject.toml` does not pin JAX. |

### Skips

- Fortran libraries not built: all 8 of `test_fortran_vs_jax.py` and all 3 of
  `test_h2s_fortran_trainable.py`.
- HuggingFace unreachable: 3 pretrained-checkpoint tests in
  `test_trainable_transformations.py`.
- `vibrojet` not installed: 3 tests in `test_frames.py`.
- By design: `test_frames.py::test_inverse_unchanged` for H2CO and H2O2,
  whose base coordinate systems have no `inverse()`.

### Overlap

`test_sanity.py::TestTransformedPES` and three tests in
`test_transformed_keo.py` check the same three things: a transformed PES is
accepted, a wrong base is rejected, and the energies agree.

## Requirements summary

The table below groups the tests by what they need. Its purpose is to inform
the decision on pytest markers.

| Requirement | Files (tests) | Behaviour when missing |
|---|---|---|
| Nothing beyond core dependencies, under 10 s per test | most of the suite | — |
| Compiled Fortran libraries | `test_fortran_vs_jax.py` (8), `test_h2s_fortran_trainable.py` (3) | skip, each file with its own check |
| Network (HuggingFace) | `test_trainable_transformations.py` (3) | skip |
| Optional package `vibrojet` | `test_frames.py` (3) | skip (`importorskip`) |
| More than 10 s per test on the machine above | `test_frames.py` (10), `test_sanity.py` (4), `test_zmatrix.py` (3), `test_keo_ad_vs_chain_rule.py` (1 fixture), `test_trainable_transformations.py` (1) | — |

## Moved out

`perf_keo_ad_vs_manual.py` and `perf_pes_fortran_vs_jax.py` are now in
`benchmarks/performance/`. They are the performance studies for the paper:
wall time and peak memory of the KEO in optimized coordinates (AD vs chain
rule), and of the JAX-native vs Fortran PESs. They print results and assert
nothing.
