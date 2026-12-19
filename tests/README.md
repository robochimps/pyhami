# Tests

Every file here is a pytest test module (`test_*.py`).

## Running

From the repository root:

```bash
PYTHONPATH=src pytest tests                          # everything
PYTHONPATH=src pytest tests/test_frames.py -v        # one file
PYTHONPATH=src pytest tests -k "h2s and not hcn"     # by name
```

Some tests skip themselves when a requirement is missing: the Fortran
comparisons need the compiled XLA FFI libraries `src/pyhami/build/libpes_ffi_*`
(built by `bash build_all.sh`), and the pretrained-checkpoint tests and
benchmark smoke runs need network access to HuggingFace on first use.

## What each file checks

**Tests** is the number of collected test items (after parametrization).

### Layout, conventions and smoke runs

Checks that nothing basic is broken: the package layout and naming rules hold,
the Fortran sources and wrappers are consistent, and the benchmark scripts
and examples still run against the current API. No numerical results are compared, except
for the consistency of the reference data file.

| File | Tests | Checks |
|---|---:|---|
| `test_structure.py` | 29 | Every molecule with a `pes/` or `dms/` package has a `coords/` package. Every exported coordinate system implements `to_cartesian`. Every surface's `_coord_system_type` is exported by its own molecule's `coords/`. Enforces the co-location rule in CONTRIBUTING.md. |
| `test_fortran_lint.py` | 11 | Static lint of the Fortran PES sources, no compiler: each surface exposes the unified ABI `subroutine poten(x, f)`, and the active path avoids Enzyme-hostile constructs (I/O, `trim`, `select case`, …). |
| `test_fortran_lib_naming.py` | 6 | The library name hard-coded in each `*_ffi.py` wrapper matches an existing Fortran surface (`pes/<surface>.f90` ↔ `<Surface>Fortran` ↔ `libpes_ffi_<mol>_<surface>`). |
| `test_benchmarks.py` | 4 | `benchmarks/data/vib_reference.json` is consistent (100 energies per molecule, starting at 0 and sorted; masses for every atom; one weight per basis coordinate). Each vibrational-spectrum script in `benchmarks/` (H2S, HCN, H2CO) runs with `--smoke` (tiny basis and grid) and finishes; energies are not compared. |
| `test_examples.py` | 6 | Every script in `examples/` is listed in the test. Each one runs to completion: `d2s_train_lin_params.py`, `d2s_train_nlin_params.py` and `h2s_compute_rovib_spectra.py` with `--smoke` (small basis and quadrature grid, two training epochs), the others unchanged. Results are not compared. The two iResNet examples need HuggingFace on first use. |

### Numerical correctness

Checks that coordinate systems, frames, transformations and surfaces compute
the right numbers: identities that must hold exactly, agreement with finite
differences or with an independent implementation, and recorded reference
values.

| File | Tests | Checks |
|---|---:|---|
| `test_frames.py` | 75 | Eckart and principal-axis (PAS) frames: the frame conditions hold (centre of mass, Eckart conditions, diagonal inertia tensor, proper rotations); PAS refuses symmetric tops and Eckart refuses linear references; the vibrational G-matrix block, det g and the pseudopotential are frame-invariant (J = 0); first to third derivatives against finite differences, forward vs reverse mode and Taylor mode (`jet`); the Eckart solvers agree; vibration-rotation coupling vanishes at the Eckart reference; `jit`/`vmap`; composition with transformed coordinates. |
| `test_zmatrix.py` | 17 | `ZMatrix` and `CoordinateChange`: input validation, names and units, placement conventions and the IUPAC dihedral sign, geometry reproduces q, round trip, agreement with the hand-written H2S/H2O2/H2CO classes (same geometry; G-matrix transforms as G_z = J G J^T), derivatives against finite differences, `jit`/`vmap`, use inside a frame, a PES evaluated in a new Z-matrix. |
| `test_transformed_keo.py` | 7 | H2S PES and kinetic energy operator (KEO) built on a `TransformedCoordinateSystem` (linear transformation): forward/inverse round trip; a PES accepts a transformed system of the right base, rejects a wrong base and is unchanged on the base; PES values agree between the two routes; `jit`/`vmap`/`grad`; KEO in transformed coordinates. |
| `test_surface_transform_binding.py` | 6 | A surface on a transformed coordinate system applies the inverse transform exactly once, including when a subclass overrides `__call__` and calls `super().__call__` (the `FortranPES` pattern). `rebind` matches construction, does not call `__init__`, and rebinds back to plain coordinates. |
| `test_trainable_linear_coords.py` | 8 | Trainable linear transformations as pytrees: frozen and trainable paths agree bit for bit; only `trainable=True` exposes parameters as leaves; `unflatten` does not call `__init__`; an optax update round-trips; the transformation survives `jit` as an argument. |
| `test_trainable_transformations.py` | 42 | The trainable-transformation contract for every published transformation (linear: H2S, H2CO; iResNet: H2S, H2CO, HCN): frozen by default and inert under JAX, parameters exposed as leaves when trainable, frozen and trainable agree bit for bit, round trip, optax update. For iResNet: repository pinned to a commit hash, inverse derivatives against finite differences, `save_pretrained`/`from_pretrained` round trip, config validation. Most tests use randomly initialised flows offline; three load the pretrained checkpoints and skip when HuggingFace is unreachable. |
| `test_dms_frames.py` | 15 | Dipole moment surfaces (H2S Azzam, OCS Owens) in molecule-fixed frames: values on plain and transformed valence coordinates reproduce recorded values; the dipole rotates with the frame; Eckart rotation is non-trivial; the dipole in a frame matches the frame's Cartesians; rebinding to a frame and back; `jit`/`vmap`/`jacobian` in the Eckart frame; frame-unaware surfaces refuse a frame; wrong layouts raise. |
| `test_fortran_vs_jax.py` | 9 | For H2S, HCN, NH3 and CH3F: energies and gradients of the JAX-native and Fortran/Enzyme surfaces agree on 256 sampled geometries. The gradient check compares JAX autodiff with Enzyme. For HCOOH, which has only a Fortran surface: it loads and gives a finite energy and gradient. Skips a molecule whose Fortran library is not built, unless `PYHAMI_REQUIRE_FORTRAN=1` is set (as in the wheel workflows), in which case that is a failure. |

**Total:** 235 tests.

`test_frames.py::test_inverse_unchanged` skips for H2CO and H2O2 by design:
their base coordinate systems have no `inverse()`.
