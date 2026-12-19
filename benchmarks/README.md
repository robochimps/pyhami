# Benchmarks

This folder holds two kinds of scripts:

* **Vibrational spectra** (`*_compute_vib_spectra.py`): check that pyhami
  reproduces published vibrational energies. A full run passes or fails.
* **Performance studies** (`perf_*.py`): measure time and memory for the two
  comparisons in the pyhami paper. They print tables and have no pass/fail
  criterion beyond an agreement check between the two methods compared.

## Vibrational spectra in normalizing-flow coordinates

These scripts check that pyhami reproduces the vibrational energies computed
with the iResNet (normalizing-flow) coordinates for H2S, HCN/HNC and H2CO, as
listed in the SI of 

> Yahya Saleh, Álvaro Fernández Corral, Emil Vogt, Armin Iske, Jochen Küpper, Andrey Yachmenev; Computing Excited States of Molecules Using Normalizing Flows. J. Chem. Theory Comput. 27 May 2025; 21 (10): 5221–5229.

| File | Contents |
|---|---|
| `data/vib_reference.json` | Masses, pmax, basis truncation weights, quadrature and the 100 target energies per molecule |
| `_vib.py` | Shared code: settings, command line, basis functions, quadrature, chunked assembly, comparison |
| `h2s_compute_vib_spectra.py` | H2S, valence coordinates, Hermite basis, Watson KEO |
| `hcn_compute_vib_spectra.py` | HCN/HNC, Jacobi coordinates, Hermite x Legendre basis, Podolsky KEO |
| `h2co_compute_vib_spectra.py` | H2CO, valence coordinates, Hermite basis, Watson KEO, Tasmanian sparse grid |
| `results/<molecule>.json` | Written by a full run: computed energies, maximum deviation, pass/fail |

### Running

From the repository root, with pyhami importable (`pip install -e .` or `PYTHONPATH=src`):

```bash
python benchmarks/h2s_compute_vib_spectra.py           # full run; exit code 1 if any of the 100 states is off
python benchmarks/h2s_compute_vib_spectra.py --smoke   # tiny basis and grid; only checks the script runs
python benchmarks/h2s_compute_vib_spectra.py --pmax 20 --nstates 30 --tol 0.05
```

A full run compares E_i - E_1 for the lowest `--nstates` states (default 100)
with the paper and fails if any differs by more than `tolerance` (0.01 cm^-1,
the rounding of the table) unless `--tol` is given.

H2CO needs `pip install Tasmanian` for its sparse grid.

### Cost of the full runs

K is the number of basis functions and N the number of quadrature points.

| Molecule | pmax | K | Grid | N | Assembly |
|---|---|---|---|---|---|
| H2S | 60 | 10 416 | 32 x 32 x 62 Gauss-Hermite | 63 488 | ~6e13 flop, minutes |
| HCN | 44 | 4 324 | 32 x 32 Gauss-Hermite x 62 Gauss-Legendre | 63 488 | ~1e13 flop, minutes |
| H2CO | 16 | 14 223 | Tasmanian Gauss-Hermite, level 40, qptotal | 6 778 525 | ~2e16 flop, many hours |

The Hamiltonian is accumulated over chunks of grid points (`--chunk`), so
memory stays at a few GB for all three (the K x K matrix itself is 0.9 GB for
H2S and 1.6 GB for H2CO).

## Performance studies

Both scripts run every configuration (molecule and method) in its own
subprocess. Peak memory is read from the process's maximum resident set size
(`ru_maxrss`), and a separate process keeps one configuration's high-water mark
from leaking into the next. Times are the median of `--reps` repeated batched
calls with compilation excluded; compilation time is reported separately. The
results are printed as a table, and no files are written.

| File | Compares | Molecules |
|---|---|---|
| `perf_pes_fortran_vs_jax.py` | JAX-native and Fortran/Enzyme implementations of the same potential energy surface (PES) | H2S (Azzam), HCN (VanMourik), NH3 (Polyansky), CH3F (Owens) |
| `perf_keo_ad_vs_manual.py` | Kinetic energy operator (KEO) in iResNet coordinates, by automatic differentiation (AD) or by the manual chain rule | H2S, H2CO |

### `perf_pes_fortran_vs_jax.py`

For each molecule the script evaluates both backends on random geometries
around equilibrium and reports:

* agreement: the maximum absolute differences of energies and gradients between
  the two backends, over `--n-check` geometries (default 2000);
* time per geometry for the energy and for its gradient, from a
  `jax.jit(jax.vmap(...))` call on `--batch` geometries (default 1000);
* compilation time for the energy plus the gradient, and the increase of the
  peak resident set size.

It needs the Fortran shared libraries built by `build_all.sh` for the current
platform.

```bash
python benchmarks/perf_pes_fortran_vs_jax.py
python benchmarks/perf_pes_fortran_vs_jax.py --molecules h2s nh3 --batch 10000
```

### `perf_keo_ad_vs_manual.py`

The KEO is needed in flow coordinates q̃ = f(q), where q are the base
(valence) coordinates and f is the trained iResNet. Two routes are timed:

* **AD**: pyhami composes f with the base coordinate system
  (`TransformedCoordinateSystem`) and JAX differentiates through the whole map.
  Output per point: the G-matrix G̃(q̃) and the pseudopotential Ũ(q̃).
* **Manual**: map back, q = f⁻¹(q̃); evaluate the G-matrix G(q) and the
  pseudopotential U(q) in the base coordinates; then transform with the flow's
  Jacobian J = ∂q̃/∂q and the gradient ∇ ln|det J|. This gives the four tensors
  of the Watson-form kinetic matrix element: J G Jᵀ, ½ J G ∇ln|det J|,
  ½ ∇ln|det J|ᵀ G Jᵀ and ¼ ∇ln|det J|ᵀ G ∇ln|det J|.

The script checks that G̃ from AD equals J G Jᵀ from the manual route at every
point, and reports per molecule the time per geometry, compilation time and
memory of each route, and the manual/AD ratios. The agreement of the full
Hamiltonians from both routes is tested in `tests/test_keo_ad_vs_chain_rule.py`.

The trained flows are downloaded from HuggingFace on first use. The default
batch is 32 geometries, because compiling the batched Watson pseudopotential
becomes very slow above about 32 points for 6 degrees of freedom.

```bash
python benchmarks/perf_keo_ad_vs_manual.py
python benchmarks/perf_keo_ad_vs_manual.py --molecules h2s --reps 10
```
