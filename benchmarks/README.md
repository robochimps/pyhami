# Benchmarks: vibrational spectra in normalizing-flow coordinates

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

## Running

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

## Cost of the full runs

K is the number of basis functions and N the number of quadrature points.

| Molecule | pmax | K | Grid | N | Assembly |
|---|---|---|---|---|---|
| H2S | 60 | 10 416 | 32 x 32 x 62 Gauss-Hermite | 63 488 | ~6e13 flop, minutes |
| HCN | 44 | 4 324 | 32 x 32 Gauss-Hermite x 62 Gauss-Legendre | 63 488 | ~1e13 flop, minutes |
| H2CO | 16 | 14 223 | Tasmanian Gauss-Hermite, level 40, qptotal | 6 778 525 | ~2e16 flop, many hours |

The Hamiltonian is accumulated over chunks of grid points (`--chunk`), so
memory stays at a few GB for all three (the K x K matrix itself is 0.9 GB for
H2S and 1.6 GB for H2CO).

