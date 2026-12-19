# Examples

Short scripts that show how to use pyhami. Run them from the repository root:

```bash
python examples/<script>.py
```

| Script | What it shows |
|---|---|
| `h2s_zmatrix_coordinates.py` | Describes H2S with a Z-matrix and uses `CoordinateChange` to evaluate the Azzam PES and the KEO in those coordinates. Checks that the harmonic frequencies (Wilson's GF method) match those in valence coordinates. |
| `h2co_compute_lin_params.py` | Computes the shift and scale parameters of the H2CO linear coordinate transformation from the equilibrium geometry of the AlRefaie PES, the G-matrix and the Hessian. |
| `h2s_compute_rovib_spectra.py` | Rovibrational energy levels of H2S for any J, in iResNet flow coordinates with the Podolsky form of the KEO. Optional arguments: `J` (default 1) and the molecule-fixed frame, `eckart` (default), `pas` or `bisector`, e.g. `python examples/h2s_compute_rovib_spectra.py 2 pas`. |
| `d2s_train_lin_params.py` | Trains the parameters of a linear coordinate transformation by minimising the sum of the lowest vibrational energy levels. |
| `d2s_train_nlin_params.py` | Fine-tunes the pretrained H2S iResNet coordinate transformation for D2S in the same way, with the Podolsky form of the KEO. |

Notes:

- `h2s_compute_rovib_spectra.py` and `d2s_train_nlin_params.py` download the
  pretrained H2S iResNet from HuggingFace on first use.
- The two training scripts use the JAX-native PES by default. Set
  `PES_BACKEND = "fortran"` in the script to use the Fortran/Enzyme PES
  instead (needs `bash build_all.sh`).
- `--smoke` runs the three slow scripts with a tiny basis, quadrature grid and
  number of epochs, only to check that they work. `tests/test_examples.py`
  runs all examples this way.
