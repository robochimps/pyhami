# pyhami
Python package for computing differentiable molecular kinetic energy operators and potential
energy surfaces in arbitrary coordinates. The kinetic energy operator is constructed
using JAX for automatic differentiation and just-in-time compilation, enabling
efficient and accurate computations in various coordinate systems. Potential energy
surfaces for various molecules are implemented either as pure Python functions or as
interfaces to external Fortran code. Fortran PESs are differentiated at the LLVM level
using the [Enzyme](https://github.com/EnzymeAD/enzyme) plugin, which enables efficient
and accurate differentiation of Fortran code without any hand-written derivatives.

## Installation

pyhami requires Python 3.8 or higher. While the package is in early development,
it is available on TestPyPI:

```console
pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  pyhami
```

The `--extra-index-url` flag is needed so that dependencies such as `jax` and `numpy`
are fetched from the main PyPI index.

Pre-built wheels are provided for **macOS arm64** and **Linux x86_64**.
Other platforms are not yet supported.

## Supported molecules

| Molecule | PES class | Source |
|----------|-----------|--------|
| H₂S | `Tyuterev` | Tyuterev et al. (Fortran) |
| HCN | `HarrisFortran` | Harris et al. (Fortran) |
| NH₃ | `Polyansky` | Polyansky et al. (Fortran) |

## Examples

Examples are provided in the
[examples](https://github.com/robochimps/pyhami/tree/main/examples) directory.

## Authors and acknowledgment

Yahya Saleh, Álvaro Fernández Corral, Emil Vogt, Andrey Yachmenev.

## License

See [LICENSE](https://github.com/robochimps/pyhami/blob/main/LICENSE.txt).

## Citation
If you use pyhami in your research, please cite the following paper:

```bibtex
@article{saleh2024pyhami,
  title={pyhami: A Python package for differentiable molecular kinetic energy operators and potential energy surfaces},
  author={Saleh, Yahya and Fernández Corral, Álvaro and Vogt, Emil and Yachmenev, Andrey},
  journal={TBA},
  volume={XX},
  number={XX},
  pages={XXXX},
  year={XXX},
  publisher={XXX}
}
```
