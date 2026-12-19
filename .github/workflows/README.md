# Workflows

| Workflow | Runs on | What it does |
|---|---|---|
| `test.yml` | every pull request, every push to `main` | Runs the whole test suite (`tests/`) from the source checkout on Python 3.12, 3.13 and 3.14. |
| `build_wheels_linux.yml` | `v*` tags; pull requests that touch the Fortran PESs, `src/pyhami/core/`, the build scripts or this workflow; manual | Builds the Fortran libraries and the Linux x86_64 wheel, tests the wheel, and on a tag publishes it to TestPyPI. |
| `build_wheels_macos.yml` | `v*` tags; manual | The same for macOS arm64. |

## `test.yml`

No Fortran is compiled here, so the tests that need the compiled libraries
(`tests/test_fortran_vs_jax.py`) skip themselves. Dependencies are read from
`pyproject.toml`. The iResNet weights downloaded from HuggingFace are cached
between runs; the cache is renewed when a pinned model revision changes.

## Wheel workflows

Each runs three jobs:

1. **build**: compiles the Fortran PESs with LLVM, flang and Enzyme
   (`bash build_all.sh`) and packages them into a wheel. On Linux the
   toolchain comes from nixpkgs, pinned to one commit in the workflow; to
   update the toolchain, change that commit. On macOS it comes from Homebrew
   (current versions).
2. **test**: installs the wheel into a fresh environment and runs
   `tests/test_fortran_vs_jax.py` against it, with `PYHAMI_REQUIRE_FORTRAN=1`
   so a missing library fails instead of skipping. This checks what `test.yml`
   cannot: that the wheel contains the libraries, that they load on a clean
   machine, and that the Enzyme gradients are right.
3. **publish**: only on a pushed `v*` tag. Uploads the wheel to TestPyPI
   through trusted publishing (no token stored). Manual runs never publish.

The wheels are built with Python 3.12 and work for any Python 3 version the
package supports (`py3-none-<platform>`).

## Releasing

Bump `version` in `pyproject.toml`, then push a tag:

```bash
git tag v0.0.7 && git push origin v0.0.7
```
