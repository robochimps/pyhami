# Workflows

| Workflow | Runs on | What it does |
|---|---|---|
| `test.yml` | every pull request, every push to `main`; called by `release.yml` | Runs the whole test suite (`tests/`) from the source checkout on Python 3.12, 3.13 and 3.14. |
| `build_wheels_linux.yml` | pull requests that touch the Fortran PESs, `src/pyhami/core/`, the build scripts or this workflow; manual; called by `release.yml` | Builds the Fortran libraries and the Linux x86_64 wheel and tests the wheel. Never publishes. |
| `build_wheels_macos.yml` | manual; called by `release.yml` | The same for macOS arm64. |
| `release.yml` | `v*` tags | Runs the three workflows above and, only if all pass, publishes both wheels together to PyPI. |

## `test.yml`

No Fortran is compiled here, so the tests that need the compiled libraries
(`tests/test_fortran_vs_jax.py`) skip themselves. Dependencies are read from
`pyproject.toml`. The iResNet weights downloaded from HuggingFace are cached
between runs; the cache is renewed when a pinned model revision changes.

## Wheel workflows

Each runs two jobs:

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

The wheels are built with Python 3.12 and work for any Python 3 version the
package supports (`py3-none-<platform>`).

## `release.yml`

On a pushed `v*` tag:

1. builds and tests both wheels (the two wheel workflows) and runs the full
   test suite (`test.yml`), all in parallel;
2. **publish-pypi**, only if all of that passed: checks that both wheels are
   present and carry the tag's version, then uploads them to PyPI. It runs in
   the `pypi` environment, which requires a maintainer's approval.

Uploads use trusted publishing (no token stored). On PyPI the trusted
publisher is `release.yml` with the environment `pypi`. A TestPyPI upload job
is kept, commented out, in `release.yml`.

### One-time setup

- **GitHub:** Settings → Environments → create `pypi`. Under "Required
  reviewers" add the maintainers who may approve a release, and under
  "Deployment branches and tags" allow only the tag pattern `v*`.
- **PyPI:** in the project's Publishing settings, add a trusted publisher with
  owner `robochimps`, repository `pyhami`, workflow `release.yml` and
  environment `pypi`. No API token or GitHub secret is needed.

## Releasing

Bump `version` in `pyproject.toml`, merge to `main`, then push a tag with the
same version:

```bash
git tag v0.1.0 && git push origin v0.1.0
```

Approve the `publish-pypi` job in the Actions tab.
