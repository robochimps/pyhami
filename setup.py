"""setup.py — Fortran+Enzyme build integration.

This file exists alongside pyproject.toml to do two things that
pyproject.toml cannot do on its own:

1. Run build_all.sh automatically when `python -m build --wheel` is called,
   so that the Fortran shared libraries (.dylib / .so) are compiled before
   they are packaged.

2. Force a platform-specific wheel tag (e.g. macosx_11_0_arm64) even though
   we have no Python C extensions.  Without this setuptools would produce a
   `py3-none-any` wheel that silently contains platform-specific binaries.
   The tag is set to `py3-none-<platform>` (Python-version-agnostic) because
   the shared libraries do not use the Python C API.

Usage
-----
Normal wheel build (runs build_all.sh automatically):

    python -m build --wheel

Skip the Fortran build (e.g. you already ran build_all.sh manually):

    SKIP_FORTRAN_BUILD=1 python -m build --wheel

Required environment variables (same as build_all.sh):

    LLVM_BIN   — directory containing opt, llvm-link, clang, clang++
    FLANG_BIN  — directory containing flang (or flang-new)
    ENZYME_SO  — path to LLVMEnzyme-*.{dylib,so}
    FORTRAN_RT — path to libflang_rt.runtime.{dylib,so}

On macOS with Homebrew these can be derived automatically:

    export LLVM_BIN=$(brew --prefix llvm)/bin
    export FLANG_BIN=$(brew --prefix flang)/bin
    export ENZYME_SO=$(ls $(brew --prefix enzyme)/lib/LLVMEnzyme-*.dylib | head -1)
    export FORTRAN_RT=$(ls $(brew --prefix flang)/lib/libflang_rt.runtime.dylib | head -1)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


# ---------------------------------------------------------------------------
# Step 1: force a platform-specific wheel tag
# ---------------------------------------------------------------------------

class BinaryDistribution(Distribution):
    """Mark the distribution as platform-specific.

    setuptools produces a ``py3-none-any`` wheel for packages with no C
    extensions.  Returning True from ``has_ext_modules`` makes it use the
    correct platform tag instead (e.g. ``macosx_11_0_arm64``).
    """

    def has_ext_modules(self) -> bool:  # type: ignore[override]
        return True


# ---------------------------------------------------------------------------
# Step 2: override wheel tag to py3-none-<platform>
#
# has_ext_modules=True alone produces cpXY-cpXY-<platform>, which ties the
# wheel to a specific CPython version.  Our .dylib files don't use the Python
# C API at all, so they work with any Python 3.x.  Override get_tag() to
# strip the version constraint.
# ---------------------------------------------------------------------------

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel  # type: ignore

    class bdist_wheel(_bdist_wheel):  # noqa: N801
        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    _wheel_cmdclass: dict = {"bdist_wheel": bdist_wheel}

except ImportError:
    # wheel not installed — bdist_wheel won't be called anyway
    _wheel_cmdclass = {}


# ---------------------------------------------------------------------------
# Step 3: run build_all.sh as part of the normal Python build step
# ---------------------------------------------------------------------------

class BuildPyWithFortran(build_py):
    """build_py subclass that compiles Fortran libraries first."""

    def run(self) -> None:
        if os.environ.get("SKIP_FORTRAN_BUILD", "0") == "1":
            print("SKIP_FORTRAN_BUILD=1 — skipping build_all.sh")
        else:
            repo_root = Path(__file__).parent
            script = repo_root / "build_all.sh"
            if not script.exists():
                raise FileNotFoundError(
                    f"build_all.sh not found at {script}.\n"
                    "Clone the full repository before building the wheel."
                )
            print("=" * 64)
            print("  pyhami: running build_all.sh to compile Fortran libs")
            print("=" * 64)
            try:
                subprocess.check_call(
                    ["bash", str(script)],
                    cwd=str(repo_root),
                )
            except subprocess.CalledProcessError as exc:
                print(
                    "\nERROR: build_all.sh failed.\n"
                    "Make sure LLVM_BIN, FLANG_BIN, ENZYME_SO, and FORTRAN_RT\n"
                    "are set correctly.  See setup.py docstring for details.",
                    file=sys.stderr,
                )
                raise SystemExit(exc.returncode) from exc

        super().run()


# ---------------------------------------------------------------------------
# setup() — metadata lives in pyproject.toml; only build hooks here
# ---------------------------------------------------------------------------

setup(
    distclass=BinaryDistribution,
    cmdclass={
        "build_py": BuildPyWithFortran,
        **_wheel_cmdclass,
    },
)
