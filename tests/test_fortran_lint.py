"""Static lint for pyhami Fortran PES sources — runs as part of the test suite.

No compiler required.  For every ``src/pyhami/molecules/<mol>/pes/*.{f,f90}``
(and every ``pes/<surface>/*.{f,f90}`` belonging to a multi-file surface) this
checks, *without building*, the mistakes that would otherwise only surface when
the Enzyme/FFI toolchain runs in CI:

  • missing unified ABI            — each *surface* must expose `subroutine poten(x, f)`
  • Enzyme-hostile constructs      — I/O, trim()/select case(trim(...)), stop
  • single-precision float literals — e.g. `1.5` or `1.5E0` instead of `1.5D0`
  • mutable global state           — common blocks / save (reported as warnings)

The construct/float checks apply to *every* source file (module helpers
included).  The ABI check is per *surface*: a single-file surface is its own
source; a multi-file surface lives in ``pes/<surface>/`` and need only expose
``poten`` from one of its files (the others are module helpers).

Hard errors fail the test; warnings are printed but do not fail.  This lets
contributors catch the common Fortran problems with a plain ``pytest`` run,
before they have (or need) LLVM/flang/Enzyme installed.

Run from the repo root::

    PYTHONPATH=src pytest tests/test_fortran_lint.py -v
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MOLECULES = REPO / "src" / "pyhami" / "molecules"

# (regex, message) — matched against the code part of each non-comment line.
ERROR_PATTERNS = [
    (re.compile(r"\b(write|print|read|open|close)\b\s*\(", re.I), "I/O statement"),
    (re.compile(r"\bformat\b\s*\(", re.I), "FORMAT statement"),
    (re.compile(r"\bselect\s+case\s*\(\s*trim\s*\(", re.I), "select case(trim(...))"),
    (re.compile(r"\btrim\s*\(", re.I), "trim() string handling"),
    (re.compile(r"\bstop\b", re.I), "stop statement"),
]
WARN_PATTERNS = [
    (re.compile(r"\bcommon\b\s*/", re.I), "COMMON block (mutable global state)"),
    (re.compile(r"^\s*save\b", re.I), "SAVE variable (mutable global state)"),
]
# float literal not in D/E exponent form and without a kind suffix (_ark, _8…)
FLOAT_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![dDeE\d_])")
ABI_RE = re.compile(r"^\s*subroutine\s+poten\s*\(\s*\w+\s*,\s*\w+\s*\)", re.I)


def _code_part(line: str) -> str:
    """Return the code portion of a Fortran line, or '' if it is a comment."""
    if re.match(r"^[cC*]", line):          # fixed-form full-line comment
        return ""
    if re.match(r"^\s*!", line):           # free-form / inline comment line
        return ""
    return line.split("!", 1)[0]           # strip trailing inline comment


def lint_file(path: Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) of Enzyme-hostile constructs in one source."""
    errors: list[str] = []
    warnings: list[str] = []
    for n, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        code = _code_part(raw)
        if not code.strip():
            continue
        for rx, msg in ERROR_PATTERNS:
            if rx.search(code):
                errors.append(f"{path.name}:{n}: {msg} on the active path → Enzyme will fail")
        for rx, msg in WARN_PATTERNS:
            if rx.search(code):
                warnings.append(f"{path.name}:{n}: {msg}")
        if FLOAT_RE.search(code):
            warnings.append(
                f"{path.name}:{n}: float literal without D-notation "
                f"(use 1.5D0, not 1.5/1.5E0) — silently truncates to single precision"
            )
    return errors, warnings


def file_has_abi(path: Path) -> bool:
    """True if the file exposes the unified ABI `subroutine poten(x, f)`."""
    return any(ABI_RE.match(raw) for raw in path.read_text(errors="replace").splitlines())


def discover_surfaces() -> dict[str, list[Path]]:
    """Map ``<mol>/<surface>`` → list of Fortran sources.

    Mirrors ``build_all.sh``: a top-level ``pes/<surface>.{f,f90}`` is a
    single-file surface; a ``pes/<surface>/`` directory of Fortran sources is
    one multi-file surface.
    """
    surfaces: dict[str, list[Path]] = {}
    for pes in sorted(MOLECULES.glob("*/pes")):
        if not pes.is_dir():
            continue
        mol = pes.parent.name
        for s in sorted([*pes.glob("*.f"), *pes.glob("*.f90")]):
            surfaces[f"{mol}/{s.stem}"] = [s]
        for d in sorted(p for p in pes.iterdir() if p.is_dir()):
            srcs = sorted([*d.glob("*.f"), *d.glob("*.f90")])
            if srcs:
                surfaces[f"{mol}/{d.name}"] = srcs
    return surfaces


SURFACES = discover_surfaces()
FORTRAN_SOURCES = sorted({s for srcs in SURFACES.values() for s in srcs})


@pytest.mark.parametrize("path", FORTRAN_SOURCES, ids=lambda p: p.name)
def test_fortran_source_is_enzyme_clean(path: Path, capsys):
    """Each Fortran source file must be free of Enzyme-hostile constructs."""
    errors, warnings = lint_file(path)
    for w in warnings:
        print(f"warning: {w}")
    assert not errors, "Fortran lint errors:\n  " + "\n  ".join(errors)


@pytest.mark.parametrize("surface", sorted(SURFACES), ids=lambda s: s)
def test_surface_exposes_unified_abi(surface: str):
    """Each surface must expose `subroutine poten(x, f)` in one of its files."""
    srcs = SURFACES[surface]
    assert any(file_has_abi(s) for s in srcs), (
        f"surface {surface!r} exposes no unified-ABI entry point "
        f"`subroutine poten(x, f)` in any of: {[p.name for p in srcs]}"
    )


def test_at_least_one_fortran_source_found():
    """Guard: discovery should actually be finding the PES sources."""
    assert FORTRAN_SOURCES, (
        "No Fortran PES sources found under src/pyhami/molecules/*/pes/ — "
        "the discovery logic may be wrong."
    )
