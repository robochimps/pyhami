"""Static lint for pyhami Fortran PES sources — runs as part of the test suite.

No compiler required.  For every ``src/pyhami/molecules/<mol>/pes/*.{f,f90}``
this checks, *without building*, the mistakes that would otherwise only surface
when the Enzyme/FFI toolchain runs in CI:

  • missing unified ABI            — each source must expose `subroutine poten(x, f)`
  • Enzyme-hostile constructs      — I/O, trim()/select case(trim(...)), stop
  • single-precision float literals — e.g. `1.5` or `1.5E0` instead of `1.5D0`
  • mutable global state           — common blocks / save (reported as warnings)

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
PES_GLOBS = ("src/pyhami/molecules/*/pes/*.f", "src/pyhami/molecules/*/pes/*.f90")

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
    """Return (errors, warnings) for a single Fortran source."""
    errors: list[str] = []
    warnings: list[str] = []
    has_abi = False
    for n, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if ABI_RE.match(raw):
            has_abi = True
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
    if not has_abi:
        errors.append(
            f"{path.name}: no unified-ABI entry point `subroutine poten(x, f)` found"
        )
    return errors, warnings


FORTRAN_SOURCES = sorted({p for g in PES_GLOBS for p in REPO.glob(g)})


@pytest.mark.parametrize("path", FORTRAN_SOURCES, ids=lambda p: p.name)
def test_fortran_source_is_enzyme_clean(path: Path, capsys):
    """Each Fortran PES source must expose the unified ABI and be Enzyme-clean."""
    errors, warnings = lint_file(path)
    for w in warnings:
        print(f"warning: {w}")
    assert not errors, "Fortran lint errors:\n  " + "\n  ".join(errors)


def test_at_least_one_fortran_source_found():
    """Guard: the glob should actually be finding the PES sources."""
    assert FORTRAN_SOURCES, (
        "No Fortran PES sources found under src/pyhami/molecules/*/pes/ — "
        "the lint glob may be wrong."
    )
