"""Guard against drift between FFI wrappers and the build naming convention.

Approach A (one library per surface) ties three names together one-to-one::

    pes/<surface>.f90  ↔  class <Surface>Fortran  ↔  libpes_ffi_<mol>_<surface>

Each ``molecules/<mol>/pes/*_ffi.py`` wrapper hard-codes the library name in its
``_LIBPATH``.  This test parses that name back out and asserts a matching
Fortran surface source actually exists, so a rename on one side without the
other is caught by ``pytest`` — no compiler required.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MOLECULES = REPO / "src" / "pyhami" / "molecules"

LIB_RE = re.compile(r"libpes_ffi_([A-Za-z0-9_]+?)(?:\.|`|\"|'|\s|\{)")

WRAPPERS = sorted(MOLECULES.glob("*/pes/*_ffi.py"))


def _surface_source_exists(mol: str, surface: str) -> bool:
    pes = MOLECULES / mol / "pes"
    if (pes / f"{surface}.f").exists() or (pes / f"{surface}.f90").exists():
        return True
    sub = pes / surface
    return sub.is_dir() and bool([*sub.glob("*.f"), *sub.glob("*.f90")])


@pytest.mark.parametrize("wrapper", WRAPPERS, ids=lambda p: f"{p.parent.parent.name}/{p.name}")
def test_wrapper_libname_matches_a_surface(wrapper: Path):
    """The libpes_ffi_<mol>_<surface> in each wrapper must map to a real source."""
    mol = wrapper.parent.parent.name
    text = wrapper.read_text()
    names = {m.group(1) for m in LIB_RE.finditer(text)}
    assert names, f"{wrapper}: no libpes_ffi_<...> reference found"
    for tag in names:
        assert tag.startswith(f"{mol}_"), (
            f"{wrapper}: library tag {tag!r} does not start with molecule '{mol}_'"
        )
        surface = tag[len(mol) + 1:]
        assert _surface_source_exists(mol, surface), (
            f"{wrapper}: references libpes_ffi_{tag} but no Fortran surface "
            f"'{surface}' exists under {mol}/pes/"
        )


def test_some_wrappers_found():
    assert WRAPPERS, "No *_ffi.py wrappers found under src/pyhami/molecules/*/pes/"
