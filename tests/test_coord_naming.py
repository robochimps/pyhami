"""Naming and metadata of the ready-to-use coordinate systems in pyhami.coords.

See CONTRIBUTING.md, "Naming coordinate systems".
"""
import inspect
import re

import jax.numpy as jnp
import pytest

import pyhami.coords as C
from pyhami.core.coords import CoordinateSystem
from pyhami.masses import Atom, molecular_masses

FAMILIES = ("Valence", "Jacobi", "Radau", "Cartesian", "ZMatrix")
NAME_RE = re.compile(
    r"^(?P<family>%s)(?P<topology>(?:[XYZ]\d?)*)(?P<variant>(?:[A-Z][a-z]+)*)$"
    % "|".join(FAMILIES)
)

# class -> (masses, a geometry q)
CASES = {
    C.ValenceXY2: ([Atom.S, Atom.H, Atom.H], [1.34, 1.34, 1.61]),
    C.ValenceXYZ: ([Atom.C, Atom.O, Atom.S], [1.16, 1.56, 3.0]),
    C.JacobiXYZ: ([Atom.H, Atom.C, Atom.N], [1.15, 2.0, 0.3]),
    C.ValenceX2Y2: ([Atom.O, Atom.O, Atom.H, Atom.H], [1.45, 0.96, 0.96, 1.76, 1.76, 2.1]),
    C.ValenceZXY2: ([Atom.C, Atom.O, Atom.H, Atom.H], [1.2, 1.1, 1.1, 2.1, 2.1, 0.0]),
    C.ValenceXY3Umbrella: ([Atom.N, Atom.H, Atom.H, Atom.H], [1.01, 1.01, 1.01, 0.0, 0.0, 0.4]),
    C.ValenceZXY3SymTau: (
        [Atom.C, Atom.F, Atom.H, Atom.H, Atom.H],
        [1.38, 1.09, 1.09, 1.09, 1.9, 1.9, 1.9, 0.0, 0.0],
    ),
    C.Cartesian: ([Atom.H, Atom.H], [0.0, 0.0, 0.0, 0.0, 0.0, 0.74]),
}


def _exported_coordinate_systems():
    return [
        cls for _, cls in inspect.getmembers(C, inspect.isclass)
        if issubclass(cls, CoordinateSystem)
    ]


@pytest.mark.parametrize("cls", _exported_coordinate_systems(), ids=lambda c: c.__name__)
def test_name_follows_scheme(cls):
    m = NAME_RE.match(cls.__name__)
    assert m, f"{cls.__name__} does not follow <Family><Topology>[<Variant>]"
    if m["family"] not in ("Cartesian", "ZMatrix"):
        assert m["topology"], f"{cls.__name__} lacks a topology label"


@pytest.mark.parametrize("cls", list(CASES), ids=lambda c: c.__name__)
def test_metadata_consistent(cls):
    atoms, q = CASES[cls]
    coords = cls(molecular_masses(atoms))
    q = jnp.asarray(q)
    xyz = coords(q)
    assert xyz.shape == (len(atoms), 3)
    assert len(coords.units) == len(coords.coordinate_names) == q.shape[0]
    assert coords.frame
    if coords.atom_order is not None:
        assert len(coords.atom_order) == len(atoms)
    assert cls.__name__ in repr(coords)


def test_transformed_and_framed_systems_keep_metadata():
    from pyhami.core.coords import LinearTransformation, TransformedCoordinateSystem
    from pyhami.core.frames import Eckart

    base = C.ValenceXY2(molecular_masses([Atom.S, Atom.H, Atom.H]))
    q_eq = jnp.array([1.336, 1.336, 1.615])
    eck = Eckart(base, q_ref=q_eq)
    assert eck.frame == "eckart"
    assert eck.coordinate_names == base.coordinate_names
    assert eck.atom_order == base.atom_order

    tcs = TransformedCoordinateSystem(base, LinearTransformation(jnp.ones(3), q_eq))
    assert tcs.frame == "bisector"
    assert tcs.atom_order == base.atom_order


@pytest.mark.parametrize(
    "module, old",
    [
        ("pyhami.coords", "MorbidXY3"),
        ("pyhami.core.zmatrix", "ZMatrixCoords"),
        ("pyhami.molecules.h2o.coords", "XYZCoords"),
        ("pyhami.molecules.h2s.coords", "XYZCoords"),
        ("pyhami.molecules.ocs.coords", "XYZCoords"),
        ("pyhami.molecules.hcn.coords", "JacobiCoords"),
        ("pyhami.molecules.h2o2.coords", "XYZTCoords"),
        ("pyhami.molecules.h2co.coords", "X2YZCoords"),
        ("pyhami.molecules.nh3.coords", "X3YCoords"),
        ("pyhami.molecules.ch3f.coords", "RAlphaSymTau"),
        ("pyhami.molecules.h2s.pes", "Tyuterev"),
        ("pyhami.molecules.h2s.pes", "TyuterevFortran"),
        ("pyhami.molecules.hcn.pes", "Harris"),
        ("pyhami.molecules.hcn.pes", "HarrisFortran"),
        ("pyhami.molecules.nh3.pes", "PolyanskiFortran"),
    ],
)
def test_old_names_removed(module, old):
    import importlib

    assert not hasattr(importlib.import_module(module), old)
