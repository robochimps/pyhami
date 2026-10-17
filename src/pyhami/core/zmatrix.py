"""Z-matrix coordinate system — a generic internal → Cartesian mapping.

A Z-matrix builds a molecule one atom at a time from bond lengths, bond
angles and dihedral angles, each defined relative to atoms already placed.
The user supplies only the connectivity; :class:`ZMatrix` turns it into
a :class:`~pyhami.core.coords.CoordinateSystem`, so any molecule can be set
up without writing a dedicated class::

    # H₂O₂, atoms ordered [O1, O2, H1, H2]
    zmat = [
        (),           # O1  at the origin
        (0,),         # O2  bonded to O1                        → r(O2-O1)
        (0, 1),       # H1  bonded to O1, angle with O2           → r(H1-O1), a(H1-O1-O2)
        (1, 0, 2),    # H2  bonded to O2, angle with O1, dihedral with H1
    ]                 #                         → r(H2-O2), a(H2-O2-O1), d(H2-O2-O1-H1)
    coords = ZMatrix(masses, zmat)
    coords.coordinate_names   # ('r(1,0)', 'r(2,0)', 'a(2,0,1)', 'r(3,1)', 'a(3,1,0)', 'd(3,1,0,2)')

Placement (before the centre-of-mass shift applied by the base class):

* atom 0 at the origin;
* atom 1 on the +z axis;
* atom 2 in the xz plane (x > 0);
* every further atom i with row (j, k, l): bond length r = |x_i - x_j|,
  angle θ = ∠(i, j, k), dihedral τ = dihedral(i, j, k, l), measured about
  the j–k bond with τ = 0 when i and l are on the same side (cis) and the
  usual right-hand sign convention.

So for the example above only H2 leaves the xz plane: τ rotates it about the
O–O (z) axis.

The internal coordinates are ordered atom by atom: (r) for atom 1, (r, θ)
for atom 2 and (r, θ, τ) for every further atom — 3N − 6 in total.  Units are
the pyhami convention (Å, radians).

Limitations
-----------
* A dihedral (i, j, k, l) is undefined when its three reference atoms j, k,
  l are collinear.  :meth:`ZMatrix.check` reports how close a set of
  geometries comes to that; pass ``q_ref`` at construction to be warned.
* Symmetrised coordinates (e.g. the s4, s5, τ of NH₃) are not Z-matrix
  variables; build them with a :class:`~pyhami.core.coords.CoordinateTransformation`
  on top of a Z-matrix.
* Different Z-matrices for the same molecule define different internal
  coordinates (and hence a different KEO and basis convergence).  To use a
  PES that was fitted in other coordinates, see
  :class:`~pyhami.core.coords.CoordinateChange`.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence

import jax
import jax.numpy as jnp

from pyhami.core.coords import CoordinateSystem

jax.config.update("jax_enable_x64", True)

__all__ = ["ZMatrix", "bond_angle", "dihedral_angle"]


def _unit(v: jax.Array) -> jax.Array:
    return v / jnp.linalg.norm(v)


def bond_angle(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    """Angle a–b–c in radians (numerically stable atan2 form)."""
    u, v = a - b, c - b
    return jnp.arctan2(jnp.linalg.norm(jnp.cross(u, v)), jnp.dot(u, v))


def dihedral_angle(a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array) -> jax.Array:
    """Dihedral a–b–c–d in radians, in (−π, π]; 0 for cis (eclipsed)."""
    b1 = _unit(c - b)
    v = (a - b) - jnp.dot(a - b, b1) * b1       # a, projected ⟂ to b–c
    w = (d - c) - jnp.dot(d - c, b1) * b1       # d, projected ⟂ to b–c
    return jnp.arctan2(jnp.dot(jnp.cross(b1, v), w), jnp.dot(v, w))


class ZMatrix(CoordinateSystem):
    """Internal coordinates defined by a Z-matrix connectivity table.

    Parameters
    ----------
    masses : array-like, shape (natoms,)
        Atomic masses in amu, in the order of the Z-matrix rows.
    zmatrix : sequence of tuples, one per atom
        Row i lists the reference atoms of atom i, all with indices < i:
        ``()`` for atom 0, ``(j,)`` for atom 1, ``(j, k)`` for atom 2 and
        ``(j, k, l)`` for every further atom (bond to j, angle with k,
        dihedral with l).
    q_ref : array-like, optional
        A representative geometry.  If given, a warning is issued when a
        dihedral's reference atoms are (nearly) collinear there.

    Raises
    ------
    ValueError
        Malformed Z-matrix (wrong row length, forward or repeated indices,
        number of rows ≠ number of masses).
    """

    frame = "zmatrix"   # atom 0 at origin, atom 1 on +z, atom 2 in the xz plane

    def __init__(self, masses, zmatrix: Sequence[Sequence[int]], *, q_ref=None) -> None:
        super().__init__(masses)
        rows = [tuple(int(i) for i in row) for row in zmatrix]
        natoms = self.masses.shape[0]
        if len(rows) != natoms:
            raise ValueError(f"Z-matrix has {len(rows)} rows but {natoms} masses were given")
        if natoms < 2:
            raise ValueError("a Z-matrix needs at least two atoms")
        for i, row in enumerate(rows):
            expected = min(i, 3)
            if len(row) != expected:
                raise ValueError(
                    f"row {i} must list {expected} reference atom(s), got {row!r}"
                )
            if any(not 0 <= r < i for r in row):
                raise ValueError(f"row {i}: reference atoms must be earlier atoms, got {row!r}")
            if len(set(row)) != len(row):
                raise ValueError(f"row {i}: reference atoms must be distinct, got {row!r}")
        self.zmatrix = tuple(rows)

        names, units = [], []
        for i, row in enumerate(rows[1:], start=1):
            names.append(f"r({i},{row[0]})")
            units.append("angstrom")
            if i >= 2:
                names.append(f"a({i},{row[0]},{row[1]})")
                units.append("radian")
            if i >= 3:
                names.append(f"d({i},{row[0]},{row[1]},{row[2]})")
                units.append("radian")
        self.coordinate_names = tuple(names)
        self.units = tuple(units)

        if q_ref is not None:
            min_sin = self.check(q_ref)["min_sin_reference_angle"]
            if min_sin < 1e-2:
                warnings.warn(
                    "ZMatrix: a dihedral's reference atoms are nearly collinear at "
                    f"q_ref (min |sin| of the reference angle = {min_sin:.2e}); the "
                    "dihedral is ill-defined there.  Consider a different Z-matrix "
                    "or a dummy atom.",
                    stacklevel=2,
                )

    @property
    def n_dof(self) -> int:
        return len(self.coordinate_names)

    def to_cartesian(self, q: jax.Array) -> jax.Array:
        """q → Cartesian (natoms, 3), atom 0 at the origin (CoM shift by ``__call__``)."""
        q = jnp.asarray(q)
        ex = jnp.array([1.0, 0.0, 0.0])
        ez = jnp.array([0.0, 0.0, 1.0])
        pos = [jnp.zeros(3)]
        n = 0                                   # running index into q
        for i, row in enumerate(self.zmatrix[1:], start=1):
            c = pos[row[0]]
            if i == 1:
                r = q[n]; n += 1
                pos.append(c + r * ez)
                continue
            if i == 2:
                r, theta = q[n], q[n + 1]; n += 2
                bc = _unit(c - pos[row[1]])     # ±z
                pos.append(c + r * (-jnp.cos(theta) * bc + jnp.sin(theta) * ex))
                continue
            r, theta, tau = q[n], q[n + 1], q[n + 2]; n += 3
            b, a = pos[row[1]], pos[row[2]]
            bc = _unit(c - b)                   # along the j–k bond
            nrm = _unit(jnp.cross(b - a, bc))   # normal of the (l, k, j) plane
            m = jnp.cross(nrm, bc)              # in that plane, ⟂ bc, towards l
            pos.append(
                c + r * (
                    -jnp.cos(theta) * bc
                    + jnp.sin(theta) * jnp.cos(tau) * m
                    + jnp.sin(theta) * jnp.sin(tau) * nrm
                )
            )
        return jnp.stack(pos)

    def inverse(self, xyz: jax.Array) -> jax.Array:
        """Cartesian (natoms, 3) → q (rotation- and translation-invariant)."""
        out = []
        for i, row in enumerate(self.zmatrix[1:], start=1):
            out.append(jnp.linalg.norm(xyz[i] - xyz[row[0]]))
            if i >= 2:
                out.append(bond_angle(xyz[i], xyz[row[0]], xyz[row[1]]))
            if i >= 3:
                out.append(dihedral_angle(xyz[i], xyz[row[0]], xyz[row[1]], xyz[row[2]]))
        return jnp.stack(out)

    def check(self, q_batch) -> dict:
        """How close a batch of geometries comes to an undefined dihedral.

        Returns ``min_sin_reference_angle``: the smallest |sin| of the angle
        j–k–l formed by any dihedral's reference atoms (1 for a Z-matrix
        without dihedrals).  Values near 0 mean collinear reference atoms.
        """
        rows = [row for row in self.zmatrix[3:]]
        if not rows:
            return {"min_sin_reference_angle": 1.0}
        q_batch = jnp.atleast_2d(jnp.asarray(q_batch, dtype=jnp.float64))

        def min_sin(q):
            xyz = self.to_cartesian(q)
            return jnp.min(jnp.array([
                jnp.abs(jnp.sin(bond_angle(xyz[j], xyz[k], xyz[l]))) for j, k, l in rows
            ]))

        return {"min_sin_reference_angle": float(jnp.min(jax.vmap(min_sin)(q_batch)))}


def __getattr__(name):
    # Deprecated alias kept for one release (see CONTRIBUTING.md, "Naming coordinate systems").
    if name == "ZMatrixCoords":
        import warnings
        warnings.warn(
            "ZMatrixCoords is deprecated; use pyhami.coords.ZMatrix",
            DeprecationWarning,
            stacklevel=2,
        )
        return ZMatrix
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
