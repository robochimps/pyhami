"""Atomic masses for the most abundant isotopologue of each element.

All values are the atomic mass of the most abundant stable isotope in amu,
taken from the 2020 AME (Atomic Mass Evaluation).
"""
from enum import Enum

import numpy as np


class Atom(Enum):
    H  = "H"
    C  = "C"
    N  = "N"
    O  = "O"
    S  = "S"
    P  = "P"
    Si = "Si"


# Masses in amu (most abundant isotopologue)
_MASSES = {
    Atom.H:  1.00782503207,
    Atom.C:  12.0,
    Atom.N:  14.0030740048,
    Atom.O:  15.99491461956,
    Atom.S:  32.9714589099,
    Atom.P:  30.97376163,
    Atom.Si: 27.9769265325,
}


def molecular_masses(molecule) -> np.ndarray:
    """Return atomic masses for a list of :class:`Atom` values.

    Parameters
    ----------
    molecule : sequence of Atom
        Atom identifiers in the desired order, e.g.
        ``[Atom.S, Atom.H, Atom.H]`` for H₂S.

    Returns
    -------
    np.ndarray, shape (natoms,)
        Atomic masses in amu.
    """
    return np.array([_MASSES[atom] for atom in molecule])
