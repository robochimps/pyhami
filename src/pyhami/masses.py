"""Atomic masses for the most abundant isotopologue of each element.

All values are the atomic mass of the most abundant stable isotope in amu,
taken from the 2020 AME (Atomic Mass Evaluation).
"""
import re
from enum import Enum
from mendeleev import element

import numpy as np


class Atom(Enum):
    H  = "H"
    C  = "C"
    D  = "D"
    N  = "N"
    O  = "O"
    F  = "F"
    S  = "S"
    P  = "P"
    Si = "Si"


# Masses in amu (most abundant isotopologue)
_MASSES = {
    Atom.H:  1.00782503207,
    Atom.D:  2.014102,
    Atom.C:  12.0,
    Atom.N:  14.0030740048,
    Atom.O:  15.99491461956,
    Atom.F:  18.99840316273,
    Atom.S:  31.9720711735,   # 32S (was 32.9714589099, the 33S mass)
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


def atom_masses(atom_labels):
    return np.array([_atom_mass(atom) for atom in atom_labels])


def _atom_mass(atom_label: str) -> float:
    match = re.match(r"^([A-Z][a-z]*)(\d*)$", atom_label)
    if not match:
        raise ValueError(f"Invalid atom label: {atom_label}")

    symbol, mass_number = match.groups()
    el = element(symbol)

    if mass_number:
        # specific isotope
        mass_number = int(mass_number)

        for iso in el.isotopes:
            if iso.mass_number == mass_number:
                return iso.mass

        raise ValueError(f"No isotope {symbol}{mass_number} found")

    else:
        # no specific isotope
        main_iso = max(
            (iso for iso in el.isotopes if iso.abundance is not None),
            key=lambda iso: iso.abundance,
        )

        return main_iso.mass
