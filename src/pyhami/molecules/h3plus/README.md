# Potential energy surface of H$_3^+$

#### Reference: Irina I. Mizus, Oleg L. Polyansky, Laura K. McKemmish, Jonathan Tennyson, Alexander Alijah, Nikolai F. Zobov, "A global potential energy surface for H$_3^+$", DOI:[ 10.1080/00268976.2018.1554195](https://doi.org/10.1080/00268976.2018.1554195)


To compile Fortran library (Intel `ifx` compiler required):
>make

The pure Python `numpy` implementation is in `py_np` folder with the main function in `potv.py`.

The main function in `poten.py` implements test calculations for pure Python and Python wrapper for Fortran.
