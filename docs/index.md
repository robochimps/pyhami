# pyhami

**pyhami** is a Python library for computing molecular vibrational spectra using
JAX-differentiable potential energy surfaces (PES), kinetic energy operators (KEO),
and learned coordinate transformations.

The KEO is built purely in JAX using the Podolsky pseudo-potential formalism, and the PES can
be evaluated using either pure JAX or Fortran implementations. To make the
Fortran PES JAX-differentiable, we use Enzyme to differentiate the Fortran code
at the LLVM IR level, and then wrap the resulting derivative code in a JAX
custom JVP. This allows us to compute the KEO and PES in a fully JAX-traceable manner, enabling
automatic differentiation and GPU acceleration.

The library integrates with hugging face repositories to provide pre-trained
iResNet coordinate transformations for several molecules. This allows end users
to benefit from state-of-the-art learned coordinate transformations, whose
training may be prohibitively expensive.

## Overview

The library provides a modular pipeline:

1. **Coordinate systems** — define the internal coordinates for a molecule
   (`pyhami.core.coords`).
2. **Potential energy surfaces** — evaluate V(q) in cm⁻¹, fully JAX-traceable
   (`pyhami.core.pes`).
3. **Kinetic energy operator** — build the G-matrix and Watson/Podolsky pseudo-potential
   via automatic differentiation (`pyhami.core.keo`).
4. **Coordinate transformations** — apply learned (iResNet) or linear maps to
   improve the basis convergence (`pyhami.molecules.h2s.coords`).

## Supported molecules

The table lists every molecule currently shipped, together with its potential
energy surface(s) (PES), dipole moment surface(s) (DMS), and any learned
coordinate transformations. "FFI" marks surfaces that additionally provide a
Fortran/Enzyme backend (built with `build_all.sh`). Full citations are given in
the footnotes.

| Molecule | Formula | PES | DMS | Coordinate transformations |
|----------|---------|-----|-----|----------------------------|
| Hydrogen sulfide | H₂S | `Tyuterev` (2013)[^h2s_pes] · `TyuterevFortran` (FFI) | `Azzam` (2015)[^h2s_dms] | linear · iResNet[^iresnet] |
| Water | H₂O | `Conway` (2020)[^h2o_pes] | — | — |
| Hydrogen peroxide | H₂O₂ | `Polyansky` (2013)[^h2o2_pes] | — | — |
| Formaldehyde | H₂CO | `AlRefaie` / AYTY (2015)[^h2co_pes] | — | iResNet[^iresnet] |
| Hydrogen cyanide | HCN | `Harris` (2002)[^hcn_pes] · `HarrisFortran` (FFI) | — | iResNet[^iresnet] |
| Ammonia | NH₃ | `Polyansky` (2016)[^nh3_pes] · `PolyanskiFortran` (FFI) | — | — |
| Carbonyl sulfide | OCS | `Owens` (2024, 4 variants)[^ocs_pes] | `Owens` (2024)[^ocs_dms] | — |
| Methyl fluoride | CH₃F | `OwensPCCP21` (2019)[^ch3f_pes] · `OwensPCCP21Fortran` (FFI) | — | — |
| Formic acid | HCOOH | `TewJPCA120Fortran` (2016, FFI)[^hcooh_pes] | — | — |

Coordinate conventions (all molecules): bond lengths in Å, angles in radians; all
PES classes return energies in cm⁻¹ and all DMS classes return dipoles in Debye.

[^iresnet]: iResNet normalising-flow coordinate transformations are downloaded on
    first use from a pinned Hugging Face repository and cached locally; subsequent
    calls run offline.
[^h2s_pes]: Vl. G. Tyuterev et al., spectroscopically determined H₂S potential
    energy surface (2013). *(Full bibliographic reference to be confirmed.)*
[^h2s_dms]: A. A. A. Azzam, L. Lodi, S. N. Yurchenko and J. Tennyson,
    "The dipole moment surface for hydrogen sulfide H₂S",
    J. Quant. Spectrosc. Radiat. Transf. **161**, 41 (2015).
    doi:10.1016/j.jqsrt.2015.03.029
[^h2o_pes]: E. K. Conway et al., Atmos. Chem. Phys. **20**, 10015 (2020).
    doi:10.5194/acp-20-10015-2020
[^h2o2_pes]: O. L. Polyansky et al., J. Phys. Chem. A **117**, 7367 (2013).
    doi:10.1021/jp401216g
[^h2co_pes]: A. F. Al-Refaie, A. Yachmenev, J. Tennyson and S. N. Yurchenko,
    Mon. Not. R. Astron. Soc. **448**, 1704 (2015).
[^hcn_pes]: G. J. Harris, O. L. Polyansky and J. Tennyson,
    Astrophys. J. **578**, 657 (2002). doi:10.1086/342382
[^nh3_pes]: O. L. Polyansky, R. I. Ovsyannikov, A. A. Kyuberis, L. Lodi,
    J. Tennyson, A. Yachmenev, S. N. Yurchenko and N. F. Zobov,
    J. Mol. Spectrosc. **327**, 21 (2016). doi:10.1016/j.jms.2016.08.003
[^ocs_pes]: A. Owens et al., Phys. Chem. Chem. Phys. **26**, 18099 (2024).
    doi:10.1039/D4CP01205D
[^ocs_dms]: A. Owens et al., Mon. Not. R. Astron. Soc. **532**, 1 (2024).
    doi:10.1093/mnras/stae1110
[^ch3f_pes]: A. Owens et al., Phys. Chem. Chem. Phys. **21**, 3496 (2019).
    doi:10.1039/C8CP01721B
[^hcooh_pes]: D. P. Tew and W. Mizukami, J. Phys. Chem. A **120**, 9815 (2016).
    doi:10.1021/acs.jpca.6b09952

```{toctree}
---
hidden:
maxdepth: 2
---

installation
Usage_examples
reference
License <license>
```
