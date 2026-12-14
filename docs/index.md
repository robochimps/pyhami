# pyhami

**pyhami** is a Python library for differentiable molecular kinetic energy
operators (KEO), potential energy surfaces (PES) and dipole moment surfaces
(DMS) in arbitrary internal coordinates, built on JAX.

The KEO is obtained purely by automatic differentiation of the map from internal
to Cartesian coordinates: no per-molecule analytic formulas are needed. A PES
can be a pure-JAX function or legacy Fortran code. Fortran surfaces are
differentiated at the LLVM IR level with Enzyme and
exposed to JAX through the XLA FFI, so they compose with `jax.jit`, `jax.vmap`
and `jax.grad` like any other JAX function.

Coordinates can be replaced by optimised ones. pyhami ships pre-trained iResNet
normalising-flow coordinate transformations for several molecules, hosted on
Hugging Face, and every transformation (linear or iResNet) can be fine-tuned:
with `trainable=True` its parameters become differentiable JAX leaves.

## Overview

The library provides a modular pipeline:

1. **Coordinate systems** — the internal coordinates of a molecule and their map
   to Cartesian coordinates. Ready-made systems are grouped by topology in
   `pyhami.coords`, and any molecule can be set up from a Z-matrix
   (`pyhami.coords.generic.ZMatrix`).
2. **Molecule-fixed frames** — the Eckart frame and the principal axis system,
   which rotate the Cartesian geometry of any coordinate system
   (`pyhami.core.frames`).
3. **Kinetic energy operator** — the G-matrix and the pseudopotential, by
   automatic differentiation (`pyhami.core.keo`).
4. **Potential energy and dipole moment surfaces** — V(q) in cm⁻¹ and μ(q) in
   Debye, JAX-native or Fortran/Enzyme (`pyhami.core.pes`, `pyhami.core.dms`).
5. **Coordinate transformations** — linear or learned (iResNet) maps q → q̃ that
   improve basis-set convergence; frozen by default, trainable on request
   (`pyhami.core.coords`, `pyhami.core.iresnet`).

## Supported molecules

The table lists every molecule currently shipped. Backend: **J** = JAX-native,
**F** = Fortran via Enzyme and the XLA FFI (needs the compiled libraries, which
the pre-built wheels include; see [Installation](installation)). Class names are
the ones exported from `pyhami.molecules.<mol>.pes`, `.dms` and `.coords`.

| Molecule | PES | Backend | DMS | Coordinates | Transformations |
|----------|-----|---------|-----|-------------|-----------------|
| CH₃F | `Owens` · `OwensFortran`[^ch3f_pes] | J, F | — | valence (r, α, sym. τ): `zxy3.ValenceSymTau` | — |
| H₂CO | `AlRefaie`[^h2co_pes] | J | — | valence: `zxy2.Valence` | linear · iResNet |
| H₂O | `Conway`[^h2o_pes] | J | — | valence: `xy2.Valence` | — |
| H₂O₂ | `Polyansky`[^h2o2_pes] | J | — | valence incl. torsion: `x2y2.Valence` | — |
| H₂S | `Azzam` · `AzzamFortran`[^h2s_pes] | J, F | `Azzam`[^h2s_dms] | valence: `xy2.Valence` | linear · linear (optimised) · iResNet |
| HCN | `VanMourik` · `VanMourikFortran`[^hcn_pes] | J, F | — | Jacobi: `xyz.Jacobi` | iResNet |
| HCOOH | `TewFortran`[^hcooh_pes] | F | — | Cartesian: `Cartesian` | — |
| NH₃ | `Polyansky` · `PolyanskyFortran`[^nh3_pes] | J, F | — | valence (umbrella): `xy3.ValenceUmbrella` | — |
| OCS | `Owens` (+ 3 variants)[^ocs_pes] | J | `Owens`[^ocs_dms] | valence: `xyz.Valence` | — |

The iResNet transformations are those of Saleh et al.[^iresnet]

Conventions (all molecules): bond lengths in Å, angles in radians; PES classes
return energies in cm⁻¹ and DMS classes return dipoles in Debye.

[^iresnet]: Y. Saleh, Á. Fernández Corral, E. Vogt, A. Iske, J. Küpper and
    A. Yachmenev, "Computing excited states of molecules using normalizing
    flows", J. Chem. Theory Comput. **21**, 5221 (2025).
    doi:10.1021/acs.jctc.5c00590.
[^ch3f_pes]: A. Owens, A. Yachmenev, J. Küpper, S. N. Yurchenko and W. Thiel,
    "The rotation–vibration spectrum of methyl fluoride from first principles",
    Phys. Chem. Chem. Phys. **21**, 3496 (2019). doi:10.1039/C8CP01721B
[^h2co_pes]: A. F. Al-Refaie, A. Yachmenev, J. Tennyson and S. N. Yurchenko,
    "ExoMol line lists – VIII. A variationally computed line list for hot
    formaldehyde", Mon. Not. R. Astron. Soc. **448**, 1704 (2015).
    doi:10.1093/mnras/stv091
[^h2o_pes]: E. K. Conway, I. E. Gordon, J. Tennyson, O. L. Polyansky,
    S. N. Yurchenko and K. Chance, "A semi-empirical potential energy surface
    and line list for H₂¹⁶O extending into the near-ultraviolet",
    Atmos. Chem. Phys. **20**, 10015 (2020). doi:10.5194/acp-20-10015-2020
[^h2o2_pes]: O. L. Polyansky, I. N. Kozin, R. I. Ovsyannikov, P. Małyszek,
    J. Koput, J. Tennyson and S. N. Yurchenko, "Variational calculation of
    highly excited rovibrational energy levels of H₂O₂",
    J. Phys. Chem. A **117**, 7367 (2013). doi:10.1021/jp401216g
[^h2s_pes]: A. A. A. Azzam, J. Tennyson, S. N. Yurchenko and O. V. Naumenko,
    "ExoMol molecular line lists – XVI. The rotation–vibration spectrum of hot
    H₂S", Mon. Not. R. Astron. Soc. **460**, 4063 (2016).
    doi:10.1093/mnras/stw1133
[^h2s_dms]: A. A. A. Azzam, L. Lodi, S. N. Yurchenko and J. Tennyson,
    "The dipole moment surface for hydrogen sulfide H₂S",
    J. Quant. Spectrosc. Radiat. Transf. **161**, 41 (2015).
    doi:10.1016/j.jqsrt.2015.03.029
[^hcn_pes]: T. van Mourik, G. J. Harris, O. L. Polyansky, J. Tennyson,
    A. G. Császár and P. J. Knowles, "Ab initio global potential, dipole,
    adiabatic, and relativistic correction surfaces for the HCN–HNC system",
    J. Chem. Phys. **115**, 3706 (2001). doi:10.1063/1.1383586
[^hcooh_pes]: D. P. Tew and W. Mizukami, "Ab initio vibrational spectroscopy of
    cis- and trans-formic acid from a global potential energy surface",
    J. Phys. Chem. A **120**, 9815 (2016). doi:10.1021/acs.jpca.6b09952
[^nh3_pes]: O. L. Polyansky, R. I. Ovsyannikov, A. A. Kyuberis, L. Lodi,
    J. Tennyson, A. Yachmenev, S. N. Yurchenko and N. F. Zobov, "Calculation of
    rotation–vibration energy levels of the ammonia molecule based on an ab
    initio potential energy surface", J. Mol. Spectrosc. **327**, 21 (2016).
    doi:10.1016/j.jms.2016.08.003
[^ocs_pes]: A. Owens, "A highly accurate potential energy surface for carbonyl
    sulphide (OCS): how important are the ab initio calculations?",
    Phys. Chem. Chem. Phys. **26**, 17684 (2024). doi:10.1039/D4CP01205D
[^ocs_dms]: A. Owens, S. N. Yurchenko and J. Tennyson, "ExoMol line lists –
    LVIII. High-temperature molecular line list of carbonyl sulphide (OCS)",
    Mon. Not. R. Astron. Soc. **530**, 4004 (2024). doi:10.1093/mnras/stae1110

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
