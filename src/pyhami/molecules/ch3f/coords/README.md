Internal coordinate definitions for CH3F-type molecule
---

- `pyhami.coords.ValenceZXY3SymTau` ([source](../../../coords/valence.py)) implements valence coordinates for CH$_3$F-type (ZXY$_3$) molecules, with masses ordered [C, F, H$_1$, H$_2$, H$_3$], defined as follows
    1. $r_0$,
    2. $r_1$,
    3. $r_2$,
    4. $r_3$,
    5. $\alpha_1$,
    6. $\alpha_2$,
    7. $\alpha_3$,
    8. $s_1 = (2 \tau_1 - \tau_2 - \tau_3) / \sqrt{6}$,
    9. $s_2 = (\tau_2 - \tau_3) / \sqrt{2}$,

    where
    - $r_0$, $r_1$, $r_2$, $r_3$ - CF, CH$_1$, CH$_2$, CH$_3$ bond stretches,
    - $\alpha_1$, $\alpha_2$, $\alpha_3$ - H$_1$CF, H$_2$CF, H$_3$CF angle bends,
    - $\tau_1$, $\tau_2$, $\tau_3$ - H$_2$CH$_3$, H$_1$CH$_3$, H$_2$CH$_3$ angle bends projected on a plane perpendicular to CF.

    The angular coordinates are defined as shown in the image

    <img src="etc/r_alpha_symtau_coo.png" width="150">