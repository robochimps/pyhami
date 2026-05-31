"""
Computes physics-motivated linear parameters for HCN. The shifting parameter
corresponds to the equilibrium geometry, while the scaling parameter is chosen to be the square root of the ratio of the effective mass to the vibrational frequency for each mode.

"""
from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2co.coords.x2yz import X2YZCoords
from pyhami.molecules.hcn.coords import JacobiCoords
from pyhami.core.keo import KEO, JacobiKEO
import jax, jax.numpy as jnp
from pyhami.molecules.hcn.pes import Harris 
import numpy as np
from scipy import optimize

if __name__ == "__main__":
    
    masses = molecular_masses([Atom.H, Atom.C, Atom.N])
    keo    = JacobiKEO(JacobiCoords(masses))
    pes = Harris(JacobiCoords(masses))
 
    batch_Gmat = jax.jit(jax.vmap(keo.Gmat))

    xref = jnp.array([1.20337419, 1.10377465, 1.10377465, 2.1265833,  2.1265833, np.pi])
    vmin = optimize.minimize(pes, [1.2, 1.1, 1.1, 2.1, 2.1, np.pi])
    r0 = vmin.x
    v0 = vmin.fun
    print("equilibrium coordinates and potential energy:", r0, v0)
    freq = 2 * np.diag(jax.hessian(pes)(r0))
    mu = np.diag(batch_Gmat(np.array([r0]))[0, :6, :6])
    a = np.sqrt(np.sqrt(mu / freq))
    b = r0
    print("scaling parameters:", a)
    # I am getting a nan in a, it is something related to the hessian if I
    # remember correctly, I will check it out and update the code accordingly.