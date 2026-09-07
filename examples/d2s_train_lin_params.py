"""
Computes vibrational spectra for H2S using the Tyuterev PES and the Watson form
of the KEO. An optimized coordinate system is loaded from HuggingFace and used
to obtain improved accuracy.
"""
from pyhami.masses import molecular_masses, Atom
from pyhami.molecules.h2s.coords import XYZCoords
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
from pyhami.molecules.h2s.coords.linear_opt import H2SLinearOptTransformation

from pyhami.molecules.h2s.coords.linear import H2SLinearTransformation

from pyhami.molecules.h2s.pes import Tyuterev
from pyhami.core.keo import KEO
from pyhami.core.coords import TransformedCoordinateSystem
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from numpy.polynomial.hermite import hermgauss
import numpy as np
from utils import hermite_basis
import jax
import jax.numpy as jnp
import optax 

jax.config.update("jax_enable_x64", True)

def make_energy_fns(x, w, psi, dpsi, n_levels):
    """Build ``levels(transf)`` and ``loss(transf)`` for a fixed grid/basis."""

    
    def hamiltonian(transf):
        
        tc = TransformedCoordinateSystem(base_coords, transf)
        keo = KEO(tc)
        pes = Tyuterev(tc)

        G = jax.vmap(keo.Gmat)(x)[:, :NDOF, :NDOF]     # (N, 3, 3)
        U = jax.vmap(keo.pseudo)(x)                     # (N,)
        V = jax.vmap(pes)(x)                            # (N,)

        # Potential (+ pseudo-potential):  V_kl = sum_n psi_nk W_n (V+U)_n psi_nl
        Vmat = (psi*w[:, None]).T @ ((V + U)[:, None] * psi)

        # Watson kinetic energy:
        #   T_kl = 0.5 sum_n W_n sum_ij dpsi_nki G_nij dpsi_nlj
        h = G @ jnp.swapaxes(dpsi, 1, 2)                # (N, 3, K)
        Tmat = 0.5 * jnp.einsum("nkd,ndl->kl", dpsi*w[:, None, None], h)

        H = Tmat + Vmat
        return 0.5 * (H + H.T)      # symmetrise before eigh

    def levels(transf):
        return jnp.linalg.eigvalsh(hamiltonian(transf))

    def loss(transf):
        return jnp.sum(levels(transf)[:n_levels])

    return levels, loss

@jax.jit
def train_step(transf, state):
    value, grads = jax.value_and_grad(loss)(transf)
    updates, state = opt.update(grads, state)
    return optax.apply_updates(transf, updates), state, value

if __name__ == "__main__":

    PMAX = 10
    NDOF = 3
    N_LEVELS = 10 # number of target energies 
    N_EPOCHS = 100

    masses = molecular_masses([Atom.S, Atom.H, Atom.H])
    base_coords = XYZCoords(masses)
    #transf = H2SLinearOptTransformation()
    #transf = H2SLinearTransformation()
    
    transf = H2SLinearOptTransformation(trainable=True)

    # pmax=10, weights=[2,2,1] → 91 basis functions; 15^3=3375 >> 91
    xi, w = hermgauss(30)
    xb, wb = hermgauss(40)
    grids = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()

    x = np.stack(grids, axis=-1).reshape(-1, 3)

    # compute Hermite basis functions 
    psi, dpsi, _ = hermite_basis(x, weights=[2, 2, 1], pmax=PMAX)
    # compute kinetic and potential energy matrices
    
    # Gauss-Hermite weights integrate against exp(-||x||²); convert to flat measure
    exp_factor = np.exp(np.sum(x**2, axis=1))   # (n_pts,)
    w = w * exp_factor


    # compute matrix elements
    
    levels, loss = make_energy_fns(x, w, psi, dpsi, n_levels=N_LEVELS)

    opt = optax.adam(1e-3)
    state = opt.init(transf)

    for epoch in range(1, N_EPOCHS+1):
        transf, state, value = train_step(transf, state)
        if epoch % 10 == 0:
            energies = np.asarray(levels(transf))
            print(f"epoch: {epoch}, loss: {value}")

    print(f"Final energies:")
    print(f"epoch: {epoch}, ZPE: {energies[0]}, relative energies: {energies[1:]-energies[0]}")