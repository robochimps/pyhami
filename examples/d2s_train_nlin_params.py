"""
Fine-tunes the iResNet coordinate transformation for H2S against the lowest
vibrational energies, using the Podolsky form of the KEO.

"""
from pyhami.masses import molecular_masses, Atom
from pyhami.coords import xy2
from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation

from pyhami.molecules.h2s.pes import Azzam, AzzamFortran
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

def hermite_1d(xd, n_orders):
    """1-D Hermite tables phi[n, j] and dphi[n, j] at the points ``xd``.

    A 1-D call to :func:`utils.hermite_basis` with unit weight is exactly the
    per-dimension factor set: its multi-indices are then 0 .. n_orders-1, so
    ``psi[:, n]`` is phi_n and ``dpsi[:, n, 0]`` is its derivative.  Reusing it
    keeps a single definition of the basis.
    """
    psi, dpsi, quanta = hermite_basis(xd[:, None], weights=[1], pmax=n_orders - 1)
    assert np.array_equal(quanta[:, 0], np.arange(n_orders))
    return jnp.asarray(psi.T), jnp.asarray(dpsi[:, :, 0].T)


def build_tails(quanta):
    """Distinct tails (k_d, ..., k_D) of the pruned index set.

    The basis is a product basis, so psi_nk factorises per dimension and the
    contraction can be done one dimension at a time.  Pruning only makes the
    intermediate index sets ragged: they are the projections of the retained
    multi-indices onto trailing dimensions.  Those sets depend on pmax and the
    weights alone, so the gather maps below are built once, in numpy.

    Returns the leading index of each tail, a pointer into the next level, and
    the permutation back to the row order of ``quanta``.
    """
    ndim = quanta.shape[1]
    tails, index_of = [[()]], [{(): 0}]
    for d in range(ndim - 1, -1, -1):
        seen = sorted({tuple(row[d:]) for row in quanta})
        tails.insert(0, seen)
        index_of.insert(0, {t: i for i, t in enumerate(seen)})
    lead = [np.array([t[0] for t in tails[d]]) for d in range(ndim)]
    ptr = [np.array([index_of[d + 1][t[1:]] for t in tails[d]]) for d in range(ndim)]
    perm = np.array([index_of[0][tuple(row)] for row in quanta])
    return lead, ptr, perm


def assemble(f, A, B, lead, ptr, perm, npts, max_gather=2**24):
    """M_kl = sum_n f_n prod_d A_d[k_d, n_d] prod_d B_d[l_d, n_d].

    A_d and B_d are the 1-D tables: phi for an ordinary factor, dphi for a
    differentiated one.  One dimension is contracted per iteration, so psi and
    dpsi are never formed on the full grid.

    Gathering the level-(d+1) tails up to level d expands the working array by
    (m_d / m_{d+1})**2 before the quadrature index is summed away, and that
    expansion -- not the result -- dominates memory at large pmax.  The
    quadrature index is therefore contracted in chunks of at most
    ``max_gather`` elements with :func:`jax.lax.scan`, which holds one chunk
    live at a time.  A python loop would do that in the forward pass only: it
    transposes to independent terms, all of which the backward pass allocates
    at once.  ``step`` is kept a divisor of the number of quadrature points so
    the chunks are equal, and covers the whole axis when everything fits.
    """
    X = f.reshape(tuple(npts) + (1, 1))
    for d in range(len(npts) - 1, -1, -1):
        Ad, Bd = A[d][lead[d]], B[d][lead[d]]           # (m_d, n_d)
        m, n = Ad.shape[0], npts[d]
        n_out = int(np.prod(npts[:d])) * m**2
        step = max(1, min(n, max_gather // max(n_out, 1)))
        while n % step:
            step -= 1

        # scan over the quadrature index of this dimension, in chunks of `step`
        Xj = jnp.moveaxis(X, -3, 0).reshape((n // step, step) + X.shape[:d] + X.shape[-2:])
        Aj = Ad.T.reshape(n // step, step, m)
        Bj = Bd.T.reshape(n // step, step, m)

        def body(Y, arg):
            Xs, As, Bs = arg
            Xg = jnp.take(jnp.take(Xs, ptr[d], axis=-2), ptr[d], axis=-1)
            return Y + jnp.einsum("j...pq,jp,jq->...pq", Xg, As, Bs), None

        X, _ = jax.lax.scan(
            body, jnp.zeros(tuple(npts[:d]) + (m, m)), (Xj, Aj, Bj))
    return X[np.ix_(perm, perm)]

def make_energy_fns(x, w, basis, n_levels, chunk):
    """Build ``levels(transf)`` and ``loss(transf)`` for a fixed grid/basis."""

    phi, dphi, lead, ptr, perm, npts = basis

    def grid_quantities(transf):
        """G-matrix, Podolsky A-vector and potential at every grid point.

        Evaluated in chunks with lax.map, which is a scan, so the backward pass
        holds one chunk of the flow's tape at a time instead of all of it.
        jax.checkpoint recomputes each chunk rather than storing it.
        """
        tc = TransformedCoordinateSystem(base_coords, transf)
        keo = KEO(tc)

        def det_g(q):
            # vibration + rotation block (6x6): the rotational part contributes
            return jnp.linalg.det(keo._gmat(q)[:NDOF + 3, :NDOF + 3])

        def at_point(q):
            # A = -1/4 grad ln det g -- one derivative order less than the
            # Watson pseudo-potential, which is the whole point of Podolsky here
            det, ddet = jax.value_and_grad(det_g)(q)
            return keo.Gmat(q)[:NDOF, :NDOF], -0.25 * ddet / det, transf.inverse(q)

        # only the flow needs rematerialising, so the chunked pass returns the
        # physical geometries and the potential is evaluated on them afterwards.
        # That also keeps a Fortran potential out of jax.checkpoint: it is a
        # custom_vjp over an FFI call and so has no forward-mode rule.
        G, A, q_phys = jax.lax.map(jax.checkpoint(jax.vmap(at_point)),
                                   x.reshape(-1, chunk, NDOF))
        V = jax.vmap(pes0)(q_phys.reshape(-1, NDOF))
        return G.reshape(-1, NDOF, NDOF), A.reshape(-1, NDOF), V

    def hamiltonian(transf):

        G, A, V = grid_quantities(transf)
        GA = jnp.einsum("nij,nj->ni", G, A)          # (N, 3)
        AGA = jnp.einsum("ni,ni->n", A, GA)          # (N,)

        # Podolsky:  T = 0.5 (p + A)^T G (p + A), no Watson pseudo-potential.
        # The A.G.A term multiplies psi on both sides, so it rides along with
        # the potential in a single contraction.
        Vmat = assemble((V + 0.5 * AGA) * w, phi, phi, lead, ptr, perm, npts)

        # T1_kl = sum_n W_n sum_ij dpsi_nki G_nij dpsi_nlj
        T1 = jnp.zeros_like(Vmat)
        for i in range(NDOF):
            for j in range(NDOF):
                Am = [dphi[d] if d == i else phi[d] for d in range(NDOF)]
                Bm = [dphi[d] if d == j else phi[d] for d in range(NDOF)]
                T1 = T1 + assemble(w * G[:, i, j], Am, Bm, lead, ptr, perm, npts)

        # cross terms  dpsi (G A) psi  and its transpose
        T2 = jnp.zeros_like(Vmat)
        for i in range(NDOF):
            Am = [dphi[d] if d == i else phi[d] for d in range(NDOF)]
            T2 = T2 + assemble(w * GA[:, i], Am, phi, lead, ptr, perm, npts)

        H = 0.5 * T1 + 0.5 * (T2 + T2.T) + Vmat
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

    # --smoke: tiny basis, grid and run, only to check that the script works
    SMOKE = "--smoke" in sys.argv

    PMAX = 6 if SMOKE else 10
    NDOF = 3
    PES_BACKEND = "python"   # "python" or "fortran"
    N_LEVELS = 10 # number of target energies
    N_EPOCHS = 2 if SMOKE else 100
    N_QUAD = (8, 10) if SMOKE else (20, 30)   # Gauss-Hermite points: stretches, bend
    CHUNK = 512   # grid points per chunk of the flow evaluation

    masses = molecular_masses([Atom.S, Atom.D, Atom.D])
    base_coords = xy2.Valence(masses)

    transf = H2SIResNetTransformation(trainable=True)

    # potential backend: "python" (pure JAX) or "fortran" (Enzyme/FFI).
    # Built once, outside the loss: FortranPES opens its shared library and
    # registers FFI targets in the constructor, so it must not be rebuilt per
    # trace -- inside the loss it is rebound with .rebind().
    if PES_BACKEND == "fortran":
        pes0 = AzzamFortran(base_coords)
    else:
        pes0 = Azzam(base_coords)

    # pmax=10, weights=[2,2,1] → 91 basis functions; 15^3=3375 >> 91
    xi, w = hermgauss(N_QUAD[0])
    xb, wb = hermgauss(N_QUAD[1])
    grids = np.meshgrid(*([xi] * 2 + [xb]), indexing="ij")
    w = np.prod(np.meshgrid(*([w] * 2 + [wb]), indexing="ij"), axis=0).flatten()

    x = np.stack(grids, axis=-1).reshape(-1, 3)

    # compute Hermite basis functions, kept as 1-D factors
    _, _, quanta = hermite_basis(np.zeros((1, 3)), weights=[2, 2, 1], pmax=PMAX)
    axes = [xi, xi, xb]
    npts = [len(xi), len(xi), len(xb)]
    phi, dphi = [], []
    for d in range(NDOF):
        p, dp = hermite_1d(axes[d], int(quanta[:, d].max()) + 1)
        phi.append(p)
        dphi.append(dp)
    lead, ptr, perm = build_tails(quanta)

    # Gauss-Hermite weights integrate against exp(-||x||²); convert to flat measure
    exp_factor = np.exp(np.sum(x**2, axis=1))   # (n_pts,)
    w = w * exp_factor

    while len(x) % CHUNK:      # equal chunks, so lax.map can be used
        CHUNK -= 1

    levels, loss = make_energy_fns(
        x, w, (phi, dphi, lead, ptr, perm, npts), n_levels=N_LEVELS, chunk=CHUNK)

    opt = optax.adam(1e-4)
    state = opt.init(transf)

    for epoch in range(1, N_EPOCHS+1):
        transf, state, value = train_step(transf, state)
        if epoch % 10 == 0:
            energies = np.asarray(levels(transf))
            print(f"epoch: {epoch}, loss: {value}")

    energies = np.asarray(levels(transf))
    print(f"Final energies:")
    print(f"epoch: {epoch}, ZPE: {energies[0]}, relative energies: {energies[1:]-energies[0]}")
