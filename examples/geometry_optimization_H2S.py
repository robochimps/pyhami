"""
Example: Geometry Optimization via Gradient Descent Through the PES
======================================================================

We locate the equilibrium geometry of H2S by minimizing the Tyuterev PES.
Two approaches are shown:

1. L-BFGS-B.
2. Scipy optimize function (does not require autodiff).

"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyhami.molecules.h2s.pes_tyuterev import pes

jax.config.update("jax_enable_x64", True)

if __name__ == "__main__":
    # Starting geometry — deliberately displaced from equilibrium
    q0 = jnp.array([1.45, 1.45, 100.0 * jnp.pi / 180.0])
    print(f"Initial geometry:")
    print(f"  r1 = {float(q0[0]):.4f} A,  r2 = {float(q0[1]):.4f} A,  "
      f"alpha = {float(jnp.degrees(q0[2])):.3f} deg")
    print(f"  V(q0) = {float(pes.energy(q0)):+.2f} cm-1")
    print()

    # 1.  L-BFGS-B with analytical gradient  (scipy wrapper)    
    
    print("--- L-BFGS-B with analytical gradient ---")

    energy_and_grad = jax.jit(jax.value_and_grad(pes.energy))

    def fg(q_np):
        V, g = energy_and_grad(jnp.asarray(q_np))
        return float(V), np.array(g)

    result = minimize(
        fg, x0=np.array(q0), method="L-BFGS-B", jac=True,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 200},
    )

    q_opt = jnp.asarray(result.x)
    print(f"Converged in {result.nit} iterations ({result.nfev} PES evaluations):")
    print(f"  r1    = {float(q_opt[0]):.7f} A    (published: 1.3359007 A)")
    print(f"  r2    = {float(q_opt[1]):.7f} A    (published: 1.3359007 A)")
    print(f"  alpha = {float(jnp.degrees(q_opt[2])):.5f} deg  (published: 92.265883 deg)")
    print(f"  V     = {float(pes.energy(q_opt)):+.8f} cm-1")
    print(f"  |grad| = {float(jnp.linalg.norm(pes.gradient(q_opt))):.3e} cm-1/A")
    print()

    
    # 2.  Simple gradient descent with Armijo backtracking line search
    print("--- Gradient descent with Armijo line search (100 steps) ---")

    q = q0
    history = []
    for step in range(100):
        V, g = energy_and_grad(q)
        g_norm = float(jnp.linalg.norm(g))
        history.append(float(V))

        # Armijo backtracking: start from step 1e-3, halve until sufficient decrease
        alpha_step = 1e-3
        for _ in range(20):
            q_try = q - alpha_step * g
            if float(pes.energy(q_try)) < float(V) - 1e-4 * alpha_step * g_norm**2:
                break
            alpha_step *= 0.5

        q = q_try
        if step % 20 == 0:
            print(f"  step {step:3d}: V = {float(V):+.4f} cm-1,  |g| = {g_norm:.3e}")
        if g_norm < 1e-6:
            print(f"  Converged at step {step}")
            break

    print(f"  Final:  V = {float(pes.energy(q)):+.6f} cm-1,  "
          f"r1 = {float(q[0]):.6f} A,  alpha = {float(jnp.degrees(q[2])):.4f} deg")
    print()