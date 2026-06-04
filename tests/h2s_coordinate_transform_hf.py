from pyhami.molecules.h2s.coords.iresnet import H2SIResNetTransformation
import jax.numpy as jnp

transf = H2SIResNetTransformation()


if __name__ == "__main__":
    q = jnp.array([1.3358387, 1.3358387, 1.6104242705])
    print("forward:", transf.forward(q))
    print("roundtrip:", transf.inverse(transf.forward(q)))
