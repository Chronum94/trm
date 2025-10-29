import jax
import flax.nnx as nnx
from functools import partial


class IRModule(nnx.Module):
    """Inner Recursive Module"""
    def __init__(self, net1, net2, n=6):
        self.net1 = net1
        self.net2 = net2
        self.n = n

    def __call__(x, y, z):
        z = jax.lax.fori_loop(0, self.n, lambda z: self.net1(x, y, z), z)
        y = self.net2(y, z)
        return y, z


class TRModule(nnx.Module):
    """Tiny Recursive Module"""
    def __init__(self, inner_module, n):
        self.inner_module = inner_module
        self.n = n

    def __call__(self, x, y, z):
        for i in range(self.n - 1):
            y, z = jax.lax.stop_gradient(self.inner_module(x, y, z))
        y, z = self.inner_module(x, y, z)
        return y, z
