import jax.numpy as jnp
import jax
from typing import Union


def create_cubic_grid(d: int, n_max=1) -> jnp.array:
    """ Cubic d-dimensional grid of unit length symmetric w.r.t. (0,...,0). """
    n_step = 1  
    n_1d_axis = jnp.arange(-n_max, n_max + n_step, n_step)
    n_axes = jnp.tile(n_1d_axis[None], reps=(d,1))
    ns_grid = jnp.meshgrid(*n_axes)
    ns = jnp.vstack(ns_grid).reshape(d,-1).T  # ((2*n_max+1)**d, d)
    ns = ns[jnp.argsort(jnp.linalg.norm(ns, axis=-1))]  # sort by distance from the origin
    return ns


def coordinate_difference(r1: jnp.array, r2: jnp.array) -> jnp.array:
    """ Assumes `r1` and `r2` have the same shape (N,d) or (M,N,d) """
    return r1[...,None,:,:] - r2[...,:,None,:]  # (...,N,N,d)


def coordinate_difference_utri(x: jnp.array) -> jnp.array:
    """ Assumes `x` has shape (M,N,d), and returns only the upper, 
    triangular part of the M coordinate difference matrices of shape (N,N,d). """
    N = x.shape[1]
    utril_indices = jnp.triu_indices(N, 1)
    get_utril_fun = jax.vmap(lambda x: (x[None,:,:] - x[:,None,:])[utril_indices])
    return get_utril_fun(x)  # (M,N(N-1)/2,d)


def smallest_wavevectors_twist(L: Union[jnp.array,float], d: int, twist_angle: jnp.array, n_max=15, num_k_vec=None) -> jnp.array:
    ns = create_cubic_grid(d=d, n_max=n_max)
    ks = (2. * jnp.pi * ns + twist_angle) / L  # ((2*n_max+1)**d,d)
    if num_k_vec is None:
        return ks
    else:
        norms = jnp.linalg.norm(ks, axis=-1)
        mask = jnp.argsort(jax.lax.stop_gradient(norms))
        ks = ks[mask]
        return ks[:num_k_vec]  # take `num_k_vec` wavevectors with the smallest norm