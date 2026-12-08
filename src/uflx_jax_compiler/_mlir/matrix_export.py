"""Preserve matrix semantics in the StableHLO export, including under quadrature vmap."""

from functools import lru_cache

import jax


@lru_cache
def matrix_composite(operation, name, batch_rank=0):
    decomposition = operation
    for _ in range(batch_rank):
        decomposition = jax.vmap(decomposition)
    composite = jax.lax.composite(decomposition, name=name)

    # JAX's composite has no batching rule. Keep the matrix axes trailing and
    # describe the whole batch by one operation with a batched decomposition.
    wrapped = jax.custom_batching.custom_vmap(composite)

    @wrapped.def_vmap
    def batch(axis_size, in_batched, matrix):
        if not in_batched[0]:
            return composite(matrix), False
        return matrix_composite(operation, name, batch_rank + 1)(matrix), True

    differentiable = jax.custom_jvp(wrapped)

    @differentiable.defjvp
    def jvp(primals, tangents):
        return jax.jvp(decomposition, primals, tangents)

    return differentiable
