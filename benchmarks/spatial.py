# SPDX-License-Identifier: MIT
"""Compare full spatial rounds with stopping after three unchanged passes.

Run with python benchmarks/spatial.py from an installation with Basix.
"""

from statistics import median
from time import process_time

import basix

from uflx._src.passes.spatial import lower_spatial
from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import form, function, partial, tensor_product, value_space
from uflx.geometry import coordinate_chart, domain_map, pull_back
from uflx.passes import apply_derivatives, apply_gradients, expand_integrals, expand_pull_backs
from uflx.tensors import tensor
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space


def cases():
    triangle = basix.CellType.triangle
    reference = cell(triangle)
    linear = basix.create_element(basix.ElementFamily.P, triangle, 1)
    quadratic = basix.create_element(basix.ElementFamily.P, triangle, 2)
    geometry = tensor_product(function_space(reference, linear), value_space((2,)))
    mesh = coordinate_chart(function(geometry, "X"))
    space = function_space(mesh, quadratic)
    u, v = function(space, "u"), function(space, "v")
    stiffness = gradient(u, mesh) @ gradient(v, mesh)

    line = cell(basix.CellType.interval)
    x = coordinate(line)[0]
    phi = domain_map(line, tensor((num(1) + num(2) * x,)), line)
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    w = function(function_space(line, element), "w")
    action = partial(gradient(form(x * w, w), line), x * x)

    return {
        "mass": expand_integrals(integral(u * v, mesh)),
        "Poisson": expand_integrals(integral(stiffness, mesh)),
        "nonlinear": pull_back(gradient(u * v, mesh), mesh[0]),
        "action": pull_back(action, phi),
    }


def stop_after_unchanged_passes(f):
    """Count successive unchanged passes across round boundaries."""
    passes = (expand_pull_backs, apply_gradients, apply_derivatives)
    seen = {f}
    unchanged = 0

    for _ in range(8):
        for transform in passes:
            out = transform(f)
            if out == f:
                unchanged += 1
                if unchanged == len(passes):
                    return out
            else:
                unchanged = 0

            f = out

        if f in seen:
            raise ValueError("spatial lowering cycle", f)

        seen.add(f)

    raise ValueError("spatial lowering did not converge after 8 rounds", f)


def measure(expression, repeats=16, calls=4):
    expected = lower_spatial(expression)
    methods = (lower_spatial, stop_after_unchanged_passes)
    samples = {method: [] for method in methods}

    for i in range(repeats):
        for method in methods if i % 2 else reversed(methods):
            start = process_time()
            for _ in range(calls):
                result = method(expression)
                if result is not expected:
                    raise AssertionError("spatial lowering results differ")

            samples[method].append((process_time() - start) * 1000 / calls)

    return median(samples[lower_spatial]), median(samples[stop_after_unchanged_passes])


if __name__ == "__main__":
    print("Median CPU milliseconds per call")
    print("case              full    early   saving")
    for name, expression in cases().items():
        full, early = measure(expression)
        print(f"{name:12} {full:9.3f} {early:8.3f} {1 - early / full:8.1%}")
