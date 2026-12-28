# SPDX-License-Identifier: MIT
"""Benchmark Piola transport on a triangle and an embedded triangle.

Run with python benchmarks/piola.py against each checkout with Basix installed.
Times cover symbolic pullback expansion, excluding finite element construction.
"""

from statistics import median
from time import process_time

import basix

from uflx.algorithms import walk
from uflx.calculus import curl, divergence
from uflx.forms import function, tensor_product, value_space
from uflx.geometry import create_mesh, pull_back, push_forward, reference_value
from uflx.passes import expand_pull_backs
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space


def cases(dimension):
    triangle = basix.CellType.triangle
    reference = cell(triangle)
    linear = basix.create_element(basix.ElementFamily.P, triangle, 1)
    geometry = tensor_product(function_space(reference, linear), value_space((dimension,)))
    mesh = create_mesh(function(geometry, "X"), value_space((dimension,)))

    expressions = {}
    for family, operator in ((basix.ElementFamily.RT, divergence), (basix.ElementFamily.N1E, curl)):
        space = function_space(mesh, basix.create_element(family, triangle, 1))
        field = function(space.reference_space, "field")
        physical = push_forward(field, mesh, space.law)
        restored = reference_value(physical, space)
        expressions[family.name] = pull_back(physical, mesh[0])
        expressions[operator.__name__] = pull_back(operator(physical, mesh), mesh[0])
        expressions[f"{family.name} round trip"] = pull_back(restored, mesh.topology[0])

    return expressions


def measure(expression, calls=10):
    expected = expand_pull_backs(expression)
    samples = []

    for _ in range(7):
        start = process_time()
        for _ in range(calls):
            result = expand_pull_backs(expression)

        samples.append((process_time() - start) * 1000 / calls)
        assert result is expected

    return median(samples), len(tuple(walk(expected)))


if __name__ == "__main__":
    print("Dimension, operation, median CPU ms per expansion, distinct result nodes")
    for dimension in (2, 3):
        for name, expression in cases(dimension).items():
            elapsed, size = measure(expression)
            print(f"{dimension} {name:16} {elapsed:8.3f} {size:4}")
