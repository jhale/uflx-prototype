# SPDX-License-Identifier: MIT
"""Compare reference integration and shape differentiation across checkouts.

Run with python benchmarks/integration.py from an installation with Basix.
"""

from statistics import median
from time import process_time

import basix

from uflx._src.passes.integrals import expand_reference_integrals
from uflx.algorithms import walk
from uflx.calculus import coordinate, directional_derivative, integral
from uflx.forms import function, tensor_product, value_space
from uflx.geometry import coordinate_chart
from uflx.passes import lower
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space


def cases():
    interval = basix.CellType.interval
    ref = cell(interval)
    linear = function_space(ref, basix.create_element(basix.ElementFamily.P, interval, 1))
    space = tensor_product(linear, value_space((1,)))
    x, h = function(space, "x"), function(space, "h")
    mesh = coordinate_chart(x)
    domain = ((mesh, mesh), ref)
    z = coordinate(domain)
    energy = integral(z[0] * z[1] + z[2], domain)
    single = integral(coordinate(mesh)[0], mesh)
    variation = directional_derivative(energy, x, h)

    return {
        "single mesh": lambda: expand_reference_integrals(single, varying=()),
        "nested product": lambda: expand_reference_integrals(energy, varying=(x,)),
        "shape derivative": lambda: lower(variation),
    }


def measure(evaluate, calls):
    expected = evaluate()
    samples = []

    for _ in range(7):
        start = process_time()
        for _ in range(calls):
            result = evaluate()

        samples.append((process_time() - start) * 1000 / calls)
        assert result is expected

    return median(samples), len(tuple(walk(expected)))


if __name__ == "__main__":
    print("Operation, median CPU ms per call, distinct result nodes")
    for name, evaluate in cases().items():
        elapsed, size = measure(evaluate, 10)
        print(f"{name:18} {elapsed:8.3f} {size:4}")
