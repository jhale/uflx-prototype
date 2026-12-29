# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import random
import sys

import numpy as np

from uflx._src.nodes import Coordinate, DomainMap, Function, Gradient, PullBack
from uflx._src.passes import integrals
from uflx._src.passes.contracts import in_core_normal_form
from uflx._src.passes.lowering import lower_spatial
from uflx._src.passes.pullbacks import pull_backs_expanded
from uflx.arithmetic import add, multiply, num
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import function
from uflx.geometry import coordinate_chart
from uflx.passes import expand_arithmetic
from uflx.tensors import component_tensor, index, index_sum, tensor
from uflx_basix.facets import interface_chart, interface_normals, interface_values

from ..testutil import assert_clean, check_types, contains, keeps_static_type
from ..uflx.spaces import space
from ..uflx_basix.cells import reference_simplex
from ..uflx_basix.surface import FOLD, GEOMETRY, M
from .quadrature import integrate_at
from .test_facets import edge_groups

I = reference_simplex(1)
k, i = index("k"), index("i")

bump = tensor((num(1), num(-1), num(2)))
kk = index("kk")


def deform(z):
    # A smooth map of R^3 applied to the point z.
    return component_tensor(
        add(
            z[kk],
            multiply(
                multiply(num(0.2), multiply(z[0], z[1])),
                bump[kk],
            ),
        ),
        kk,
    )


# The same curved surface written as a mesh, with the cells of M deformed, so it has sides.
C = coordinate_chart(deform(FOLD))


EDGES = {M: edge_groups(M), C: edge_groups(C)}

u = function(space("V", M), "u")
x = coordinate(M)
ENV = GEOMETRY | {u: {0: num(1) + x[0] + num(2) * x[1] - x[2], 1: num(3) - x[0] * x[2] + x[1]}}


def field(rnd, dom):
    Z = coordinate(dom)
    g = add(multiply(Z[0], Z[1]), Z[2])
    h = multiply(Z[2], Z[2])
    grad = lambda q: gradient(q, dom)
    return rnd.choice(
        [
            g,
            grad(g)[rnd.randrange(3)],
            index_sum(multiply(grad(g)[i], grad(h)[i]), i),
            multiply(h, grad(h)[rnd.randrange(3)]),
            num(2),
        ]
    )


def edge_integrand(rnd, D, sides):
    i = rnd.randrange(len(sides))
    Z = coordinate(D)
    g = add(multiply(Z[0], Z[1]), Z[2])
    f = rnd.choice(
        ([u, gradient(u, M)[rnd.randrange(3)]] if D == M else [])
        + [
            Z[rnd.randrange(3)],
            gradient(g, D)[rnd.randrange(3)],
        ]
    )
    n = interface_normals(sides)[i]
    values = interface_values(f, sides)
    return rnd.choice(
        [
            values[i],
            multiply(values[i], n[rnd.randrange(3)]),
            n,
            values[0] - values[-1],
        ]
    )


def check(name, e, env, bad, rows):
    out3 = integrals.expand_integrals(e)
    out = lower_spatial(out3)
    out = expand_arithmetic(out)
    if contains(
        out3,
        lambda n: (
            isinstance(n, PullBack)
            and isinstance(n.map, DomainMap)
            and n.map.is_cell
            and not isinstance(n.expression, (Function, Coordinate, PullBack, Gradient))
        ),
    ):
        bad["lazy"] += 1
        bad["rejected"] += not pull_backs_expanded(out3)
    check_types(bad, e, out)
    if not keeps_static_type(e, out):
        bad["static"] += 1
    bad["grammar"] += not (pull_backs_expanded(out) and in_core_normal_form(out))
    result = integrate_at(out, env, degree=12)
    if not np.all(np.isfinite(result)):
        bad["value"] += 1
        if bad["value"] <= 3:
            print("nonfinite value", name, result)


def main(trials):
    bad = dict(value=0, static=0, grammar=0, lazy=0, rejected=0)
    for seed in range(trials):
        rnd = random.Random(seed)
        kind = rnd.choice(["surface", "curved surface", "edges", "curved edges"])
        if kind == "surface":
            e_int = integral(field(rnd, M), M)
        elif kind == "curved surface":
            e_int = integral(field(rnd, C), C)
        else:
            D = C if kind == "curved edges" else M
            group = rnd.choice(EDGES[D])
            e_int = sum(
                integral(edge_integrand(random.Random(seed), D, faces), interface_chart(faces))
                for faces in group
            )
        check(f"{kind} {seed}", e_int, ENV, bad, None)
    print(
        f"{trials} integrals on a surface in R^3: {bad['value']} nonfinite values, "
        f"{bad['static']} static types changed, "
        f"{bad['grammar']} outside N5; "
        f"N5 rejected {bad['rejected']} of {bad['lazy']} inputs with a pull-back to expand"
    )
    return bad


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)


def test_surface():
    assert_clean(main(60))
