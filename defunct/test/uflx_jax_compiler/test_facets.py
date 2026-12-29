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
from uflx.passes import expand_arithmetic
from uflx.tensors import index
from uflx_basix.facets import interface_chart, interface_normals, interface_values

from ..testutil import assert_clean, check_types, contains, keeps_static_type
from ..uflx.spaces import space
from ..uflx_basix.cells import reference_simplex
from ..uflx_basix.integrals import DIAGONAL, GEOMETRY, D
from ..uflx_basix.meshes import restrictions
from .quadrature import integrate_at
from .test_integrals import BOUNDARY

I = reference_simplex(1)
k, e = index("k"), index("e")


def edge_groups(mesh):
    (plus,) = restrictions(mesh, DIAGONAL, "+")
    (minus,) = restrictions(mesh, DIAGONAL, "-")
    interior = ((plus, minus),)
    boundary = tuple((f,) for f in restrictions(mesh, BOUNDARY, "inside"))
    return interior, boundary


INTERIOR, BOUNDARY_EDGES = edge_groups(D)

V = space("V", D)
u, w = function(V, "u"), function(V, "w")


def restricted(rnd, sides, i):
    f = rnd.choice(
        [
            u,
            w,
            gradient(u, D)[rnd.randrange(2)],
            coordinate(D)[rnd.randrange(2)],
            multiply(u, w),
            gradient(multiply(u, w), D)[rnd.randrange(2)],
        ]
    )
    return interface_values(f, sides)[i]


def integrand(rnd, sides):
    terms = []
    for _ in range(rnd.randrange(1, 3)):
        i = rnd.randrange(len(sides))
        pick = rnd.randrange(4)
        if pick == 0:
            terms.append(restricted(rnd, sides, i))
        elif pick == 1:
            terms.append(
                multiply(
                    restricted(rnd, sides, i),
                    interface_normals(sides)[i][rnd.randrange(2)],
                )
            )
        elif pick == 2:
            terms.append(
                add(restricted(rnd, sides, 0), multiply(num(-1), restricted(rnd, sides, -1)))
            )
        else:
            terms.append(num(rnd.choice([1, 2])))
    f = terms[0]
    for t in terms[1:]:
        f = add(f, t)
    if rnd.random() < 0.2:
        f = interface_normals(sides)[0]
    return f


def main(trials):
    x = coordinate(D)
    env = GEOMETRY | {
        u: {0: num(1) + x[0] + num(2) * x[1], 1: num(3) - x[0] * x[1]},
        w: num(2) + x[0] * x[1],
    }
    bad = dict(value=0, static=0, grammar=0)
    lazy, rejected = 0, 0
    for seed in range(trials):
        rnd = random.Random(seed)
        group = rnd.choice((INTERIOR, BOUNDARY_EDGES))
        e_int = sum(
            integral(integrand(random.Random(seed), faces), interface_chart(faces))
            for faces in group
        )
        out3 = integrals.expand_integrals(e_int)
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
            lazy += 1
            rejected += not pull_backs_expanded(out3)
        check_types(bad, e_int, out)
        if not keeps_static_type(e_int, out):
            bad["static"] += 1
        bad["grammar"] += not (pull_backs_expanded(out) and in_core_normal_form(out))
        result = integrate_at(out, env, degree=12)
        if not np.all(np.isfinite(result)):
            bad["value"] += 1
            if bad["value"] <= 3:
                print("nonfinite value", seed, result)
    print(
        f"{trials} facet integrals: {bad['value']} nonfinite values, "
        f"{bad['static']} static types changed, "
        f"{bad['grammar']} outside N5; "
        f"N5 rejected {rejected} of {lazy} inputs with a pull-back to expand"
    )
    return bad | dict(lazy=lazy, rejected=rejected)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)


def test_facets():
    assert_clean(main(60))
