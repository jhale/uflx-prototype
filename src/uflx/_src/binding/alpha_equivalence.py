# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Exact comparison of expression graphs modulo renaming of bound names."""

from __future__ import annotations

from .. import nodes
from ..nodes.base import construction_equal, construction_field
from ..types import Construction


def alpha_equivalent(left: nodes.Base, right: nodes.Base) -> bool:
    """Check whether two expressions differ only in the names they bind.

    Bound arguments and summed indices may be renamed consistently.
    Free names, labels and the order of operations still matter.

    **Simple** — Rename a form argument.

    >>> from uflx.binding import alpha_equivalent
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> u, v = (function(euclidean_space(), name) for name in ("u", "v"))
    >>> alpha_equivalent(form(u, (u,)), form(v, (v,)))
    True
    >>> alpha_equivalent(u, v)
    False

    **Advanced** — Compare sums written with different dummy indices.

    >>> from uflx.binding import alpha_equivalent
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.tensors import index, index_sum
    >>> v = function(euclidean_space((3,)), "v")
    >>> i, j = index("i"), index("j")
    >>> alpha_equivalent(index_sum(v[i] * v[i], (i,)), index_sum(v[j] * v[j], (j,)))
    True
    """
    # Skip shared subgraphs outside binders. At the first binder on each
    # path the entire scope can be compared by interned identity.
    pending: list[tuple[Construction, Construction]] = [(left, right)]
    seen: set[tuple[nodes.Base, nodes.Base]] = set()
    while len(pending) > 0:
        a, b = pending.pop()
        if a is b:
            continue
        if type(a) is not type(b):
            return False
        if isinstance(a, tuple) and isinstance(b, tuple):
            if len(a) != len(b):
                return False
            pending.extend(zip(a, b, strict=True))
        elif isinstance(a, nodes.Base) and isinstance(b, nodes.Base):
            if (a, b) in seen:
                continue
            seen.add((a, b))
            if a.scope != ():
                if a.canonical is not b.canonical:
                    return False
                continue
            for field in a.construction_fields:
                x, y = construction_field(a, field), construction_field(b, field)
                if field not in a.labels:
                    pending.append((x, y))
                elif not construction_equal(x, y):
                    return False
        elif not construction_equal(a, b):
            return False
    return True
