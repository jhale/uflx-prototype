# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Alpha fingerprints preserve lexical identity and support cache reuse."""

from uflx._src.algorithms.alpha_equivalence import alpha_equivalent
from uflx._src.algorithms.alpha_hash import alpha_hash
from uflx._src.algorithms.substitution import rename_bound
from uflx.calculus import integral
from uflx.forms import form, rebind

from ..uflx.test_alpha_hash import assert_same
from .test_alpha_equivalence import geometry


def test_outer_dependent_metadata():
    x, y, c = geometry()
    original = form(integral(c, c.domain), (x,))
    renamed = rename_bound(original, {x: y})
    assert_same(original, renamed)
    assert not alpha_equivalent(original.expression, renamed.expression)
    assert alpha_hash(original.expression) != alpha_hash(renamed.expression)


def test_rebind_geometry_fingerprints():
    x, y, c = geometry()
    original = form(integral(c, c.domain), (x,))
    renamed = rebind(original, {x: y})
    assert_same(original, renamed)
    assert alpha_hash(original.expression) != alpha_hash(renamed.expression)
