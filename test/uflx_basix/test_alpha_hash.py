# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Alpha fingerprints preserve lexical identity and support cache reuse."""

from uflx._src.algorithms.alpha_equivalence import alpha_equivalent
from uflx._src.algorithms.alpha_hash import alpha_hash
from uflx.arithmetic import num
from uflx.calculus import integral
from uflx.forms import form, function, partial, rebind

from ..uflx.test_alpha_hash import assert_same
from .test_alpha_equivalence import geometry


def test_rebinding_mesh_coordinates_preserves_the_form_fingerprint():
    x, y, c = geometry()
    original = form(integral(c, c.domain), (x,))
    renamed = rebind(original, {x: y})
    assert_same(original, renamed)
    assert not alpha_equivalent(original.expression, renamed.expression)
    assert alpha_hash(original.expression) != alpha_hash(renamed.expression)


def test_inner_coordinate_binder_shadows_a_slot_on_its_mesh():
    x, _, c = geometry()
    p = function(c.space, "p")

    def nested(slot, coefficient):
        term = integral(coefficient, coefficient.domain)
        # The zero form is linear in both slots and still contains the coefficient.
        return form(form(term - term, (x,)), (slot,))

    original = nested(slot=c, coefficient=c)
    renamed = rebind(original, {c: p})
    assert renamed is nested(slot=p, coefficient=c)
    assert partial(original, {c: num(7)}) is original.expression
    assert_same(original, renamed)

    different = nested(slot=p, coefficient=p)
    assert not alpha_equivalent(original, different)
    assert alpha_hash(original) != alpha_hash(different)
