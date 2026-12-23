# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Alpha fingerprints preserve lexical identity and support cache reuse."""

from uflx.arithmetic import num
from uflx.binding import alpha_equivalent, replace
from uflx.calculus import integral
from uflx.forms import form, function, partial

from ..uflx.test_alpha_hash import assert_same
from .test_alpha_equivalence import geometry


def test_rebinding_mesh_coordinates_preserves_the_form_fingerprint():
    x, y, c = geometry()
    original = form(integral(c, c.domain), (x,))
    renamed = form(replace(integral(c, c.domain), {x: y}), (y,))
    assert_same(original, renamed)
    assert original is renamed
    assert partial(original, {0: x}).canonical_digest != partial(renamed, {0: y}).canonical_digest


def test_inner_coordinate_binder_shadows_a_slot_on_its_mesh():
    x, _, c = geometry()
    p = function(c.space, "p")

    def nested(slot, coefficient):
        term = integral(coefficient, coefficient.domain)
        # The zero form is linear in both slots and still contains the coefficient.
        return form(form(term - term, (x,)), (slot,))

    original = nested(slot=c, coefficient=c)
    renamed = nested(slot=p, coefficient=c)
    assert renamed is original
    assert alpha_equivalent(partial(original, {0: num(7)}), original.opened.body)
    assert_same(original, renamed)

    different = nested(slot=p, coefficient=p)
    assert not alpha_equivalent(original, different)
    assert original.canonical_digest != different.canonical_digest
