# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from uflx.geometry import density, jacobian
from uflx.tensors import inverse

from ..testutil import contains
from .surface import M


def test_density_and_inverse_jacobian_share_the_jacobian():
    m = M[0]
    J = jacobian(m)
    assert contains(density(m), lambda n: n is J)
    assert contains(inverse(jacobian(m)), lambda n: n is J)
