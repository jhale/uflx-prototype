# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from uflx.geometry import transformation_law


def test_dual_law_preserves_axis_order_and_negates_weight():
    law = transformation_law(("covariant", "contravariant"), 2)
    dual = transformation_law(("contravariant", "covariant"), -2)
    assert law.dual() is dual
    assert dual.dual() is law
