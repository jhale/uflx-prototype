# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pytest

from uflx.geometry import dual_law, transformation_law


def test_dual_law_preserves_axis_order_and_negates_weight():
    law = transformation_law(("covariant", "contravariant"), 2)
    dual = transformation_law(("contravariant", "covariant"), -2)
    assert dual_law(law) == dual
    assert dual_law(dual) == law


def test_law_is_plain_data():
    law = transformation_law(("covariant",), 0)
    assert type(law) is tuple
    assert law == (("covariant",), 0)


def test_invalid_laws():
    with pytest.raises(ValueError, match="unknown variance"):
        transformation_law(("unknown",), 1)

    with pytest.raises(TypeError, match="integer"):
        transformation_law((), True)
