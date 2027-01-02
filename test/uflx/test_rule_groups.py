# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Rule precedence and type completion at mathematical group boundaries."""

from uflx.algorithms import rewrite
from uflx.nodes import Zero
from uflx.tensors import index


def test_rewrite_promotes_zero_without_restoring_unused_indices():
    i = index("i")
    original = Zero((2,), ((i, 3),), (), "complex")
    result = rewrite(original, lambda e: Zero((2,), (), (), "real"))
    assert result is Zero((2,), (), (), "complex")
