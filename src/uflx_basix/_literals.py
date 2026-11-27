# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Convert real numerical arrays to UFLx literals."""

import numpy as np

from uflx.nodes import Float, ScalarType, Zero
from uflx.tensors import tensor


def table(values):
    """Convert a real numerical array into a UFLx literal."""
    values = np.asarray(values)
    if values.ndim == 0:
        return Float(float(values))
    if 0 in values.shape:
        return Zero(values.shape, (), (), ScalarType.real)
    return tensor(tuple(table(row) for row in values))
