# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Fingerprints of canonical expressions."""

from __future__ import annotations

from .. import nodes


def alpha_hash(expression: nodes.Base) -> int:
    """Return the construction digest after abstracting bound names."""
    return expression.canonical_digest
