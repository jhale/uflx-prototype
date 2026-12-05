# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from .nodes import Index
from .typing.nodes import Construction


def index(label: str | tuple[Construction, ...]) -> Index:
    return Index(label)
