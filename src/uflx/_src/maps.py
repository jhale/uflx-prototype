# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from .nodes import DomainMap, PullBack

if TYPE_CHECKING:
    from .nodes.domains import AbstractCoordinateDomain, SpatialDomain
    from .nodes.expressions import AbstractExpression
    from .nodes.meshes import CellMap, SideMap
    from .nodes.topology import AbstractTopology


def domain_map(
    parameter_domain: AbstractCoordinateDomain | AbstractTopology | tuple[SpatialDomain, ...],
    parameterisation: AbstractExpression,
    ambient_domain: AbstractCoordinateDomain,
) -> DomainMap:
    return DomainMap(parameter_domain, parameterisation, ambient_domain)


def pull_back(expression: AbstractExpression, map: DomainMap | CellMap | SideMap) -> PullBack:
    return PullBack(expression, map)
