# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types


def domain_map(
    source: nodes.AbstractCoordinateDomain
    | nodes.AbstractTopology
    | tuple[types.SpatialDomain, ...],
    parameterisation: nodes.AbstractExpression,
    target: types.Argument[nodes.AbstractCoordinateDomain],
) -> nodes.DomainMap:
    return nodes.DomainMap(source, parameterisation, target)


def pull_back(
    expression: nodes.AbstractExpression, map: nodes.DomainMap | nodes.CellMap | nodes.SideMap
) -> nodes.PullBack:
    return nodes.PullBack(expression, map)
