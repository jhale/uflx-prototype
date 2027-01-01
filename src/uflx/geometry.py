# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Geometric maps, traces and transformations between domains.

For a field u on D, traces(u, F) and normals(F) follow the side order
declared by domains.facet.
For distinct parents use traces((u, v), F), one field per incident side.
The trace of gradient(u) retains the full parent derivative. Applying gradient
to a trace differentiates along the facet, in ambient coordinates. A field
defined on F itself can be used directly, without a trace.

Use cell_map(D, i, x) to select cell i of a coordinate field x on a
reference topology. Use change_variables(a, x) for an integral on D or
an operator binding that integral. D and its field spaces stay fixed.

For M = domains.parametrised_domain(x, D), index M or its reference
topology by i to select the i-th cell. For a physical cell C,
cell_coordinates(C) gives its coordinates on the reference cell.

For a field u on M, pull_back(u, M[i]) reads its physical components on
cell i. For a field a on D, pull_back(a, x) evaluates
a at the points x on K. The map compose(outer, inner) applies inner first.

Use pull_back(u_hat, inverse(D), law) to define a physical field from reference
components. The law can be composition to keep components, covariant_piola
to preserve circulation, or contravariant_piola to preserve flux.
For an operator on transported spaces, use forms.compose with the space
expansions before lowering. To convert physical components back on a cell,
use transform_components with its Jacobian and inverse_map=True.

For a physical cell C and reference inclusion A, induced_domain(C, A)
composes their coordinates. Pass domain= to restrict and conormal to align
several sides on a common integration domain.
"""

from ._src.geometry import (
    change_variables,
    conormal,
    density,
    jacobian,
    measure_density,
    normals,
    piola_scale,
    trace_operators,
    traces,
)
from ._src.maps import (
    cell_coordinates,
    cell_map,
    compose,
    induced_coordinates,
    induced_domain,
    inverse,
    pull_back,
    restrict,
)
from ._src.nodes.domains import (
    ambient_dimension,
    ambient_domain,
    coordinate_shape,
    intrinsic_dimension,
    reference_topology,
)
from ._src.nodes.mapped import mapped_shape
from ._src.nodes.maps import Coordinates
from ._src.rules.coordinates import transform_components
from ._src.transformations import (
    composition,
    contravariant_piola,
    covariant_piola,
    dual_law,
    transformation_law,
)

__all__ = [
    "Coordinates",
    "ambient_dimension",
    "ambient_domain",
    "cell_coordinates",
    "cell_map",
    "change_variables",
    "compose",
    "composition",
    "conormal",
    "contravariant_piola",
    "coordinate_shape",
    "covariant_piola",
    "density",
    "dual_law",
    "induced_coordinates",
    "induced_domain",
    "intrinsic_dimension",
    "inverse",
    "jacobian",
    "mapped_shape",
    "measure_density",
    "normals",
    "piola_scale",
    "pull_back",
    "reference_topology",
    "restrict",
    "trace_operators",
    "traces",
    "transform_components",
    "transformation_law",
]
