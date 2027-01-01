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

For a single parametrisation F from K to D, change_variables(a, F)
integrates compose(f, F) * density(F) over K for each integral of f on D.
An enclosing operator keeps its argument spaces. K must be full-dimensional
and D may be embedded. Cell selection is a separate operation.

Use cell_map(D, i, x) to select cell i of a coordinate field x on a
reference topology. Use pull_back(u, cell) for a selected cell,
forms.compose(u, F) for a coordinate field and forms.apply(u, p) for a point.

For repeated cell selections, M = parametrisation(x, D) groups x and D
outside the graph. M[i] is cell_map(D, i, x). Only the selected cell
carries geometry into the graph.

Use transport(u_hat, D, law) to define a physical field from reference
components. The law can be composition to keep components, covariant_piola
to preserve circulation, or contravariant_piola to preserve flux.
For an operator on transported spaces, use forms.compose with the space
expansions before lowering. To convert physical components back on a cell,
use transform_components with its Jacobian and inverse_map=True.

For a physical cell C and reference inclusion A, induced_map(C, A)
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
    induced_coordinates,
    induced_map,
    parametrisation,
    pull_back,
    restrict,
    transport,
)
from ._src.nodes.domains import (
    ambient_dimension,
    ambient_domain,
    coordinate_shape,
    intrinsic_dimension,
    reference_topology,
)
from ._src.nodes.mapped import mapped_shape
from ._src.rules.coordinates import transform_components
from ._src.transformations import (
    composition,
    contravariant_piola,
    covariant_piola,
    dual_law,
    transformation_law,
)

__all__ = [
    "ambient_dimension",
    "ambient_domain",
    "cell_coordinates",
    "cell_map",
    "change_variables",
    "composition",
    "conormal",
    "contravariant_piola",
    "coordinate_shape",
    "covariant_piola",
    "density",
    "dual_law",
    "induced_coordinates",
    "induced_map",
    "intrinsic_dimension",
    "jacobian",
    "mapped_shape",
    "measure_density",
    "normals",
    "parametrisation",
    "piola_scale",
    "pull_back",
    "reference_topology",
    "restrict",
    "trace_operators",
    "traces",
    "transform_components",
    "transformation_law",
    "transport",
]
