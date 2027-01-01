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
and D may be embedded.

Use forms.compose(u, F) for a coordinate field and forms.apply(u, p) for
a point. Group independent cell fields as forms.variable("u", (V, V)).
Use conormal(F, A, n) for the unit conormal along a facet parametrised
by F composed with A.

Use transport(u_hat, D, law) to define a physical field from reference
components. The law can be composition to keep components, covariant_piola
to preserve circulation, or contravariant_piola to preserve flux.
For an operator on transported spaces, use forms.compose with the space
expansions before lowering. To convert physical components back on a cell,
use transform_components with its Jacobian and inverse_map=True.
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
from ._src.nodes.domains import (
    ambient_dimension,
    ambient_domain,
    coordinate_shape,
    intrinsic_dimension,
)
from ._src.nodes.mapped import mapped_shape
from ._src.rules.coordinates import transform_components
from ._src.transformations import (
    composition,
    contravariant_piola,
    covariant_piola,
    dual_law,
    transformation_law,
    transport,
)

__all__ = [
    "ambient_dimension",
    "ambient_domain",
    "change_variables",
    "composition",
    "conormal",
    "contravariant_piola",
    "coordinate_shape",
    "covariant_piola",
    "density",
    "dual_law",
    "intrinsic_dimension",
    "jacobian",
    "mapped_shape",
    "measure_density",
    "normals",
    "piola_scale",
    "trace_operators",
    "traces",
    "transform_components",
    "transformation_law",
    "transport",
]
