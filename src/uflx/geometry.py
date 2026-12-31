# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Domains, geometric maps and transformations between domains.

On a named domain D, use facet("B", D) for a boundary or facet("F", D, D)
for an interior facet. Integrate directly over the resulting domain. For a
field u on D, traces(u, F) and normals(F) follow the declared side order.
For distinct parents use traces((u, v), F), one field per incident side.
The trace of gradient(u) retains the full parent derivative. Applying gradient
to a trace differentiates along the facet, in ambient coordinates. A field
defined on F itself can be used directly, without a trace.

Use pull_back(u, M) to evaluate u at the points of a chart M. This keeps
all physical components. Use reference_value(u) to read a mapped function's
reference components. Use reference_components(e, V) to express a physical
field e in the reference components of V. Its law can be composition
to keep components, covariant_piola to preserve circulation, or
contravariant_piola to preserve flux. Use push_forward(u_hat, M, V.law)
to define a physical field from its reference components.

Use coordinate_chart(x, D) to parametrise a named domain D by a coordinate
field x. Use coordinate_chart(x) when only its image matters. Index a chart
or topology by i to select its i-th cell. For a physical cell C,
cell_coordinates(C) gives its coordinate field on the reference cell.

Use domain_map(K, x, D) to read fields on D at the points x on K. The map
compose(outer, inner) applies inner first and preserves the outer target.

For a physical cell C and reference inclusion A, induced_chart(C, A)
composes their coordinates. Pass chart= to restrict and conormal to align
several sides on a common integration domain.
"""

from ._src.geometry import (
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
    compose,
    coordinate_chart,
    domain_map,
    induced_chart,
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
from ._src.rules.coordinates import transform_components
from ._src.spaces import domain, facet
from ._src.transformations import (
    composition,
    contravariant_piola,
    covariant_piola,
    dual_law,
    push_forward,
    reference_components,
    reference_value,
    transformation_law,
)

__all__ = [
    "ambient_dimension",
    "ambient_domain",
    "cell_coordinates",
    "compose",
    "composition",
    "conormal",
    "contravariant_piola",
    "coordinate_chart",
    "coordinate_shape",
    "covariant_piola",
    "density",
    "domain",
    "domain_map",
    "dual_law",
    "facet",
    "induced_chart",
    "intrinsic_dimension",
    "jacobian",
    "mapped_shape",
    "measure_density",
    "normals",
    "piola_scale",
    "pull_back",
    "push_forward",
    "reference_components",
    "reference_topology",
    "reference_value",
    "restrict",
    "trace_operators",
    "traces",
    "transform_components",
    "transformation_law",
]
