# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Find free occurrences and substitute without capture.

Use ``is`` to compare expressions up to renaming of bound variables.
Free names, labels and the order of operations still matter.

For read-only analysis, ``binder.canonical`` gives the stored body and
declarations without constructing fresh names. Keep them together. Two
unrelated binders can reuse the same slot. Never combine their bodies,
return a slot as a free variable or pass it to a user callback. Include
the enclosing scope in cache keys when a result depends on a slot.

Use ``binder.opened`` for a cached view with ordinary names, or
``open_scope(binder)`` for fresh names on each call.

Use occurs and replace for construction dependencies. Use occurs_in_values
and value_substitution to operate on mathematical operands while preserving
labels and types.
"""

from ._src.binding.occurrence import free_variables, occurs, occurs_in_values
from ._src.binding.scope import open_scope
from ._src.binding.substitution import replace, value_substitution

__all__ = [
    "free_variables",
    "occurs",
    "occurs_in_values",
    "open_scope",
    "replace",
    "value_substitution",
]
