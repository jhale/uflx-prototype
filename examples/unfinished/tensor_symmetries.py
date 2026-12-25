# SPDX-License-Identifier: MIT
"""Build a NumPy basis from axis permutations with signs +1 or -1.

For elasticity, the first two permutations exchange indices in each pair.
The third exchanges the pairs. The resulting 21 coefficients multiply
ordinary constant fourth-order tensors.

>>> from uflx_extensions.symmetry import symmetry_basis
>>> from uflx.forms import function, value_space
>>> from uflx.tensors import index, index_sum
>>> from uflx_extensions.literals import array
>>> B = array(symmetry_basis((3, 3, 3, 3), elasticity))
>>> c = function(value_space((21,)), "c")
>>> a = index("a")
>>> C = index_sum(c[a] * B[a], (a,))
>>> C.value_shape
(3, 3, 3, 3)
"""

elasticity = (
    ((1, 0, 2, 3), 1),
    ((0, 1, 3, 2), 1),
    ((2, 3, 0, 1), 1),
)
