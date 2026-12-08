"""Static signatures of algebraic zero rewrites."""

from uflx.algorithms import simplify
from uflx.arithmetic import num
from uflx.forms import form, function
from uflx.nodes import Zero
from uflx.tensors import broadcast_to, index, index_sum

from .spaces import space


def test_indexed_zero_keeps_shape_type_and_free_indices():
    i = index("i")
    x = function(space("V", None, scalar_type="real"), "x")
    component = broadcast_to(num(0.0), (3,))[i]
    product = component * (num(1j) * x)
    result = simplify(product)
    assert result is Zero((), ((i, 3),), (), "complex")
    assert simplify(index_sum(product, (i,))) is Zero((), (), (), "complex")


def test_zero_product_preserves_form_axis():
    V = space("V", None, scalar_type="real")
    v = function(V, "v")
    linear = form(v, (v,))
    assert simplify(num(0) * linear) is Zero((), (), (V,), "real")
    assert simplify(linear * num(1.0)) is linear


def test_full_contraction_of_symmetric_parts():
    V = space("matrix", None, (3, 3), "real")
    a, b = (function(V, name) for name in ("a", "b"))
    i, j = index("i"), index("j")
    half = num(0.5)
    left = half * (a[i, j] + a[j, i])
    right = (b[j, i] + b[i, j]) * half
    assert simplify(index_sum(left * right, (i, j))) is half * index_sum(
        a[i, j] * (b[j, i] + b[i, j]), (i, j)
    )
    partial = index_sum(left * right, (i,))
    assert simplify(partial) is partial
    indexed_matrix = broadcast_to(a[i, j], (3, 3))
    dependent = indexed_matrix[i, j] + indexed_matrix[j, i]
    full = index_sum(dependent * right, (i, j))
    assert simplify(full) is full
