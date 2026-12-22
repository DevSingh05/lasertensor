from fractions import Fraction

import pytest

import lasertensor as lt
from lasertensor import LevelDecomposition, Tensor


def test_basic_families():
    assert lt.W().support == [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
    assert lt.matmul(2).shape == (4, 4, 4) and lt.matmul(2).nnz == 8
    assert lt.matmul(2, 3, 4).shape == (6, 12, 8) and lt.matmul(2, 3, 4).nnz == 24
    assert lt.CW(3).nnz == 12 and lt.cw(3).nnz == 9
    assert lt.truncated_polynomial(2) == lt.W()
    assert lt.null_algebra(2).nnz == 5
    assert lt.unit(3).flattening_ranks() == (3, 3, 3)


def test_flattening_ranks():
    assert lt.W().flattening_ranks() == (2, 2, 2)
    assert lt.matmul(2).flattening_ranks() == (4, 4, 4)
    assert lt.CW(2).is_concise()


def test_strassen_rank_7():
    terms = lt.strassen_decomposition()
    assert len(terms) == 7
    assert lt.verify_decomposition(lt.matmul(2), terms)
    bad = list(terms)
    bad[0] = (bad[0][0], bad[0][1], [0, 0, 0, 0])
    assert not lt.verify_decomposition(lt.matmul(2), bad)


def test_products_and_sums():
    W = lt.W()
    WW = W @ W
    assert WW.shape == (4, 4, 4) and WW.nnz == 9
    assert (W**3).nnz == 27
    S = W.direct_sum(lt.unit(1))
    assert S.shape == (3, 3, 3) and S.nnz == 4
    assert lt.unit(2) @ lt.unit(3) == lt.unit(6)


def test_permute_cyclic_symmetrisation():
    T = Tensor({(0, 1, 2): 1, (1, 0, 0): 2}, (2, 2, 3))
    C = T.cyclic()
    assert C.shape == (2, 3, 2) and C[(1, 2, 0)] == 1
    assert T.cyclic().cyclic().cyclic() == T
    sym = T.cyclic_symmetrisation()
    assert sym.shape == (12, 12, 12)
    assert lt.W().is_symmetric() and lt.CW(4).is_symmetric()


def test_restrict_and_zero_out():
    W = lt.W()
    # apply e_0^* on the third leg: W -> EPR pair between legs 0 and 1
    T = W.restrict([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1, 0]])
    assert T.shape == (2, 2, 1) and T.support == [(0, 1, 0), (1, 0, 0)]
    Z = W.zero_out([[0, 1], [0, 1], [0]])
    assert Z.nnz == 2 and Z.shape == (2, 2, 2)
    B = lt.CW(3).subtensor([[0], [1, 2, 3], [1, 2, 3]])
    assert lt.unit(1).kron(Tensor({(0, i, i): 1 for i in range(3)}, (1, 3, 3))) == B


def test_W_cubed_contains_matmul_2():
    # paper 1, Remark 4.2(1): W^(x)3 restricts to <2,2,2>-many terms
    W3 = lt.W() ** 3
    kept = [t for t in W3.support if t[2] // 4 == 0 and (t[0] // 2) % 2 == 0 and t[1] % 2 == 0]
    assert len(kept) == 8


def test_W_squared_has_CW2_block_structure():
    # paper 1, Lemma 5.1(1): Hamming-weight levels of W (x) W reproduce CW_2's blocks
    WW = lt.W() @ lt.W()
    weight = [bin(x).count("1") for x in range(4)]
    d = LevelDecomposition.symmetric(WW, weight)
    cw = LevelDecomposition.symmetric(lt.CW(2), [0, 1, 1, 2])
    assert d.block_support() == cw.block_support()
    for b, blk in d.blocks().items():
        assert blk.shape == cw.blocks()[b].shape
        assert blk.flattening_ranks() == cw.blocks()[b].flattening_ranks()


def test_json_roundtrip_and_array():
    T = Tensor({(0, 0, 1): Fraction(1, 2), (1, 1, 0): -3}, (2, 2, 2), "t")
    assert Tensor.from_json(T.to_json()) == T
    import json

    assert Tensor.from_json(json.dumps({"support": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})) == lt.W()
    arr = [[[0, 1], [1, 0]], [[1, 0], [0, 0]]]
    assert Tensor.from_array(arr) == lt.W()


def test_errors_have_hints():
    with pytest.raises(lt.InvalidTensor) as e:
        Tensor({(0, 0, 0): 0.5})
    assert e.value.hint
    with pytest.raises(lt.InvalidTensor):
        lt.parse_name("nonsense!!")
    assert lt.parse_name("CW5") == lt.CW(5) and lt.parse_name("matmul(2,2,2)") == lt.matmul(2)
