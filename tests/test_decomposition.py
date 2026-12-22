import lasertensor as lt


def test_tightness():
    assert lt.is_tight(lt.W())
    assert lt.is_tight(lt.matmul(2))
    assert lt.is_tight(lt.null_algebra(2))
    assert lt.is_tight(lt.unit(3))
    labs = lt.tight_labels(lt.W().support)
    a, b, c = labs
    assert all(a[i] + b[j] + c[k] == 0 for i, j, k in lt.W().support)


def test_find_levels():
    decs = lt.find_level_decompositions(lt.CW(3))
    levels = [d.levels[0] for d in decs]
    assert [0, 1, 1, 1, 2] in levels or [2, 1, 1, 1, 0] in levels
    assert all(d.is_tight() for d in decs)
    w = [d.levels[0] for d in lt.find_level_decompositions(lt.W())]
    assert [0, 1] in w


def test_power_levels():
    d = lt.LevelDecomposition.symmetric(lt.CW(2), [0, 1, 1, 2]).power(2)
    assert d.totals() == {4}
    assert set(d.block_support()) == {t for t in d.block_support() if sum(t) == 4}
