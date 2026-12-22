from fractions import Fraction

import pytest

import lasertensor as lt
from lasertensor.laser.certificate import Certificate, cw2_to_W


def test_roundtrip_json_and_gzip(tmp_path):
    res = lt.laser_bound(lt.CW(3), omega="9/4", level=4, source="search")
    for name in ("c.json", "c.json.gz"):
        p = res.save(tmp_path / name)
        c = Certificate.load(p)
        r = lt.verify(c)
        assert r.ok and r.best.rate.overlaps(res.verification.best.rate)
    certs = lt.load_certificates(tmp_path / "c.json")
    assert len(certs) == 1


def _tampered():
    res = lt.laser_bound(lt.CW(2), omega="9/4", level=4, source="search")
    return res.certificate


def test_tampered_probability_fails():
    c = _tampered()
    node = c.nodes["4:top"]
    node.probabilities[0] += Fraction(1, 10**20)
    node.probabilities[1] -= Fraction(1, 10**20)
    r = lt.verify(c)
    assert not r.ok and r.error["code"] == "certificate_invalid"


def test_tampered_factor_fails():
    c = _tampered()
    c.nodes["2:(1, 1, 2)"].factors[0] *= 2
    assert not lt.verify(c).ok


def test_wrong_rho_does_not_transfer():
    c = _tampered()
    c.rho = Fraction(3)  # same witnesses, different rho: still a valid (different) bound
    r = lt.verify(c)
    assert r.ok and r.best.rate.lower() < lt.laser_bound(lt.CW(2), omega="9/4", level=4).verification.best.rate.lower()


def test_missing_and_extra_nodes():
    c = _tampered()
    del c.nodes["4:top"]
    assert "missing" in lt.verify(c).error["message"]
    c = _tampered()
    c.nodes["9:top"] = c.nodes["4:top"]
    assert not lt.verify(c).ok


def test_mode_B_requires_P_equals_Q():
    c = _tampered()
    c.mode = "B"
    assert not lt.verify(c).ok


def test_cw2_to_W_conversion():
    cw = lt.laser_bound(lt.CW(2), omega="9/4", level=4, source="search").certificate
    w = lt.verify(cw2_to_W(cw))
    assert w.ok and w.best.m == 8
    assert w.best.rate.overlaps(lt.verify(cw).best.rate / 2)
    with pytest.raises(lt.CertificateError):
        cw2_to_W(lt.laser_bound(lt.CW(3), omega="9/4", level=2).certificate)


def test_unverified_result_has_no_value():
    res = lt.laser_bound(lt.CW(2), omega="9/4", level=2)
    res.certificate.nodes["2:top"].factors[0] = Fraction(-1)
    assert not res.verify()
    assert res.to_json()["status"] == "unverified"
    with pytest.raises(lt.NotLaserReady):
        _ = res.value
