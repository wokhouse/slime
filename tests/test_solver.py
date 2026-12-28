from dataclasses import replace

import pytest
from test_score import control

from fieldplace.score import Link, audit, select


def sample():
    return replace(
        control(), links=(Link("A.1#0", "C.1#0", "signal", 1, 0, 300),), limits={"C": (100, 200)}
    )


def test_compact_and_capped_by_actual_pins():
    from fieldplace.search import refine

    s = sample()
    p = s.original()
    q = refine(s, p)
    assert q == refine(s, p) and q["A"] == p["A"]
    assert 550 <= q["C"].x <= 555 and q["C"].y == 300 and audit(s, q).legal


def test_rigid_vs_flex_and_row():
    from fieldplace.search import refine

    s = sample()
    s = replace(s, groups=(("A", "C"),), flex={"C": 15}, rows=((1, ("A", "C")),))
    p = s.original()
    assert refine(s, p, stage="rigid")["C"] == p["C"]
    q = refine(s, p)
    assert 585 <= q["C"].x < 600 and q["C"].y == 300
    assert audit(s, q).legal


def test_guide_never_unlocks_and_has_effect_before_polish():
    from fieldplace.search import refine

    s = sample()
    p = s.original()
    p["A"] = replace(p["A"], x=1000)
    p["C"] = replace(p["C"], x=595)
    guided = refine(s, p, attraction=3)
    assert guided["C"].x > refine(s, s.original())["C"].x
    assert guided["A"].x == 300 and audit(s, guided).legal


def test_no_illegal_fallback():
    from fieldplace.search import run

    s = sample()
    s = replace(s, links=(replace(s.links[0], cap=50),))
    poses = run(s)
    assert select(s, poses)[0] is None


def test_backplane_contract_no_rewriting_bad_pose():
    from fieldplace.backplane import decode, spec

    s = sample()
    cfg = spec(s)
    assert cfg["fixed"] == ["A"] and cfg["lock_side"] == ["A", "B", "C"]
    assert cfg["side_keepouts"][0]["side"] == "B"
    assert cfg["near"][0][:2] == ["A.1", "C.1"]
    data = {
        r: {"xy": [p.x / 1e6, p.y / 1e6], "rot": p.angle, "q": 0, "flip": False, "side": p.face}
        for r, p in s.original().items()
    }
    assert decode(s, data) == s.original()
    data["C"]["side"] = "B"
    assert "face:C" in audit(s, decode(s, data)).errors
    del data["A"]
    with pytest.raises(ValueError):
        decode(s, data)


def test_duplicate_pads_not_approximated_in_guidance():
    from fieldplace.backplane import spec

    s = sample()
    s.parts["C"] = replace(s.parts["C"], pins={"1#0": ("N", 10, 20), "1#1": ("N", 0, 0)})
    assert spec(s)["near"] == []
    assert audit(s, s.original()).signal_nm == 300
