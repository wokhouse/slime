"""Geometry and measurement controls, in front-frame nm."""

from dataclasses import replace
from importlib.util import find_spec

from shapely import Polygon, box


def api():
    assert find_spec("fieldplace.score") is not None, "no independent legality gate"
    from fieldplace import score

    return score


def control():
    m = api()
    body = box(-100, -100, 100, 100)

    def part(x, y, f, locked=False):
        return m.Part(m.Pose(x, y, 45, f), {f: body}, {"1#0": ("N", 10, 20)}, locked)

    parts = {"A": part(300, 300, "F", True), "B": part(300, 300, "B"), "C": part(600, 300, "F")}
    board = box(0, 0, 1800, 1800).difference(box(1000, 1000, 1200, 1200))
    obs = m.Reserve("jack", "B", box(800, 0, 900, 400), 60)
    return m.Scene(board, parts, clearance=50, edge=30, reserves=(obs,))


def check(scene, **changes):
    return api().audit(scene, scene.original() | changes)


def test_same_origin_opposite_faces_are_legal():
    assert check(control()).legal


def test_locks_side_angle_and_exact_inventory_are_hard():
    s = control()
    p = s.original()
    for key, pose, rule in [
        ("A", replace(p["A"], x=301), "fixed:A"),
        ("B", replace(p["B"], face="F"), "face:B"),
        ("C", replace(p["C"], angle=46), "angle:C"),
    ]:
        assert rule in check(s, **{key: pose}).errors
    assert "inventory" in api().audit(s, {"A": p["A"]}).errors
    assert "inventory" in check(s, D=p["C"]).errors
    assert "invalid:C" in check(s, C=replace(p["C"], x=float("nan"))).errors


def test_gap_equality_passes_one_nm_less_fails():
    s = control()
    c = s.original()["C"]
    assert check(s, C=replace(c, x=550)).legal
    assert "gap:F:A:C" in check(s, C=replace(c, x=549)).errors
    assert "gap:F:A:C" in check(replace(s, clearance=0), C=replace(c, x=499)).errors


def test_back_keepout_does_not_block_front():
    s = control()
    b = s.original()["B"]
    c = s.original()["C"]
    assert check(s, B=replace(b, x=640), C=replace(c, x=850)).legal
    assert "reserve:B:jack:B" in check(s, B=replace(b, x=641)).errors


def test_slot_and_outer_profile_are_not_the_board_box():
    s = control()
    b = s.original()["B"]
    for x, y in [(1100, 1100), (129, 900), (1100, 871)]:
        assert "edge:B:B" in check(s, B=replace(b, x=x, y=y)).errors
    assert check(s, B=replace(b, x=1100, y=870)).legal


def test_both_face_obstruction_catches_rear_foot():
    s = control()
    a = s.parts["A"]
    s.parts["A"] = replace(a, regions=a.regions | {"B": box(-1, -1, 1, 1)})
    assert "gap:B:A:B" in check(s).errors


def test_empty_corner_is_not_a_collision():
    s = control()
    a = s.parts["A"]
    s.parts["A"] = replace(a, regions={"F": Polygon([(-100, -100), (400, -100), (-100, 100)])})
    assert not check(s, C=replace(s.original()["C"], x=660, y=409)).legal
    assert check(s, C=replace(s.original()["C"], x=660, y=410)).legal


def test_choice_remeasures_and_does_not_promote_bad_first():
    m = api()
    s = control()
    p = s.original()
    s = replace(s, links=(m.Link("A.1#0", "C.1#0", "signal", 1, 0, 300),))
    winner, scores = m.select(
        s,
        {
            "bad": p | {"C": replace(p["C"], x=300)},
            "control": p,
            "ok": p | {"C": replace(p["C"], x=551)},
        },
    )
    assert list(scores) == ["bad", "control", "ok"]
    assert not scores["bad"].legal and scores["bad"].loss < scores["ok"].loss
    assert winner == "ok" and scores["ok"].signal_nm == 251
    assert m.select(s, {"bad": p | {"C": replace(p["C"], x=300)}})[0] is None
    assert "length:A.1#0:C.1#0" in check(s, C=replace(p["C"], y=301)).errors
