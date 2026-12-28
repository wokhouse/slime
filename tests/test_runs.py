import os
from dataclasses import replace
from pathlib import Path

import pytest
from test_score import control

from fieldplace.score import Link, audit, select


def test_group_envelope_and_two_paths():
    s = control()
    p = s.original()
    s = replace(s, groups=(("A", "C"),), extent_ratio=2.0)
    assert "extent:F:A" in audit(s, p | {"C": replace(p["C"], x=601)}).errors
    s = replace(
        s,
        extent_ratio=None,
        links=(Link("A.1#0", "C.1#0", "signal", 1, 0, 300), Link("B.1#0", "C.1#0", "local", 2, 0, 300)),
    )
    r = audit(s, p)
    assert r.signal_nm == 300 and r.local_nm == 300 and r.loss == 900


def test_wrong_inventory_or_bad_limits_fail_closed():
    from fieldplace.board import apply

    for cfg in (
        {"movable": ["C"], "overhang": ["C"]},
        {"pair_clearances_mm": [["A", "C", 0], ["C", "A", 2]]},
        {"rows": [["t", ["B", "C"]]]},
        {"rows": [["x", ["A", "Z"]]]},
    ):
        with pytest.raises(ValueError):
            apply(control(), cfg)


def test_rounding_does_not_break_rigid():
    from fieldplace.search import run

    s = control()
    s = replace(
        s,
        links=(Link("A.1#0", "C.1#0", "local", 3, 0, 300),),
        groups=(("A", "C"),),
        flex={"C": 45},
        limits={"B": (0, 0), "C": (60, 10)},
    )
    stages = run(s)
    assert audit(s, stages["rigid"]).legal
    assert stages["cells"]["C"] == stages["rigid"]["C"]


@pytest.mark.skipif(not os.getenv("REPLAY48"), reason="opt-in, private board fixture")
def test_same_frozen_input_replay_and_rigid():
    from bench.check48 import guidance
    from fieldplace.backplane import propose
    from fieldplace.board import apply, read
    from fieldplace.search import run

    p = Path(os.environ["REPLAY48"])
    board = p / "rigid/Pocket.kicad_pcb"
    raw = read(board)
    s = apply(raw, guidance(p, raw))
    exe = "bin/bp-placement"
    a, _, spec = propose(s, board, exe)
    b, _, _ = propose(s, board, exe)
    assert a == b and len(spec["near"]) == 238
    out = run(s, a)
    winner, scores = select(s, out)
    assert scores["rigid"].legal
    assert (
        winner
        and scores[winner].signal_nm < scores["input"].signal_nm
        and scores[winner].local_nm < scores["input"].local_nm
    )
    assert not scores["backplane"].legal
    for g in s.groups:
        assert (
            len(
                {
                    (out["rigid"][r].x - out["cells"][r].x, out["rigid"][r].y - out["cells"][r].y)
                    for r in g
                }
            )
            == 1
        )
    for r, f in s.parts.items():
        if f.locked:
            assert out[winner][r] == f.pose
