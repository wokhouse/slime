import os
from dataclasses import replace
from pathlib import Path

import pytest
from test_score import control

from fieldplace.score import audit


def test_bad_pin_or_net_cannot_be_silently_remapped():
    from fieldplace.board import resolve

    s = control()
    assert resolve(s, "A.1") == "A.1#0"
    s.parts["A"] = replace(s.parts["A"], pins={"1#0": ("N", 0, 1), "1#2": ("N", 2, 3)})
    assert resolve(s, "A.1#0") == "A.1#0"
    for pin in ("A.1", "A.2", "Z.1", "A.1#9"):
        with pytest.raises(ValueError):
            resolve(s, pin)


def test_unknown_keys_routed_and_bad_net_fail_closed():
    from fieldplace.board import apply

    q = control()
    for cfg in (
        {"flxed": ["A"]},
        {"fixed": ["Z"]},
        {"movable": ["A"]},
        {"links": [{"a": "A.1", "b": "B.1", "net": "not N"}]},
        {"clearance_mm": -1},
        {"groups": [["A", "B"], ["B", "C"]]},
        {"links": [{"a": "A.1", "b": "B.1", "net": "N", "cap_mm": float("nan")}]},
    ):
        with pytest.raises(ValueError):
            apply(q, cfg)


def test_unlock_is_not_default():
    from fieldplace.board import apply

    q = apply(control(), {"movable": ["C"], "links": [{"a": "A.1", "b": "C.1", "net": "N"}]})
    assert [r for r, f in q.parts.items() if f.locked] == ["A", "B"]
    assert audit(q, q.original()).signal_nm == 300


@pytest.mark.skipif(not os.getenv("REPLAY48"), reason="opt-in, private board fixture")
def test_real_board_fixed_panel_and_no_regeneration():
    from bench.check48 import guidance
    from fieldplace.board import apply, read

    p = Path(os.environ["REPLAY48"])
    b = p / "rigid/Pocket.kicad_pcb"
    raw = read(b)
    s = apply(raw, guidance(p, raw))
    r = audit(s, s.original())
    assert len(raw.parts) == 161 and len(s.links) == 240
    assert {k for k, f in s.parts.items() if len(f.regions) > 1} >= {"J4", "H1", "SW1"}
    assert sum(f.locked for f in s.parts.values()) == 76
    assert round(r.signal_nm / 1e6, 4) == 1358.4989
    assert round(r.local_nm / 1e6, 4) == 571.8162
    # Rigid was clean in KiCad DRC, but missed the design envelopes by 10–20 nm.
    assert sorted(r.errors) == sorted(
        ["reserve:F:usb158:D1"] + [f"reserve:F:cut:C11{i}" for i in range(3)]
    )
