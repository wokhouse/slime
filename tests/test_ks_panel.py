import json
import os
from pathlib import Path

import pytest


@pytest.mark.skipif(not os.getenv("REPLAY48"), reason="private check-48 archive")
def test_advisory_does_not_lose_pads_or_move_source():
    from bench.ks_panel import extract
    from fieldplace.__main__ import digest

    board = Path(os.environ["REPLAY48"]) / "rigid/Pocket.kicad_pcb"
    before = digest(board)
    out = extract(board, Path("private/results/check48"))
    assert digest(board) == before
    assert set(out["states"]) == {"input", "selected"}
    for fps in out["states"].values():
        assert len(fps) == 161
        assert fps["U1"]["layer"] == "F.Cu"
        assert fps["C8"]["layer"] == "F.Cu"
        assert any(f["layer"] == "B.Cu" for f in fps.values())
        assert sum(p["num"] == "C" for p in fps["J6"]["pads"]) > 1
    q = json.loads(Path("private/results/check48/proposal.json").read_text())
    assert out["states"]["selected"]["C8"]["x"] == q["poses"]["C8"]["x"] / 1e6
    assert out["states"]["input"]["C8"]["x"] != out["states"]["selected"]["C8"]["x"]
    # The .dru pad-to-pad minimum is stricter than the .pro netclass minimum.
    assert out["rules"] == dict(track=0.18, clear=0.16, via=0.6, edge=0.5)
