import os
from dataclasses import replace
from pathlib import Path

import pytest
from test_score import control


def test_no_roundtrip_unless_legal_and_copy(tmp_path):
    from bench.verify import verify_copy

    s = control()
    bad = s.original()
    bad["A"] = replace(bad["A"], x=399)
    with pytest.raises(ValueError, match="illegal"):
        verify_copy(tmp_path / "nonexistent.kicad_pcb", s, bad)
    assert not list(tmp_path.iterdir())


def test_corrupt_or_partial_guide_rejected():
    from fieldplace.__main__ import strict_json

    for raw in ('{"movable":[],"movable":["A"]}', '{"links":[{"weight":NaN}]}'):
        with pytest.raises(ValueError):
            strict_json(raw)


@pytest.mark.skipif(not os.getenv("REPLAY48"), reason="opt-in, private board fixture")
def test_board_hash_nonmutation():
    from bench.check48 import guidance
    from bench.verify import verify_copy
    from fieldplace.__main__ import digest
    from fieldplace.board import apply, read
    from fieldplace.score import select
    from fieldplace.search import run

    p = Path(os.environ["REPLAY48"])
    board = p / "rigid/Pocket.kicad_pcb"
    sha = digest(board)
    raw = read(board)
    s = apply(raw, guidance(p, raw))
    out = run(s)
    name, _ = select(s, out)
    result = verify_copy(board, s, out[name])
    assert result["unconnected_items"] == 493
    assert not (result["violations"] or result["schematic_parity"] or result["ignored_checks"])
    assert digest(board) == sha
