import hashlib
import json
import sys
from subprocess import run

import pytest


def run_cli(board, policy, *args):
    return run(
        [sys.executable, "-B", "-m", "fieldplace", str(board), str(policy), *args],
        capture_output=True,
        text=True,
    )


def test_two_sided_global_escape_and_replay(tmp_path):
    from bench.crossover import make

    board, policy = make(tmp_path)
    sha = hashlib.sha256(board.read_bytes()).hexdigest()
    local = run_cli(board, policy, "--local-only")
    hybrid = run_cli(board, policy)
    assert hybrid.returncode == local.returncode == 0, (hybrid.stderr, local.stderr)
    a, b = map(json.loads, [local.stdout, hybrid.stdout])
    assert b["board_sha256"] == sha
    assert hashlib.sha256(board.read_bytes()).hexdigest() == sha
    assert a["poses"]["C1"]["x"] < a["poses"]["C2"]["x"]
    assert b["poses"]["C1"]["x"] > b["poses"]["C2"]["x"]
    assert b["poses"]["D1"]["face"] == "B"
    assert b["reports"][b["winner"]]["legal"]
    assert b["reports"][b["winner"]]["loss"] < a["reports"][a["winner"]]["loss"]
    assert b["poses"] == json.loads(run_cli(board, policy).stdout)["poses"]
    cfg = json.loads(policy.read_text())
    cfg["links"][0]["cap_mm"] = 0.001
    policy.write_text(json.dumps(cfg))
    fail = run_cli(board, policy)
    assert fail.returncode == 2 and json.loads(fail.stdout)["poses"] is None


def test_native_lock_and_tracks(tmp_path):
    import pcbnew as k

    from bench.crossover import make
    from fieldplace.board import apply, read

    board, policy = make(tmp_path)
    raw = read(board)
    assert raw.parts["J1"].locked
    with pytest.raises(ValueError):
        apply(raw, {"movable": ["J1"]})
    b = k.LoadBoard(str(board))
    track = k.PCB_TRACK(b)
    track.SetStart(k.VECTOR2I(1000000, 2000000))
    track.SetEnd(k.VECTOR2I(1500000, 2000000))
    b.Add(track)
    assert k.SaveBoard(str(board), b, True)
    with pytest.raises(ValueError, match="routed"):
        read(board)
