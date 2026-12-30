"""Anti-proxy-gaming board integrity snapshot & verification (pads, outline, primitives)."""
from __future__ import annotations

import hashlib
import json
from typing import Dict

from slime.model import BoardSpec


def snapshot_board_integrity(spec: BoardSpec) -> str:
    """Compute a deterministic SHA-256 over immutable outline, pad counts/geometries, and obstacles."""
    payload = {
        "edge_wkb": spec.edge_poly.wkb_hex,
        "parts": {
            ref: {
                "face": p.face,
                "pads": [(pd.num, pd.net, pd.x0_nm, pd.y0_nm, pd.poly0.wkb_hex) for pd in p.pads],
            }
            for ref, p in sorted(spec.parts.items())
        },
        "obstacles": [(o.id, o.kind, o.poly.wkb_hex) for o in spec.obstacles],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_board_integrity(expected_sha256: str, spec: BoardSpec) -> bool:
    return snapshot_board_integrity(spec) == expected_sha256
