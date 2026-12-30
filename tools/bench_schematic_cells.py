#!/usr/bin/env python3
"""Head-to-head experiment: onion+Voronoi vs schematic_cells vs schematic_hybrid.

Runs on disposable unrouted scratch copies of KiCad 10 boards (never edits inputs),
evaluating placement legality, PathFinder-lite routability, wirelength, crossings,
slot detours, orientation coherence, and true schematic decoupling loop distances.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slime.engine import SlimeConfig
from slime.kicad_io import _pcbnew, load_kicad_board
from slime.model import architectural_metrics
from slime.overrides import BoardOverrides
from slime.pipeline import plan_board
from slime.plugins.bypass_loop_guard import bypass_loop_stats
from slime.schematic import build_schematic_cells, load_schematic_graph
from slime.sexpr_io import scan_child_spans


def _stage_unrouted_board(src_pcb: Path, dst_dir: Path) -> Path:
    """Copy a board + its project/schematic sidecars into dst_dir and strip copper + zone fills."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Copy sidecars (including all .kicad_sch subsheets and .kicad_pro/.kicad_dru)
    for item in src_pcb.parent.iterdir():
        if item.is_symlink():
            continue
        if item.is_file() and (
            item.suffix.lower() in (".kicad_sch", ".kicad_sym", ".kicad_pro", ".kicad_dru")
            or item.name in ("fp-lib-table", "sym-lib-table")
        ):
            shutil.copy2(item, dst_dir / item.name)
    dst_pcb = dst_dir / src_pcb.name
    text = src_pcb.read_text(encoding="utf-8", errors="replace")
    # Strip top-level copper segments, vias, arcs
    spans = scan_child_spans(text)
    strip_tags = {"segment", "via", "arc"}
    parts: List[str] = []
    pos = 0
    for sp in spans:
        if sp.tag in strip_tags:
            parts.append(text[pos : sp.start])
            pos = sp.end
    parts.append(text[pos:])
    dst_pcb.write_text("".join(parts), encoding="utf-8")

    # Unfill copper zones via pcbnew so load_kicad_board accepts it cleanly
    k = _pcbnew()
    b = k.LoadBoard(str(dst_pcb))
    try:
        unfilled = False
        for z in b.Zones():
            if not z.GetIsRuleArea() and z.IsFilled():
                z.UnFill()
                unfilled = True
        if unfilled:
            k.SaveBoard(str(dst_pcb), b, True)
    finally:
        del b
    return dst_pcb


def _benchmark_one(
    src_pcb: Path,
    *,
    face: str = "F",
    angle_mode: str = "cardinal",
    seeds: Tuple[int, ...] = (42, 7, 13, 29),
    fix_groups: bool = False,
    overrides_path: Optional[Path] = None,
    physarum_epochs: int = 1,
    remote_url: Optional[str] = None,
    placers: Tuple[str, ...] = ("cpp", "relations_py"),
    out_root: Optional[Path] = None,
) -> Dict[str, Any]:
    with TemporaryDirectory(prefix="slime_exp_") as td:
        work = Path(td)
        staged = _stage_unrouted_board(src_pcb, work / "input")
        graph = load_schematic_graph(staged)
        spec_raw = load_kicad_board(staged, face=face, fix_groups=fix_groups)
        ov_obj = BoardOverrides.load(overrides_path) if overrides_path and overrides_path.is_file() else BoardOverrides()
        from slime.overrides import apply_overrides
        from slime.relations import extract_pin_relations

        spec_ref, cfg_ref, _ = apply_overrides(spec_raw, SlimeConfig(angle_mode=angle_mode), ov_obj)
        cell_plan_ref = build_schematic_cells(graph, spec_ref, explicit_couples=cfg_ref.explicit_couples)
        ir_ref = extract_pin_relations(spec_ref, graph, explicit_couples=cfg_ref.explicit_couples)

        results: Dict[str, Any] = {
            "board": str(src_pcb),
            "name": src_pcb.stem,
            "face": face,
            "angle_mode": angle_mode,
            "movable_parts": sum(1 for r, p in spec_ref.parts.items() if not p.fixed and not r.startswith("OPP_")),
            "total_parts": len(spec_ref.parts),
            "schematic": {
                "sheets": len(graph.sheets),
                "symbols": len(graph.symbols),
                "wire_edges": len(graph.wire_edges),
                "cells": len(cell_plan_ref.cells),
                "micro_cells": len(ir_ref.micro_cells),
                "relations": len(ir_ref.relations),
                "decoupling_owners": len(ir_ref.decoupling_owners),
            },
            "placers": {},
        }

        for placer in placers:
            cfg = SlimeConfig(
                seeds=seeds,
                angle_mode=angle_mode,
                alns_budget_ms=250.0,
                physarum_feedback_epochs=physarum_epochs if placer not in ("schematic_cells", "relations") else 0,
                remote_url=remote_url,
            )
            p_out = (out_root / f"{src_pcb.stem}_{face}_{placer}") if out_root is not None else (work / f"out_{placer}")
            t0 = time.perf_counter()
            art = plan_board(
                staged,
                out_dir=p_out,
                face=face,
                overrides=ov_obj,
                config=cfg,
                remote_url=remote_url,
                verify=True,
                fix_groups=fix_groups,
                placer=placer,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            res = art.result
            s = art.report["summary"]

            # Measure decoupling distance against TRUE schematic pin-relation ownership on ALL placers equally!
            decap_over, decap_max, decap_mean, decap_cnt = bypass_loop_stats(
                spec_ref,
                res.poses,
                parent_overrides=ir_ref.decoupling_owners,
                threshold_mm=2.0,
            )
            metrics = architectural_metrics(spec_ref, res.poses, cell_plan_ref.cell_of)
            sc_info = art.report.get("schematic_cells", {})
            pr_info = art.report.get("pin_relations", {})
            results["placers"][placer] = {
                "hard_ok": bool(res.hard_ok),
                "hard_error": res.hard_error,
                "unroutable": int(res.route_summary.unroutable_count),
                "overlap_cells": int(res.route_summary.overlap_cells),
                "vias": int(res.route_summary.total_vias),
                "worst_detour": round(float(res.route_summary.worst_detour_ratio), 3),
                "crossings": int(res.crossings),
                "total_wl_mm": round(float(res.total_wl_mm), 2),
                "tier1_wl_mm": round(float(res.tier1_wl_mm), 2),
                "weighted_hpwl_mm": round(float(s.get("weighted_hpwl_mm", metrics.get("weighted_hpwl_mm", 0.0))), 2),
                "slot_crossings": int(metrics.get("slot_crossings", 0)),
                "slot_detour_mm": round(float(metrics.get("slot_detour_mm", 0.0)), 2),
                "coherence": round(float(metrics.get("orientation_coherence", 0.0)), 3),
                "sch_decap_over2": int(decap_over),
                "sch_decap_max_mm": round(float(decap_max), 2),
                "sch_decap_mean_mm": round(float(decap_mean), 2),
                "sch_decap_count": int(decap_cnt),
                "wall_ms": round(wall_ms, 1),
                "rigid_cells": sc_info.get("rigid_packed_cells"),
                "elastic_splits": sc_info.get("elastic_split_cells"),
                "overflow_parts": sc_info.get("overflow_part_count"),
                "polish_notes": sc_info.get("polish_notes", pr_info.get("polish_notes", [])),
                "placed_pcb": str(art.placed_pcb) if art.placed_pcb else None,
            }
    return results


def _print_table(entry: Dict[str, Any]) -> None:
    sch = entry["schematic"]
    print(
        f"\n=== {entry['name']} (face={entry['face']}, angle={entry['angle_mode']}, "
        f"mov={entry['movable_parts']}/{entry['total_parts']}, "
        f"sheets={sch['sheets']}, cells={sch['cells']}, sch_decaps={sch['decoupling_owners']}) ==="
    )
    hdr = (
        f"{'placer':18s} {'ok':>3s} {'unrt':>4s} {'ovl':>4s} {'vias':>4s} {'det':>6s} "
        f"{'xng':>4s} {'wl_mm':>7s} {'hpwl':>7s} {'slot':>4s} {'coh':>5s} "
        f"{'d>2':>3s} {'dMax':>5s} {'dAvg':>5s} {'ms':>7s}  notes"
    )
    print(hdr)
    print("-" * len(hdr))
    for placer, d in entry["placers"].items():
        extra = ""
        if d["rigid_cells"] is not None:
            extra = f"rigid={d['rigid_cells']}/{sch['cells']} split={d['elastic_splits']} ovf={d['overflow_parts']}"
        print(
            f"{placer:18s} {'Y' if d['hard_ok'] else 'N':>3s} {d['unroutable']:4d} {d['overlap_cells']:4d} "
            f"{d['vias']:4d} {d['worst_detour']:6.3f} {d['crossings']:4d} {d['total_wl_mm']:7.1f} "
            f"{d['weighted_hpwl_mm']:7.1f} {d['slot_crossings']:4d} {d['coherence']:5.3f} "
            f"{d['sch_decap_over2']:3d} {d['sch_decap_max_mm']:5.2f} {d['sch_decap_mean_mm']:5.2f} "
            f"{d['wall_ms']:7.0f}  {extra}"
        )
        if not d["hard_ok"] and d["hard_error"]:
            print(f"    hard_error: {d['hard_error'][:160]}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark onion+Voronoi vs schematic_cells vs schematic_hybrid.")
    ap.add_argument("boards", nargs="+", type=Path, help="Input .kicad_pcb paths (each must have a sibling .kicad_sch).")
    ap.add_argument("--face", choices=("F", "B"), default="F")
    ap.add_argument("--angle-mode", choices=("cardinal", "octilinear", "radial_rim"), default="cardinal")
    ap.add_argument("--seeds", type=str, default="42,7,13,29")
    ap.add_argument("--fix-groups", action="store_true")
    ap.add_argument("--overrides", type=Path, default=None)
    ap.add_argument("--physarum-epochs", type=int, default=1)
    ap.add_argument(
        "--placers",
        type=str,
        default="cpp,relations_py",
        help="Comma-separated placers to compare.",
    )
    ap.add_argument("--remote", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional dir to keep placed boards for downstream routing.")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    placers = tuple(x.strip() for x in args.placers.split(",") if x.strip())
    all_entries = []
    for b in args.boards:
        entry = _benchmark_one(
            b.resolve(),
            face=args.face,
            angle_mode=args.angle_mode,
            seeds=seeds,
            fix_groups=args.fix_groups,
            overrides_path=args.overrides,
            physarum_epochs=args.physarum_epochs,
            remote_url=args.remote,
            placers=placers,
            out_root=args.out_dir,
        )
        all_entries.append(entry)
        if not args.json:
            _print_table(entry)
    if args.json:
        print(json.dumps(all_entries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
