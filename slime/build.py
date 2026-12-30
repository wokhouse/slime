"""Single-command hands-off end-to-end PCB build pipeline (`build_board` / `slime build`)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import shapely as sh

from slime import kicad_io
from slime._kicad import (
    pcbnew,
    run_kicad_drc,
    strip_kicad_copper_sexpr,
)
from slime.audit import audit_board
from slime.config import NM
from slime.io_utils import (
    assert_owned_or_empty_dir,
    assert_safe_output_dir,
    atomic_write_json,
    atomic_write_text,
    copy_kicad_sidecars,
    copy_project_dir_safely,
    mark_dir_owned,
    replace_dir_atomically,
)
from slime.model import Pose, part_court_at
from slime.nets import is_power_net, signal_basename
from slime.overrides import BoardOverrides
from slime.pipeline import plan_board
from slime.render import RenderArtifacts, render_kicad_catalog
from slime.route.config import RouteConfig, route_succeeded
from slime.route.solver import route_board
from slime.silk import author_silkscreen

_CTRL_SIGNAL_RE = re.compile(
    r"(?:^|[_-])(?:BTN|EN|PG|PGOOD|GOOD|DET|STAT|FLT|FAULT|SEL|OK|INT|IRQ|RST|RESET|SENSE|MON|N)$|[_-](?:BTN|EN|DET|STAT|FLT|SEL)[_-]",
    re.IGNORECASE,
)


@dataclass
class BuildArtifacts:
    out_dir: Path
    final_pcb: Path | None
    report_json: Path
    ok: bool
    report: dict[str, Any]
    placement_action: str
    plan_report: dict[str, Any] | None
    route_summary: dict[str, Any] | None
    silk_report: dict[str, Any] | None
    drc: dict[str, Any] | None
    audit: dict[str, Any] | None
    render: RenderArtifacts | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.report)


def route_summary_ok(res: Mapping[str, Any]) -> bool:
    """Authoritative success predicate for `route_board()` summaries across CLIs and `build_board`."""
    return route_succeeded(res)


def _resolve_input(board: str | Path) -> tuple[Path, Path | None]:
    """Return `(src_pcb, src_project_dir_or_none)` validating that input exists."""
    p = Path(board).resolve(strict=True)
    if p.is_dir():
        pcbs = sorted(p.glob("*.kicad_pcb"))
        if len(pcbs) != 1:
            raise ValueError(f"expected 1 .kicad_pcb in {p}, found {len(pcbs)}")
        return pcbs[0], p
    if p.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file or KiCad project directory, got {p}")
    return p, None


def _preflight_check(pcb_path: Path, face: str = "F") -> dict[str, Any]:
    """Inspect staged board for existing copper, out-of-outline parts, stacking, and overlaps."""
    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    try:
        has_tracks = bool(b.GetTracks())
        has_filled_zones = any(not z.GetIsRuleArea() and z.IsFilled() for z in b.Zones())
        total_footprints = len(list(b.GetFootprints()))
        copper_layers = int(b.GetCopperLayerCount())
        auto_power_widths: dict[str, float] = {}
        default_pwr_w = 0.35 if copper_layers <= 2 else 0.30
        for i in range(b.GetNetCount()):
            ni = b.FindNet(i)
            if ni is None:
                continue
            nn = ni.GetNetname()
            if not nn or not is_power_net(nn):
                continue
            base = signal_basename(nn)
            if _CTRL_SIGNAL_RE.search(base):
                continue
            auto_power_widths[nn] = default_pwr_w
    finally:
        del b

    spec = kicad_io.load_kicad_board(pcb_path, face=face, allow_routed=True)
    same_face = [
        (r, p) for r, p in sorted(spec.parts.items()) if not r.startswith("OPP_") and not p.court0.is_empty
    ]
    courts = {r: part_court_at(p, Pose(p.x0_nm, p.y0_nm, p.ang0_deg)) for r, p in same_face}

    outside_outline_refs: list[str] = []
    for r, p in same_face:
        if p.fixed:
            continue
        c = courts[r]
        origin_in = spec.edge_poly.covers(sh.Point(p.x0_nm, p.y0_nm))
        out_area = c.difference(spec.edge_poly).area if c.area > 0 else 0.0
        if (not origin_in) or (c.area > 0 and out_area > 0.20 * c.area):
            outside_outline_refs.append(r)

    stacked_pairs: list[list[str]] = []
    anchor_overlaps: list[dict[str, Any]] = []
    movable_overlaps: list[dict[str, Any]] = []
    severe_movable_overlaps: list[dict[str, Any]] = []

    refs = [r for r, _ in same_face]
    geoms = [courts[r] for r in refs]
    if len(refs) >= 2:
        tree = sh.STRtree(geoms)
        pairs = tree.query(geoms, predicate="dwithin", distance=150_000)
        seen: set[tuple[int, int]] = set()
        for i, j in pairs.T:
            ii, jj = int(i), int(j)
            if ii >= jj or (ii, jj) in seen:
                continue
            seen.add((ii, jj))
            ra, rb = refs[ii], refs[jj]
            pa, pb = spec.parts[ra], spec.parts[rb]
            cent_d_mm = math.hypot(pa.x0_nm - pb.x0_nm, pa.y0_nm - pb.y0_nm) / NM
            if cent_d_mm < 0.15 and not (pa.fixed and pb.fixed):
                stacked_pairs.append([ra, rb])
            inter_area = geoms[ii].intersection(geoms[jj]).area
            if inter_area > 1e-3 * (NM ** 2):
                ov_mm2 = round(inter_area / (NM ** 2), 4)
                entry = {"ref_a": ra, "ref_b": rb, "overlap_mm2": ov_mm2}
                if pa.fixed and pb.fixed:
                    anchor_overlaps.append(entry)
                else:
                    movable_overlaps.append(entry)
                    min_a = min(geoms[ii].area, geoms[jj].area)
                    if min_a > 0 and inter_area > 0.15 * min_a:
                        severe_movable_overlaps.append(entry)

    reasons: list[str] = []
    if outside_outline_refs:
        reasons.append(f"{len(outside_outline_refs)} movable part(s) outside Edge.Cuts")
    if stacked_pairs:
        reasons.append(f"{len(stacked_pairs)} stacked footprint pair(s)")
    if severe_movable_overlaps:
        reasons.append(f"{len(severe_movable_overlaps)} severe movable courtyard overlap(s)")

    needs_placement = bool(reasons)
    reason_text = "; ".join(reasons) if reasons else "existing placement is inside outline and unstacked"

    return {
        "total_footprints": total_footprints,
        "face_parts": len(same_face),
        "fixed_parts": sum(1 for _, p in same_face if p.fixed),
        "movable_parts": sum(1 for _, p in same_face if not p.fixed),
        "has_existing_tracks": has_tracks,
        "has_filled_zones": has_filled_zones,
        "outside_outline_refs": outside_outline_refs,
        "stacked_pairs": stacked_pairs,
        "anchor_overlaps": anchor_overlaps,
        "movable_overlaps": movable_overlaps,
        "severe_movable_overlaps": severe_movable_overlaps,
        "auto_power_target_widths_mm": dict(sorted(auto_power_widths.items())),
        "needs_placement": needs_placement,
        "reason": reason_text,
    }


def _strip_copper_and_zone_fills(pcb_path: Path) -> None:
    """Strip tracks/vias and unfill copper zones on a disposable copy before running `plan_board`."""
    raw = pcb_path.read_text(encoding="utf-8")
    stripped = strip_kicad_copper_sexpr(raw)
    if stripped != raw:
        atomic_write_text(pcb_path, stripped)
    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    try:
        changed = False
        for z in b.Zones():
            if not z.GetIsRuleArea() and z.IsFilled():
                z.UnFill()
                changed = True
        if changed:
            if not k.SaveBoard(str(pcb_path), b, True):
                raise RuntimeError(f"KiCad SaveBoard failed while unfilling zones on {pcb_path}")
    finally:
        del b


def _canonical_drc_verify(
    pcb_path: Path,
    out_dir: Path,
    *,
    double_refill: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run canonical refill + optional double-refill + read-only DRC and return `(receipt, raw_dr)`."""
    run_kicad_drc(pcb_path, out_dir / "drc-final-refill1.json", refill_zones=True, save_board=True)
    h1 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    byte_stable: bool | None = None
    if double_refill:
        run_kicad_drc(pcb_path, out_dir / "drc-final-refill2.json", refill_zones=True, save_board=True)
        h2 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
        byte_stable = h1 == h2
    dr = run_kicad_drc(pcb_path, out_dir / "drc-final-readonly.json", refill_zones=False, save_board=False)
    viols = dr.get("violations", [])
    vtypes = Counter(str(v.get("type", "")) for v in viols)
    receipt = {
        "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
        "byte_stable_refill": byte_stable,
        "violations": len(viols),
        "violation_types": dict(sorted(vtypes.items())),
        "unconnected": len(dr.get("unconnected_items", [])),
        "schematic_parity": len(dr.get("schematic_parity", [])),
        "ignored": len(dr.get("ignored_checks", [])),
        "drc_skipped": False,
    }
    return receipt, dr


def build_board(
    board: str | Path,
    out_dir: str | Path,
    *,
    place: str = "auto",
    face: str = "F",
    overrides: BoardOverrides | str | Path | None = None,
    route_cfg: RouteConfig | str | Path | None = None,
    silk: bool = True,
    allow_partial_silk: bool = False,
    render: bool = False,
    remote_url: str | None = None,
    verify_double_refill: bool = True,
    donor_pcb: str | Path | None = None,
    silk_min_height_mm: float = 0.85,
    silk_stroke_mm: float = 0.15,
    silk_allow_back_overflow: bool = True,
    silk_pin1_dots: bool = True,
    render_quarter: bool = True,
    render_samples: int = 112,
    render_shadows: bool = False,
    render_fab: dict[str, str] | None = None,
) -> BuildArtifacts:
    """Hands-off end-to-end PCB build pipeline on a safe copy of `board`.

    Flow:
      1. Stage board + KiCad sidecars safely (never mutates input) and run pre-flight check.
      2. Placement (`place="on"` always runs `plan_board`; `place="off"` skips; `place="auto"`
         runs `plan_board` only when footprints are stacked/unplaced or outside `Edge.Cuts`).
      3. Routing via `route_board` (`self_heal=True`, `heal_starved_thermals=True`).
      4. Automated 0-degree horizontal silkscreen + Pin-1 dots (`silk=True`).
      5. Canonical double-refill `kicad-cli pcb drc` (`verify_double_refill=True`).
      6. Post-route electrical, ground-plane & JLCPCB DFM audit (`audit_board`).
      7. Optional 3D catalog render (`render=True`).
    """
    if place not in ("auto", "on", "off"):
        raise ValueError(f"place must be 'auto', 'on', or 'off', got {place!r}")
    if face not in ("F", "B"):
        raise ValueError(f"face must be 'F' or 'B', got {face!r}")

    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    src_pcb, src_proj_dir = _resolve_input(board)
    src_root = src_proj_dir if src_proj_dir is not None else src_pcb
    _, dest = assert_safe_output_dir(src_root, out_dir)
    if donor_pcb is not None:
        assert_safe_output_dir(donor_pcb, out_dir)
    assert_owned_or_empty_dir(dest / "project")

    # Resolve RouteConfig cleanly before touching output directory or heavy work
    if route_cfg is None:
        rcfg = RouteConfig(self_heal=True, heal_starved_thermals=True)
    elif isinstance(route_cfg, (str, Path)):
        rcfg = RouteConfig.from_json(route_cfg)
    elif isinstance(route_cfg, RouteConfig):
        rcfg = replace(route_cfg).validate()
    else:
        raise TypeError(f"route_cfg must be RouteConfig, path, or None, got {type(route_cfg).__name__}")
    if remote_url is not None:
        rcfg = replace(rcfg, physarum_remote=remote_url)
    # When silk=True and DRC is enabled, avoid redundant double-refill inside route_board
    # because we run authoritative double-refill DRC right after silkscreen authoring.
    if silk and rcfg.run_drc:
        rcfg_run = replace(rcfg, fast_mode=True)
    elif not silk and rcfg.run_drc:
        rcfg_run = replace(rcfg, fast_mode=(not verify_double_refill) or rcfg.fast_mode)
    else:
        rcfg_run = rcfg

    plan_report: dict[str, Any] | None = None
    placement_action = "skipped_off"
    placement_reason = "placement disabled (--place off)"

    # Stage in a separate temporary directory (never inside `dest`) so routing cannot recurse/clobber.
    with tempfile.TemporaryDirectory(prefix="slime-build-stage-") as stage_tmp:
        stage_dir = Path(stage_tmp) / "project"
        if src_proj_dir is not None:
            copy_project_dir_safely(src_proj_dir, stage_dir)
            staged_pcb = stage_dir / src_pcb.name
        else:
            staged_pcb = copy_kicad_sidecars(
                src_pcb,
                stage_dir,
                copy_pcb=True,
                include_schematic=True,
                include_fab=True,
                include_shapes=True,
            )

        # 1. Pre-flight check
        t_pre = time.perf_counter()
        preflight = _preflight_check(staged_pcb, face=face)
        timings["preflight"] = round(time.perf_counter() - t_pre, 2)
        if preflight["anchor_overlaps"]:
            print(
                f"[build] preflight advisory: {len(preflight['anchor_overlaps'])} pre-existing fixed-anchor overlap(s)",
                file=sys.stderr,
                flush=True,
            )

        # 2. Placement step
        run_place = place == "on" or (place == "auto" and preflight["needs_placement"])
        if run_place and rcfg.lock_existing_copper and preflight["has_existing_tracks"]:
            raise ValueError(
                "Cannot run placement with lock_existing_copper=True on a board with existing copper; "
                "pass --place off or omit --keep-existing-tracks"
            )
        dest.mkdir(parents=True, exist_ok=True)
        if place == "auto" and not preflight["needs_placement"]:
            placement_action = "skipped_preserved"
            placement_reason = preflight["reason"]
            print(f"[build] placement skipped (auto): {placement_reason}", file=sys.stderr, flush=True)
        elif run_place:
            placement_action = "ran"
            placement_reason = "forced (--place on)" if place == "on" else preflight["reason"]
            print(f"[build] running placement ({placement_reason})...", file=sys.stderr, flush=True)
            t_pl = time.perf_counter()
            if preflight["has_existing_tracks"] or preflight["has_filled_zones"]:
                _strip_copper_and_zone_fills(staged_pcb)
            plan_art = plan_board(
                staged_pcb,
                out_dir=dest / "place",
                face=face,
                overrides=overrides,
                remote_url=remote_url,
                verify=True,
                render=False,
            )
            plan_report = plan_art.report
            timings["placement"] = round(time.perf_counter() - t_pl, 2)

            plan_summary = (plan_report or {}).get("summary") or {}
            plan_hard_ok = bool(
                plan_art.result.hard_ok
                and plan_summary.get("hard_ok") is True
                and plan_art.placed_pcb is not None
                and plan_art.placed_pcb.is_file()
            )
            plan_hard_error = str(plan_summary.get("hard_error") or plan_art.result.hard_error or "")
            if not plan_hard_ok:
                timings["total"] = round(time.perf_counter() - t_total, 2)
                err_msg = plan_hard_error or "hard placement verification failed"
                fail_report: dict[str, Any] = {
                    "ok": False,
                    "error": f"Placement failed hard constraints: {err_msg}",
                    "hard_error": err_msg,
                    "input_board": str(src_pcb),
                    "final_pcb": None,
                    "project_dir": None,
                    "preflight": preflight,
                    "placement": {
                        "mode": place,
                        "action": "failed",
                        "reason": placement_reason,
                        "hard_ok": False,
                        "hard_error": err_msg,
                        "report": plan_report,
                    },
                    "route": None,
                    "silk": None,
                    "drc": None,
                    "audit": None,
                    "render": None,
                    "timing_seconds": timings,
                }
                report_json = atomic_write_json(dest / "build-report.json", fail_report, indent=2)
                print(
                    f"[build] FAILED placement in {timings['total']:.1f}s: {err_msg}",
                    file=sys.stderr,
                    flush=True,
                )
                return BuildArtifacts(
                    out_dir=dest,
                    final_pcb=None,
                    report_json=report_json,
                    ok=False,
                    report=fail_report,
                    placement_action="failed",
                    plan_report=plan_report,
                    route_summary=None,
                    silk_report=None,
                    drc=None,
                    audit=None,
                    render=None,
                )

            shutil.copy2(plan_art.placed_pcb, staged_pcb)

        # 3. Routing step
        t_rt = time.perf_counter()
        route_summary = route_board(
            stage_dir,
            dest,
            donor_pcb=Path(donor_pcb) if donor_pcb is not None else None,
            cfg=rcfg_run,
        )
        timings["route"] = round(time.perf_counter() - t_rt, 2)

    final_pcb = Path(route_summary["routed_pcb"])

    # 4. Silkscreen step
    silk_report: dict[str, Any] | None = None
    if silk:
        t_sk = time.perf_counter()
        silk_report = author_silkscreen(
            final_pcb,
            out_dir=dest / "silk",
            in_place=True,
            min_height_mm=silk_min_height_mm,
            stroke_mm=silk_stroke_mm,
            allow_back_overflow=silk_allow_back_overflow,
            add_pin1_dots=silk_pin1_dots,
            run_drc=rcfg.run_drc,
        )
        timings["silk"] = round(time.perf_counter() - t_sk, 2)

    # 5. Final canonical double-refill DRC
    final_drc: dict[str, Any] | None = None
    final_drc_raw: dict[str, Any] | None = None
    if rcfg.run_drc:
        t_drc = time.perf_counter()
        route_drc = route_summary.get("drc") or {}
        need_final_drc = (
            silk
            or (verify_double_refill and route_drc.get("byte_stable_refill") is not True)
            or not (dest / "drc-readonly.json").is_file()
        )
        if need_final_drc:
            final_drc, final_drc_raw = _canonical_drc_verify(
                final_pcb, dest, double_refill=verify_double_refill
            )
            # Re-verify silk DRC count in final receipt when silk=True
            if silk_report is not None:
                silk_types = {
                    vt: cnt
                    for vt, cnt in final_drc["violation_types"].items()
                    if vt.startswith("silk_") or vt.startswith("text_") or "silk" in vt
                }
                silk_report["silk_drc_violations"] = sum(silk_types.values())
                silk_report["silk_drc_types"] = silk_types
                silk_report["ok"] = bool(
                    silk_report["silk_drc_violations"] == 0
                    and len(silk_report.get("unplaced_refs") or ()) == 0
                    and silk_report["nonzero_angle_count"] == 0
                )
        else:
            final_drc = dict(route_drc)
            ro_path = dest / "drc-readonly.json"
            if ro_path.is_file():
                final_drc_raw = json.loads(ro_path.read_text(encoding="utf-8"))
        timings["final_drc"] = round(time.perf_counter() - t_drc, 2)

    # 6. Quality audit step
    t_au = time.perf_counter()
    audit_report = audit_board(final_pcb, drc_json=final_drc_raw, run_drc=False)
    timings["audit"] = round(time.perf_counter() - t_au, 2)

    if rcfg.run_drc:
        drc_ok = (
            not route_summary.get("cancelled")
            and final_drc is not None
            and not final_drc.get("drc_skipped")
            and final_drc["violations"] == 0
            and final_drc["unconnected"] == 0
            and final_drc["schematic_parity"] == 0
        )
    else:
        drc_ok = route_summary_ok(route_summary)

    refill_ok = (
        (not verify_double_refill)
        or (not rcfg.run_drc)
        or (final_drc is not None and final_drc.get("byte_stable_refill") is True)
    )
    oct_ok = audit_report["non_oct_segments"] == 0
    silk_ok = (
        (not silk)
        or (
            silk_report is not None
            and (
                silk_report["silk_drc_violations"] == 0
                if rcfg.run_drc
                else silk_report["silk_drc_violations"] in (0, None)
            )
            and silk_report["nonzero_angle_count"] == 0
            and (allow_partial_silk or len(silk_report.get("unplaced_refs") or ()) == 0)
        )
    )
    ok = bool(drc_ok and refill_ok and oct_ok and silk_ok)

    # If routing had only pre-silk DRC violations (causing route_board to stage in `failed-project`),
    # promote the now-verified board atomically into `dest/project` once the full build passes `ok`.
    proj_dir = dest / "project"
    failed_proj_dir = dest / "failed-project"
    if ok and final_pcb.parent.resolve() == failed_proj_dir.resolve():
        assert_owned_or_empty_dir(proj_dir)
        mark_dir_owned(failed_proj_dir)
        replace_dir_atomically(failed_proj_dir, proj_dir, require_owned=True)
        final_pcb = proj_dir / final_pcb.name
        if silk_report is not None:
            silk_report["pcb_path"] = str(final_pcb)
            atomic_write_json(dest / "silk" / "silk-report.json", silk_report, indent=2)

    # 7. Optional 3D render
    render_art: RenderArtifacts | None = None
    if render:
        t_rn = time.perf_counter()
        render_art = render_kicad_catalog(
            final_pcb,
            dest / "render",
            source_dir=src_pcb.parent,
            quarter=render_quarter,
            samples=render_samples,
            shadows=render_shadows,
            fab_options=render_fab,
        )
        timings["render"] = round(time.perf_counter() - t_rn, 2)

    timings["total"] = round(time.perf_counter() - t_total, 2)

    report: dict[str, Any] = {
        "ok": ok,
        "input_board": str(src_pcb),
        "final_pcb": str(final_pcb),
        "project_dir": str(final_pcb.parent),
        "preflight": preflight,
        "placement": {
            "mode": place,
            "action": placement_action,
            "reason": placement_reason,
            "report": plan_report,
        },
        "route": route_summary,
        "silk": silk_report,
        "drc": final_drc,
        "audit": audit_report,
        "render": render_art.to_summary() if render_art is not None else None,
        "timing_seconds": timings,
    }
    report_json = atomic_write_json(dest / "build-report.json", report, indent=2)

    print(
        f"[build] {'OK' if ok else 'NEEDS_ATTENTION'} in {timings['total']:.1f}s | "
        f"place={placement_action} | "
        f"drc={final_drc['violations'] if final_drc else 'skip'}/"
        f"{final_drc['unconnected'] if final_drc else 'skip'}/"
        f"{final_drc['schematic_parity'] if final_drc else 'skip'} "
        f"stable={final_drc.get('byte_stable_refill') if final_drc else None} | "
        f"non_oct={audit_report['non_oct_segments']} | "
        f"silk_front={silk_report['front_labels'] if silk_report else 'off'} "
        f"silk_back={silk_report['back_overflow'] if silk_report else 'off'} "
        f"dots={silk_report['pin1_dots'] if silk_report else 'off'}",
        file=sys.stderr,
        flush=True,
    )

    return BuildArtifacts(
        out_dir=dest,
        final_pcb=final_pcb,
        report_json=report_json,
        ok=ok,
        report=report,
        placement_action=placement_action,
        plan_report=plan_report,
        route_summary=route_summary,
        silk_report=silk_report,
        drc=final_drc,
        audit=audit_report,
        render=render_art,
    )
