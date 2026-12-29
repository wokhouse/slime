"""Post-widen connected-component pour bridger & DRC finisher (`python -B -m slime.route.repair <pcb> <out_dir>`).

Reads an already-routed KiCad 10 board, copies it safely into `out_dir` (unless `in_place=True`),
reconstructs exact obstacle occupancy from the actual widened tracks + vias, finds disconnected
multi-layer copper components via Union-Find, drops legal stitching vias or routes strict
conflict-free C A* bridges between components, prunes dangling vias by (net, x, y), and runs
canonical `--refill-zones --save-board` + read-only DRC.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Set, Tuple

from slime._kicad import pcbnew, run_kicad_drc
from slime.config import DEFAULT_MARGINS, NM
from slime.io_utils import copy_kicad_sidecars
from slime.route.components import (
    ExactViaChecker,
    bridge_net_components,
    default_layer_costs,
    stamp_copper_into_static,
)
from slime.route.emit import (
    extract_dangling_via_keys,
    extract_existing_copper,
    match_known_net,
)
from slime.route.extract import extract_board
from slime.route.kernel import KernelHandle


def _run_drc(pcb_path: Path, out_json: Path, refill: bool) -> Dict:
    return run_kicad_drc(
        pcb_path,
        out_json,
        refill_zones=refill,
        save_board=refill,
        schematic_parity=True,
        all_track_errors=True,
    )


def repair_board_opens(
    pcb_path: Path,
    out_dir: Path,
    step_um: int = 70,
    max_rounds: int = 4,
    *,
    in_place: bool = False,
    via_od_override_um: Optional[int] = None,
    via_drill_override_um: Optional[int] = None,
) -> Dict:
    """Close remaining post-widen pour/plane opens strictly conflict-free.

    By default (`in_place=False`), copies `pcb_path` and its matching sidecars into `out_dir`
    (or `out_dir/repaired` if `out_dir == pcb_path.parent`) so the caller's input is never mutated.
    """
    k = pcbnew()
    src_pcb = Path(pcb_path).resolve()
    if not src_pcb.is_file():
        raise FileNotFoundError(f"Board file not found: {src_pcb}")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if in_place:
        work_pcb = src_pcb
    else:
        copy_dir = (out_dir / "repaired") if out_dir == src_pcb.parent else out_dir
        work_pcb = copy_kicad_sidecars(src_pcb, copy_dir, copy_pcb=True)

    dr = _run_drc(work_pcb, out_dir / "drc-readonly.json", refill=False)
    if len(dr.get("violations", [])) == 0 and len(dr.get("unconnected_items", [])) == 0:
        return dr

    eb = extract_board(
        work_pcb,
        step_um=step_um,
        via_od_override_um=via_od_override_um,
        via_drill_override_um=via_drill_override_um,
    )
    known_nets = set(eb.net_ids.keys())
    L = len(eb.route_layers)
    step_mm = eb.step_um / 1000.0
    lcosts = default_layer_costs(L)
    pad_q = DEFAULT_MARGINS.repair_cushion_mm + 0.002

    # Stamp ALL existing tracks (at their actual widened widths) and vias as net-owned obstacles
    ex_tracks, ex_vias, _ = extract_existing_copper(work_pcb, eb)
    stamp_copper_into_static(eb, eb.static, ex_tracks, ex_vias, cushion_mm=pad_q, max_width_idx=0)
    existing_vias_nodes: Dict[str, List[int]] = defaultdict(list)
    for nn, vx, vy in ex_vias:
        if eb.net_ids.get(nn, -1) > 0:
            ix_v = max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
            iy_v = max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm))))
            existing_vias_nodes[nn].append(iy_v * eb.W + ix_v)

    any_modified = False
    with KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, eb.clearance_um, eb.static,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    ) as kh:
        for rnd in range(max_rounds):
            opens = dr.get("unconnected_items", [])
            viols = dr.get("violations", [])
            if not opens and not viols:
                break

            b = k.LoadBoard(str(work_pcb))
            net_info = b.GetNetInfo() if hasattr(b, "GetNetInfo") else None
            if net_info is not None and hasattr(net_info, "NetsByName"):
                net_by_name = {str(nm): obj for nm, obj in net_info.NetsByName().items() if obj is not None}
            else:
                net_by_name = {b.FindNet(i).GetNetname(): b.FindNet(i) for i in range(b.GetNetCount()) if b.FindNet(i)}
            added_any = False

            # Prune any dangling vias keyed by (net_name, round(x, 3), round(y, 3))
            bad_v = extract_dangling_via_keys(dr, known_nets)
            if bad_v:
                for tr in list(b.GetTracks()):
                    if tr.Type() == k.PCB_VIA_T:
                        p_ = tr.GetPosition()
                        vk = (tr.GetNetname(), round(p_.x / NM, 3), round(p_.y / NM, 3))
                        if vk in bad_v:
                            b.Delete(tr)
                            added_any = True

            # Build net-tagged exact via obstacle index ONCE per round (never poisoned across nets!)
            exact_checker = ExactViaChecker(b, eb)

            open_nets: Set[str] = set()
            for item in opens:
                for it_o in item.get("items", []):
                    nm = match_known_net(it_o.get("description", ""), known_nets)
                    if nm is not None:
                        open_nets.add(nm)

            for net_nm in sorted(open_nets):
                net_obj = net_by_name[net_nm]

                def add_seg(
                    rli: int,
                    u_pt: Tuple[float, float],
                    v_pt: Tuple[float, float],
                    w_mm: float,
                    _net_obj=net_obj,
                ) -> None:
                    if math.dist(u_pt, v_pt) < 1e-5:
                        return
                    seg = k.PCB_TRACK(b)
                    seg.SetStart(k.VECTOR2I(round(u_pt[0] * NM), round(u_pt[1] * NM)))
                    seg.SetEnd(k.VECTOR2I(round(v_pt[0] * NM), round(v_pt[1] * NM)))
                    seg.SetWidth(round(w_mm * NM))
                    seg.SetLayer(eb.route_layer_ids[rli])
                    b.Add(seg)
                    seg.SetNet(_net_obj)
                    seg.SetNetCode(_net_obj.GetNetCode())

                def add_via(vx: float, vy: float, _net_obj=net_obj) -> None:
                    v = k.PCB_VIA(b)
                    v.SetPosition(k.VECTOR2I(round(vx * NM), round(vy * NM)))
                    v.SetWidth(k.F_Cu, eb.via_od_um * 1000)
                    v.SetDrill(eb.via_drill_um * 1000)
                    v.SetViaType(k.VIATYPE_THROUGH)
                    v.SetLayerPair(k.F_Cu, k.B_Cu)
                    b.Add(v)
                    v.SetNet(_net_obj)
                    v.SetNetCode(_net_obj.GetNetCode())

                bridged = bridge_net_components(
                    b,
                    eb,
                    kh,
                    net_nm,
                    lcosts=lcosts,
                    via_cost=22.0,
                    emit_seg=add_seg,
                    emit_via=add_via,
                    vias=None,
                    own_via_nodes=existing_vias_nodes[net_nm],
                    exact_via_checker=exact_checker,
                    hf=1.15,
                    max_main_pts=480,
                    max_sub_pts=80,
                    max_targets=24,
                    on_components=lambda n, _r=rnd, _nn=net_nm: print(
                        f"  [repair r={_r}] {_nn}: {n} disconnected copper components",
                        file=sys.stderr,
                        flush=True,
                    ),
                )
                if bridged:
                    added_any = True

            if not added_any:
                break
            any_modified = True
            if not k.SaveBoard(str(work_pcb), b, True):
                raise RuntimeError(f"KiCad SaveBoard failed for {work_pcb}")
            # Parse refilled DRC directly during intermediate rounds; run readonly once at end
            dr = _run_drc(work_pcb, out_dir / f"drc-repair-{rnd}.json", refill=True)
            print(
                f"  [repair r={rnd}] DRC: viol={len(dr.get('violations', []))} "
                f"opens={len(dr.get('unconnected_items', []))} "
                f"parity={len(dr.get('schematic_parity', []))}",
                file=sys.stderr,
                flush=True,
            )

    if any_modified:
        dr = _run_drc(work_pcb, out_dir / "drc-readonly.json", refill=False)

    return dr


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m slime.route.repair",
        description="Post-widen connected-component pour bridger and DRC finisher.",
    )
    parser.add_argument("pcb", type=Path, help="Input .kicad_pcb path (copied unless --in-place).")
    parser.add_argument("out_dir", type=Path, help="Output directory for repaired board copy and DRC JSON.")
    parser.add_argument("--step-um", type=int, default=70, help="Repair grid pitch in microns (default: 70).")
    parser.add_argument("--max-rounds", type=int, default=4, help="Maximum repair rounds (default: 4).")
    parser.add_argument("--in-place", action="store_true", help="Modify input pcb file in place instead of copying.")
    args = parser.parse_args(argv)
    res = repair_board_opens(
        args.pcb,
        args.out_dir,
        step_um=args.step_um,
        max_rounds=args.max_rounds,
        in_place=args.in_place,
    )
    print(
        f"FINAL: viol={len(res['violations'])} opens={len(res['unconnected_items'])} "
        f"parity={len(res['schematic_parity'])} ignored={len(res['ignored_checks'])}"
    )
    return 0 if (not res["violations"] and not res["unconnected_items"] and not res["schematic_parity"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
