"""Multi-commodity L-layer Physarum (Optimal Transport) global corridor planner for PCBs.

Mathematical foundation & prior art:
- Tero, Kobayashi & Nakagaki, *J. Theor. Biol.* 244(4):553–564 (2007); Tero et al., *Science* 327:439 (2010):
  adaptive Kirchhoff transport `L(D) P = S` coupled to `dD/dt = f(|Q|) - D`.
- Bonifaci, Mehlhorn & Varma, *J. Theor. Biol.* 309:121–133 (2012); Bonifaci et al., *Theor. Comput. Sci.* 920:1 (2022):
  global convergence to shortest paths and multi-commodity Beckmann optimal transport (`min sum c_e ||Q_e||_2`).
- Straszak & Vishnoi, *SODA* 2016 / *ITCS* 2016 / *Math. Program.* 193:685 (2022):
  equivalence between Physarum dynamics, Riemannian steepest descent, and damped IRLS for min-cost flow.
- Facca, Cardin & Putti, *SIAM J. Appl. Math.* 78:651 (2018); Facca et al., *J. Sci. Comput.* 82:68 (2020);
  Facca, Cardin & Putti, *J. Comput. Phys.* 447:110700 (2021): Dynamic Monge–Kantorovich (DMK) PDE
  establishing convex congested transport (`0 < beta < 1`) vs concave branched transport (`beta > 1`).
- Lonardi, Facca, Putti & De Bacco, *Phys. Rev. Research* 3:043010 (2021); Lonardi, Putti & De Bacco,
  *Sci. Rep.* 12:7474 (2022); Ibrahim, Lonardi & De Bacco, *Algorithms* 14:189 (2021):
  multi-commodity & multilayer optimal transport with duality `beta_eff = 3 - 2 / gamma`, `2*Gamma_eff = 2 - gamma`:
  since `slime` collapses multi-lane bus fascicles into single super-commodities, convex `gamma < 1`
  (`beta_eff < 1`) disperses unrelated commodities into disjoint corridors while fascicles stay bundled.
- Liu et al., *CUGR 2.0* (*DAC* 2023) & Lin et al., *InstantGR* (*ICCAD* 2024):
  coarse-to-fine 3D global corridor crystallization into windowed detailed routing.

Supports optional remote CUDA offload (`SLIME_SOLVER_REMOTE=host:port`, SLT1 op=2, PH01/PHR1 2-layer
and PH02/PHR2 L-layer binary protocols) with transparent local SciPy sparse LU fallback.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import struct
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely as sh

from slime.config import (
    DEFAULT_PHYSARUM_GAMMA,
    DEFAULT_PHYSARUM_ITERS,
    DEFAULT_PHYSARUM_PITCH_MM,
    DEFAULT_VIA_MM,
    MAX_WIRE_FRAME_BYTES,
    PHYSARUM,
    resolve_remote_url,
)
from slime.engine import RemoteSolverClient
from slime.nets import is_fast_signal_net, is_ground_net, is_power_net
from slime.route.extract import ExtractedBoard

log = logging.getLogger(__name__)

# Layer roles (kept in lockstep with slime/cpp/slime_proto.h)
LAYER_SIG_ANY = 0
LAYER_SIG_H = 1
LAYER_SIG_V = 2
LAYER_PLANE_DEDICATED = 3
LAYER_PLANE_MIXED = 4

# Via technology kinds (kept in lockstep with slime/cpp/slime_proto.h)
VIA_KIND_THROUGH = 0
VIA_KIND_BLIND = 1
VIA_KIND_BURIED = 2
VIA_KIND_MICROVIA = 3

# PH02 / PHR2 feature flags
PH02_FLAG_FP16_BBOX = 1


@dataclass(frozen=True)
class LayerSpec:
    """Per-layer physical role and directional resistance/capacity model for L-layer Physarum."""

    name: str
    stack_idx: int
    role: int = LAYER_SIG_ANY
    cost_x: float = 1.0
    cost_y: float = 1.0
    cost_diag: float = 1.06
    base_cost: float = 1.0
    cap_edge: float = PHYSARUM.edge_cap

    @classmethod
    def outer(
        cls,
        name: str,
        stack_idx: int,
        *,
        base_cost: float = 1.0,
        cap_edge: float = PHYSARUM.edge_cap,
    ) -> "LayerSpec":
        return cls(
            name=name,
            stack_idx=stack_idx,
            role=LAYER_SIG_ANY,
            cost_x=1.0,
            cost_y=1.0,
            cost_diag=1.06,
            base_cost=base_cost,
            cap_edge=cap_edge,
        )

    @classmethod
    def inner_h(
        cls,
        name: str,
        stack_idx: int,
        *,
        base_cost: float = 1.05,
        cap_edge: float = PHYSARUM.edge_cap,
    ) -> "LayerSpec":
        return cls(
            name=name,
            stack_idx=stack_idx,
            role=LAYER_SIG_H,
            cost_x=0.85,
            cost_y=1.85,
            cost_diag=1.45,
            base_cost=base_cost,
            cap_edge=cap_edge,
        )

    @classmethod
    def inner_v(
        cls,
        name: str,
        stack_idx: int,
        *,
        base_cost: float = 1.05,
        cap_edge: float = PHYSARUM.edge_cap,
    ) -> "LayerSpec":
        return cls(
            name=name,
            stack_idx=stack_idx,
            role=LAYER_SIG_V,
            cost_x=1.85,
            cost_y=0.85,
            cost_diag=1.45,
            base_cost=base_cost,
            cap_edge=cap_edge,
        )

    @classmethod
    def dedicated_plane(cls, name: str, stack_idx: int) -> "LayerSpec":
        return cls(
            name=name,
            stack_idx=stack_idx,
            role=LAYER_PLANE_DEDICATED,
            cost_x=1.0,
            cost_y=1.0,
            cost_diag=1.06,
            base_cost=10.0,
            cap_edge=PHYSARUM.edge_cap,
        )

    @classmethod
    def mixed_plane(
        cls,
        name: str,
        stack_idx: int,
        *,
        prefer: str = "V",
        base_cost: float = 1.35,
        cap_edge: float = PHYSARUM.edge_cap,
    ) -> "LayerSpec":
        p = prefer.upper()
        if p == "H":
            cx, cy, cd = 0.85, 1.85, 1.45
        elif p == "V":
            cx, cy, cd = 1.85, 0.85, 1.45
        else:
            cx, cy, cd = 1.0, 1.0, 1.06
        return cls(
            name=name,
            stack_idx=stack_idx,
            role=LAYER_PLANE_MIXED,
            cost_x=cx,
            cost_y=cy,
            cost_diag=cd,
            base_cost=base_cost,
            cap_edge=cap_edge,
        )


@dataclass(frozen=True)
class ViaTypeSpec:
    """Span-aware via technology specification (through, blind, buried, or microvia)."""

    kind: int
    l_lo: int
    l_hi: int
    via_len_mm: float = DEFAULT_VIA_MM
    cap: float = PHYSARUM.via_cap
    cost_mul: float = 1.0
    allow_mask: int = 0xFFFFFFFF
    od_um: int = 400
    drill_um: int = 200

    def span_mask(self) -> int:
        return ((1 << (self.l_hi - self.l_lo + 1)) - 1) << self.l_lo

    def effective_allow_mask(self, n_layers: int) -> int:
        all_valid = (1 << n_layers) - 1
        sm = self.span_mask() & all_valid
        am = sm if self.allow_mask == 0 else (int(self.allow_mask) & sm)
        return am

    def spans_overlap(self, other: "ViaTypeSpec") -> bool:
        return max(self.l_lo, other.l_lo) <= min(self.l_hi, other.l_hi)

    def is_stacked_microvia_pair(self, other: "ViaTypeSpec") -> bool:
        return (
            self.kind == VIA_KIND_MICROVIA
            and other.kind == VIA_KIND_MICROVIA
            and (self.l_hi == other.l_lo or other.l_hi == self.l_lo)
        )


def _stack_layer_sort_key(layer_name: str) -> Tuple[int, int, str]:
    if layer_name == "F.Cu":
        return (0, 0, layer_name)
    if layer_name == "B.Cu":
        return (2, 0, layer_name)
    if layer_name.startswith("In") and layer_name.endswith(".Cu"):
        try:
            return (1, int(layer_name[2:-3]), layer_name)
        except ValueError:
            pass
    return (1, 99, layer_name)


def build_stackup_layer_specs(
    all_layers: Sequence[str],
    *,
    dedicated_planes: Sequence[str] = (),
    mixed_planes: Sequence[str] = (),
) -> List[LayerSpec]:
    """Construct physical-order `LayerSpec` list with isotropic outer and orthogonal H/V inner layers."""
    ded = set(dedicated_planes)
    mix = set(mixed_planes) - ded
    n_tot = len(all_layers)
    specs: List[LayerSpec] = []
    inner_sig_idx = 0
    for idx, name in enumerate(all_layers):
        if name in ded:
            specs.append(LayerSpec.dedicated_plane(name, idx))
        elif name == "F.Cu" or idx == 0:
            specs.append(LayerSpec.outer(name, idx, base_cost=1.0))
        elif name == "B.Cu" or idx == n_tot - 1:
            b_cost = 1.28 if n_tot <= 2 else 1.15
            specs.append(LayerSpec.outer(name, idx, base_cost=b_cost))
        elif name in mix:
            pref = "H" if (inner_sig_idx % 2 == 0) else "V"
            specs.append(LayerSpec.mixed_plane(name, idx, prefer=pref, base_cost=1.35))
            inner_sig_idx += 1
        else:
            if inner_sig_idx % 2 == 0:
                specs.append(LayerSpec.inner_h(name, idx, base_cost=1.05))
            else:
                specs.append(LayerSpec.inner_v(name, idx, base_cost=1.05))
            inner_sig_idx += 1
    return specs


def build_default_via_specs(
    layer_specs: Sequence[LayerSpec],
    *,
    allow_blind_buried: bool = False,
    allow_microvias: bool = False,
    via_len_mm: float = DEFAULT_VIA_MM,
    via_od_um: int = 400,
    via_drill_um: int = 200,
) -> List[ViaTypeSpec]:
    """Construct default via technologies for a stackup (through always; optional blind/buried/microvias)."""
    nl = len(layer_specs)
    if nl < 2:
        return []
    sig_layers = [ls.stack_idx for ls in layer_specs if ls.role != LAYER_PLANE_DEDICATED]
    sig_mask = 0
    for l in sig_layers:
        sig_mask |= (1 << l)
    if len(sig_layers) < 2:
        return []

    vias: List[ViaTypeSpec] = [
        ViaTypeSpec(
            kind=VIA_KIND_THROUGH,
            l_lo=0,
            l_hi=nl - 1,
            via_len_mm=via_len_mm,
            cap=PHYSARUM.via_cap,
            cost_mul=1.0,
            allow_mask=sig_mask,
            od_um=via_od_um,
            drill_um=via_drill_um,
        )
    ]

    if allow_blind_buried and nl >= 4:
        # Top blind via from F.Cu to first inner signal layer (if shorter than full stack)
        inner_sigs = [l for l in sig_layers if 0 < l < nl - 1]
        if inner_sigs:
            top_target = inner_sigs[0]
            if top_target < nl - 1:
                vias.append(
                    ViaTypeSpec(
                        kind=VIA_KIND_BLIND,
                        l_lo=0,
                        l_hi=top_target,
                        via_len_mm=via_len_mm * 0.65,
                        cap=PHYSARUM.via_cap * 1.15,
                        cost_mul=0.72,
                        allow_mask=sig_mask,
                        od_um=max(250, int(round(via_od_um * 0.75))),
                        drill_um=max(100, int(round(via_drill_um * 0.75))),
                    )
                )
            bot_target = inner_sigs[-1]
            if bot_target > 0:
                vias.append(
                    ViaTypeSpec(
                        kind=VIA_KIND_BLIND,
                        l_lo=bot_target,
                        l_hi=nl - 1,
                        via_len_mm=via_len_mm * 0.65,
                        cap=PHYSARUM.via_cap * 1.15,
                        cost_mul=0.72,
                        allow_mask=sig_mask,
                        od_um=max(250, int(round(via_od_um * 0.75))),
                        drill_um=max(100, int(round(via_drill_um * 0.75))),
                    )
                )
            if len(inner_sigs) >= 2:
                vias.append(
                    ViaTypeSpec(
                        kind=VIA_KIND_BURIED,
                        l_lo=inner_sigs[0],
                        l_hi=inner_sigs[-1],
                        via_len_mm=via_len_mm * 0.70,
                        cap=PHYSARUM.via_cap * 1.10,
                        cost_mul=0.78,
                        allow_mask=sig_mask,
                        od_um=max(250, int(round(via_od_um * 0.75))),
                        drill_um=max(100, int(round(via_drill_um * 0.75))),
                    )
                )

    if allow_microvias and nl >= 4:
        # Laser microvias connect adjacent layers on outer build-up steps when both endpoints are routable
        for l_a, l_b in ((0, 1), (1, 2), (nl - 3, nl - 2), (nl - 2, nl - 1)):
            if 0 <= l_a < l_b < nl:
                if (
                    layer_specs[l_a].role != LAYER_PLANE_DEDICATED
                    and layer_specs[l_b].role != LAYER_PLANE_DEDICATED
                ):
                    if not any(v.l_lo == l_a and v.l_hi == l_b for v in vias):
                        vias.append(
                            ViaTypeSpec(
                                kind=VIA_KIND_MICROVIA,
                                l_lo=l_a,
                                l_hi=l_b,
                                via_len_mm=via_len_mm * 0.45,
                                cap=PHYSARUM.via_cap * 1.25,
                                cost_mul=0.55,
                                allow_mask=(1 << l_a) | (1 << l_b),
                                od_um=max(200, int(round(via_od_um * 0.55))),
                                drill_um=max(100, int(round(via_drill_um * 0.50))),
                            )
                        )
    return vias[: PHYSARUM.max_via_types]


@dataclass
class PhysarumGuide:
    x0_mm: float
    y0_mm: float
    pitch_mm: float
    nx: int
    ny: int
    n_layers: int
    total_vein: np.ndarray              # float32[L, ny, nx] in [0, 1]
    net_flow: Dict[str, np.ndarray]     # net_name -> float32[L, ny, nx] in [0, 1]
    runtime_ms: float
    n_nodes: int
    backend: str                        # 'cuda' or 'scipy'
    fallback_reason: Optional[str] = None
    layer_names: Tuple[str, ...] = ()
    layer_specs: Tuple[LayerSpec, ...] = ()
    via_specs: Tuple[ViaTypeSpec, ...] = ()
    plane_cut: Optional[np.ndarray] = None  # optional float32[L, ny, nx] dedicated-plane antipad density
    capsule_resist: Optional[np.ndarray] = None  # optional float32[L, ny, nx] graded organ-capsule resistance (>= 1.0)
    _flow_sum_cache: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def _get_flow_sum(self) -> np.ndarray:
        """Sum of distinct commodity normalized flow maps (fixes apples-vs-oranges `tot - own` subtraction)."""
        if self._flow_sum_cache is None:
            acc = np.zeros_like(self.total_vein, dtype=np.float32)
            seen_ids: Set[int] = set()
            for arr in self.net_flow.values():
                aid = id(arr)
                if aid not in seen_ids and arr.shape == acc.shape:
                    seen_ids.add(aid)
                    acc += arr
            self._flow_sum_cache = np.maximum(acc, 1e-6)
        return self._flow_sum_cache

    def net_layer_costs(self, eb: ExtractedBoard, net_name: str, base_lcosts: Sequence[float]) -> List[float]:
        """Derive a gentle per-layer assignment prior from converged PH02 per-layer flux share."""
        arr = self.net_flow.get(net_name)
        if arr is None or len(base_lcosts) <= 1:
            return list(base_lcosts)
        lay_map = self._resolve_layer_map(eb)
        shares = [float(arr[lay_map[li]].sum()) for li in range(len(base_lcosts))]
        tot = sum(shares)
        if tot <= 1e-6:
            return list(base_lcosts)
        mean_s = 1.0 / len(base_lcosts)
        out: List[float] = []
        for li, bc in enumerate(base_lcosts):
            frac = shares[li] / tot
            # Preferred Physarum layer gets slight discount (-0.08), unused layer mild nudge (+0.10)
            delta = -0.10 * (frac - mean_s) / max(mean_s, 0.25)
            out.append(max(0.0, float(bc) + max(-0.08, min(0.12, delta))))
        return out

    @property
    def has_hv_bias(self) -> bool:
        return any(
            ls.role != LAYER_PLANE_DEDICATED and abs(ls.cost_x - ls.cost_y) > 1e-3
            for ls in self.layer_specs
        )

    def _resolve_layer_map(self, eb: ExtractedBoard) -> List[int]:
        L_eb = len(eb.route_layers)
        if self.layer_names:
            name_to_idx = {nm: idx for idx, nm in enumerate(self.layer_names)}
            if all(ln in name_to_idx for ln in eb.route_layers):
                return [name_to_idx[ln] for ln in eb.route_layers]
        if self.n_layers == L_eb:
            return list(range(L_eb))
        if self.n_layers == 1:
            return [0] * L_eb
        # Exact proportional fallback when a coarser guide is applied to a finer stackup
        out: List[int] = []
        for li in range(L_eb):
            if li == 0:
                out.append(0)
            elif li == L_eb - 1:
                out.append(self.n_layers - 1)
            else:
                out.append(min(self.n_layers - 1, li))
        return out

    def build_net_cost_bias(
        self,
        eb: ExtractedBoard,
        net_name: str,
        *,
        own_gain: float = 0.36,
        foreign_gain: float = 0.65,
        lo: float = 0.64,
        hi: float = 1.85,
        directional: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Full-board bias delegate onto `SlimePlan.windowed_cost_bias` (single source of truth)."""
        plan = SlimePlan(guide=self, route_layer_map=tuple(self._resolve_layer_map(eb)), corridors={}, fascicles={})
        return plan.windowed_cost_bias(
            eb, net_name, (0, 0, eb.W - 1, eb.H - 1),
            directional=directional, own_gain=own_gain, foreign_gain=foreign_gain,
            lo=lo, hi=hi, capsule_weight=0.0,
        )

    def build_fascicle_slot_bias(
        self,
        eb: ExtractedBoard,
        fascicle_id: str,
        lane_idx: int,
        n_lanes: int,
        lane_pitch_mm: float,
        normal_xy: Tuple[float, float],
        *,
        own_gain: float = 0.40,
        foreign_gain: float = 0.65,
        lo: float = 0.60,
        hi: float = 1.85,
    ) -> np.ndarray:
        """Full-board fascicle slot delegate onto `SlimePlan.windowed_cost_bias` (single source of truth)."""
        plan = SlimePlan(guide=self, route_layer_map=tuple(self._resolve_layer_map(eb)), corridors={}, fascicles={})
        slot_mm = (float(lane_idx) - 0.5 * float(max(1, n_lanes) - 1)) * lane_pitch_mm
        res = plan.windowed_cost_bias(
            eb, fascicle_id, (0, 0, eb.W - 1, eb.H - 1),
            directional=False, own_gain=own_gain, foreign_gain=foreign_gain,
            lo=lo, hi=hi, slot_offset_mm=slot_mm, normal_xy=normal_xy, capsule_weight=0.0,
        )
        assert isinstance(res, np.ndarray)
        return res


@dataclass(frozen=True)
class FascicleSpine:
    """Ordered arterial guide for one M >= 2 co-directed differential bus."""

    fascicle_id: str
    preferred_layer_mask: int
    normal_xy: Tuple[float, float]
    lane_pitch_mm: float
    lane_ids: Tuple[str, ...]
    bbox_cells: Tuple[int, int, int, int]


@dataclass(frozen=True)
class SlimeCorridor:
    """Compact coarse-grid global corridor emitted by multi-commodity Physarum OT.

    Typically < 2-4 KiB per net (cropped fp16 coarse slice), replacing dense full-board float32 caches.
    """

    key: str
    coarse_bbox: Tuple[int, int, int, int]  # (y0, x0, y1, x1) on coarse Physarum grid
    tight_bbox_cells: Tuple[int, int, int, int]  # (bx0, by0, bx1, by1) inclusive on fine eb grid
    preferred_layer_mask: int  # uint32 route_layer bitmask carrying >= 15% of converged flux
    layer_costs_delta: Tuple[float, ...]  # len == len(eb.route_layers)
    flow_crop_fp16: np.ndarray  # float16[L_route, y1-y0, x1-x0]
    fascicle_id: Optional[str] = None
    lane_idx: int = -1
    n_lanes: int = 1
    lane_pitch_mm: float = 0.0
    normal_xy: Tuple[float, float] = (0.0, 1.0)


@dataclass
class SlimePlan:
    """Unified pcbnew-free contract bridging coarse Physarum OT -> windowed C crystallization -> legalizers."""

    guide: PhysarumGuide
    route_layer_map: Tuple[int, ...]
    corridors: Dict[str, SlimeCorridor]
    fascicles: Dict[str, FascicleSpine]

    def windowed_cost_bias(
        self,
        eb: ExtractedBoard,
        key: str,
        bbox: Tuple[int, int, int, int],
        *,
        directional: bool = False,
        own_gain: float = 0.36,
        foreign_gain: float = 0.65,
        lo: float = 0.66,
        hi: float = 2.40,
        slot_offset_mm: float = 0.0,
        normal_xy: Tuple[float, float] = (0.0, 1.0),
        own_pad_xys: Sequence[Tuple[float, float]] = (),
        capsule_weight: float = 0.45,
        return_bias_win: Optional[np.ndarray] = None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Upsample Physarum flux + organ-capsule perimeter resistance STRICTLY inside `bbox=(bx0,by0,bx1,by1)`.

        Uses 10-50x less RAM than full-board bias arrays and feeds identical organ-capsule avoidance
        to BOTH coupled-pose `pair_kernel.c` AND single-ended `kernel.c` (no duplicate rasterization!).
        """
        g = self.guide
        bx0 = max(0, min(eb.W - 1, int(bbox[0])))
        by0 = max(0, min(eb.H - 1, int(bbox[1])))
        bx1 = max(bx0, min(eb.W - 1, int(bbox[2])))
        by1 = max(by0, min(eb.H - 1, int(bbox[3])))
        step_mm = eb.step_um / 1000.0

        xs_r = eb.x0_mm + np.arange(bx0, bx1 + 1, dtype=np.float64) * step_mm
        ys_r = eb.y0_mm + np.arange(by0, by1 + 1, dtype=np.float64) * step_mm
        ix_p = np.clip(np.floor((xs_r - g.x0_mm) / g.pitch_mm).astype(np.int32), 0, g.nx - 1)
        iy_p = np.clip(np.floor((ys_r - g.y0_mm) / g.pitch_mm).astype(np.int32), 0, g.ny - 1)

        lay_map = list(self.route_layer_map)
        tot_up = g.total_vein[lay_map][:, iy_p[:, None], ix_p[None, :]]
        own_src = g.net_flow.get(key)
        if own_src is not None:
            own_up = own_src[lay_map][:, iy_p[:, None], ix_p[None, :]]
            fsum_up = g._get_flow_sum()[lay_map][:, iy_p[:, None], ix_p[None, :]]
            own_contrib = tot_up * (own_up / fsum_up)
            if abs(slot_offset_mm) > 1e-4:
                nx_u, ny_u = float(normal_xy[0]), float(normal_xy[1])
                ix_s = np.clip(np.floor((xs_r - slot_offset_mm * nx_u - g.x0_mm) / g.pitch_mm).astype(np.int32), 0, g.nx - 1)
                iy_s = np.clip(np.floor((ys_r - slot_offset_mm * ny_u - g.y0_mm) / g.pitch_mm).astype(np.int32), 0, g.ny - 1)
                slot_up = own_src[lay_map][:, iy_s[:, None], ix_s[None, :]]
            else:
                slot_up = own_up
        else:
            slot_up = np.zeros_like(tot_up)
            own_contrib = np.zeros_like(tot_up)
        foreign_up = np.maximum(0.0, tot_up - own_contrib)
        mod = (1.0 - own_gain * slot_up + foreign_gain * foreign_up).astype(np.float32)

        # Propagate graded all-layer organ-capsule impedance directly from Physarum into fine A*,
        # exempting a local 1.35 mm radial exit around this net's own pads (fast 1D+1D broadcast, no meshgrid!)
        if g.capsule_resist is not None and capsule_weight > 0.0:
            cap_up = g.capsule_resist[lay_map][:, iy_p[:, None], ix_p[None, :]]
            excess = np.maximum(0.0, cap_up - 1.0)
            if own_pad_xys and np.any(excess > 0.0):
                exempt = np.zeros((len(ys_r), len(xs_r)), dtype=bool)
                r2 = 1.35 * 1.35
                for px, py in own_pad_xys:
                    dx2 = (xs_r - px) ** 2
                    dy2 = (ys_r - py) ** 2
                    exempt |= (dy2[:, None] + dx2[None, :]) <= r2
                if np.any(exempt):
                    excess = excess.copy()
                    excess[:, exempt] = 0.0
            mod = mod * (1.0 + float(capsule_weight) * excess)

        if return_bias_win is not None:
            mod = mod * return_bias_win
        mod = np.clip(mod, lo, hi).astype(np.float32)

        if not directional:
            return np.ascontiguousarray(mod.ravel())

        mod_x = mod.copy()
        mod_y = mod.copy()
        if g.layer_specs:
            spec_by_idx = {ls.stack_idx: ls for ls in g.layer_specs}
            spec_by_name = {ls.name: ls for ls in g.layer_specs}
            lo_d = lo * 0.85
            hi_d = hi * 1.35
            for li, rname in enumerate(eb.route_layers):
                ls = spec_by_name.get(rname) or spec_by_idx.get(lay_map[li])
                if ls is not None and abs(ls.cost_x - ls.cost_y) > 1e-3:
                    gm = math.sqrt(ls.cost_x * ls.cost_y)
                    mod_x[li] = np.clip(mod_x[li] * float(ls.cost_x / gm), lo_d, hi_d)
                    mod_y[li] = np.clip(mod_y[li] * float(ls.cost_y / gm), lo_d, hi_d)
        return np.ascontiguousarray(mod_x.ravel()), np.ascontiguousarray(mod_y.ravel())

    def windowed_corridor_mask(
        self,
        eb: ExtractedBoard,
        key: str,
        bbox: Tuple[int, int, int, int],
        *,
        thresh: float = 0.18,
    ) -> Optional[np.ndarray]:
        """Return compact uint8[L_eb * bH * bW] mask (1 inside dilated Physarum vein, 0 outside)."""
        g = self.guide
        own_src = g.net_flow.get(key)
        if own_src is None:
            return None
        bx0 = max(0, min(eb.W - 1, int(bbox[0])))
        by0 = max(0, min(eb.H - 1, int(bbox[1])))
        bx1 = max(bx0, min(eb.W - 1, int(bbox[2])))
        by1 = max(by0, min(eb.H - 1, int(bbox[3])))
        step_mm = eb.step_um / 1000.0
        lay_map = list(self.route_layer_map)

        sub = own_src[lay_map] >= float(thresh)
        dil = sub.copy()
        dil[:, 1:, :] |= sub[:, :-1, :]
        dil[:, :-1, :] |= sub[:, 1:, :]
        dil[:, :, 1:] |= sub[:, :, :-1]
        dil[:, :, :-1] |= sub[:, :, 1:]

        xs_r = eb.x0_mm + np.arange(bx0, bx1 + 1, dtype=np.float64) * step_mm
        ys_r = eb.y0_mm + np.arange(by0, by1 + 1, dtype=np.float64) * step_mm
        ix_p = np.clip(np.floor((xs_r - g.x0_mm) / g.pitch_mm).astype(np.int32), 0, g.nx - 1)
        iy_p = np.clip(np.floor((ys_r - g.y0_mm) / g.pitch_mm).astype(np.int32), 0, g.ny - 1)
        mask_up = dil[:, iy_p[:, None], ix_p[None, :]].astype(np.uint8)
        return np.ascontiguousarray(mask_up.ravel())

    def flow_width_scale(self, net_name: str, li: int, x_mm: float, y_mm: float, *, alpha: float = 2.8) -> Optional[float]:
        """Sample converged Physarum power-net flux directly for trunk-to-leaf tapering (`(q/q_max)^(1/alpha)`).

        Note: `alpha = 2.8` is a conservative aesthetic taper for PCB leaf stems (distinct from
        planar Joule-optimal `alpha = 1.0` and IPC-2221 constant-temp-rise `alpha = 0.725`).
        """
        corr = self.corridors.get(net_name)
        if corr is None or corr.flow_crop_fp16.size == 0:
            return None
        g = self.guide
        y0, x0, y1, x1 = corr.coarse_bbox
        ix = int(math.floor((x_mm - g.x0_mm) / g.pitch_mm)) - x0
        iy = int(math.floor((y_mm - g.y0_mm) / g.pitch_mm)) - y0
        if not (0 <= ix < (x1 - x0) and 0 <= iy < (y1 - y0)):
            return None
        crop = corr.flow_crop_fp16
        q_max = float(crop.max())
        if q_max <= 1e-4:
            return None
        q_loc = float(crop[li, iy, ix]) if 0 <= li < crop.shape[0] else 0.0
        q_loc = max(q_loc, float(crop[:, iy, ix].max()) * 0.85)
        ratio = max(0.05, min(1.0, q_loc / q_max))
        return max(0.40, min(1.0, ratio ** (1.0 / max(1.0, alpha))))


def build_slime_plan(
    eb: ExtractedBoard,
    guide: PhysarumGuide,
    *,
    fascicles: Sequence[Any] = (),
    se_groups: Sequence[Any] = (),
    corridor_thresh: float = 0.22,
    pad_margin_mm: float = 2.5,
) -> SlimePlan:
    """Extract a compact, zero-`pcbnew` `SlimePlan` (corridors + disjoint fascicle & SE-bus layer spines) from `PhysarumGuide`."""
    lay_map = tuple(guide._resolve_layer_map(eb))
    L_eb = len(eb.route_layers)
    step_mm = eb.step_um / 1000.0
    pad_cells_m = max(12, int(round(pad_margin_mm / step_mm)))
    all_lmask = (1 << L_eb) - 1

    # 1. Assign disjoint preferred signal layers across competing M >= 2 fascicles on 3L+ boards
    fasc_spines: Dict[str, FascicleSpine] = {}
    hop_to_fasc: Dict[str, Tuple[Any, int]] = {}
    se_net_pref: Dict[str, Tuple[int, Tuple[float, ...]]] = {}
    layer_load = [0] * L_eb

    multi_fascs = [f for f in fascicles if len(f.hops) >= 2]
    for f in sorted(multi_fascs, key=lambda x: -len(x.hops)):
        arr = guide.net_flow.get(f.fascicle_id)
        f_pad_xys: List[Tuple[float, float]] = []
        f_pad_mask = 0
        for h in f.hops:
            for pk in (h.p_pad_a, h.n_pad_a, h.p_pad_b, h.n_pad_b):
                pd = eb.pads.get(pk)
                if pd is not None:
                    f_pad_xys.append(pd.xy_mm)
                    for pli in pd.layers:
                        f_pad_mask |= (1 << pli)
        if arr is not None and L_eb >= 3:
            shares = [float(arr[lay_map[li]].sum()) for li in range(L_eb)]
            tot_s = max(sum(shares), 1e-6)
            scored = sorted(range(L_eb), key=lambda li: (layer_load[li], -(shares[li] / tot_s)))
            pick_li = scored[0]
            layer_load[pick_li] += 1
            pref_mask = (1 << pick_li) | f_pad_mask
            if L_eb >= 4 and len(scored) >= 2 and shares[scored[1]] / tot_s >= 0.25:
                pref_mask |= (1 << scored[1])
        else:
            pref_mask = all_lmask

        xs_c = [p[0] for p in f_pad_xys] or [eb.x0_mm]
        ys_c = [p[1] for p in f_pad_xys] or [eb.y0_mm]
        if arr is not None:
            nz = np.argwhere(arr[list(lay_map)] >= corridor_thresh)
            if nz.size > 0:
                xs_c.extend([guide.x0_mm + float(nz[:, 2].min()) * guide.pitch_mm, guide.x0_mm + float(nz[:, 2].max() + 1) * guide.pitch_mm])
                ys_c.extend([guide.y0_mm + float(nz[:, 1].min()) * guide.pitch_mm, guide.y0_mm + float(nz[:, 1].max() + 1) * guide.pitch_mm])
        bx0 = max(1, int(math.floor((min(xs_c) - eb.x0_mm) / step_mm)) - pad_cells_m)
        by0 = max(1, int(math.floor((min(ys_c) - eb.y0_mm) / step_mm)) - pad_cells_m)
        bx1 = min(eb.W - 2, int(math.ceil((max(xs_c) - eb.x0_mm) / step_mm)) + pad_cells_m)
        by1 = min(eb.H - 2, int(math.ceil((max(ys_c) - eb.y0_mm) / step_mm)) + pad_cells_m)

        fasc_spines[f.fascicle_id] = FascicleSpine(
            fascicle_id=f.fascicle_id,
            preferred_layer_mask=pref_mask,
            normal_xy=f.normal_xy,
            lane_pitch_mm=f.lane_pitch_mm,
            lane_ids=tuple(h.hop_id for h in f.hops),
            bbox_cells=(bx0, by0, bx1, by1),
        )
        for li_h, h in enumerate(f.hops):
            hop_to_fasc[h.p_net] = (f, li_h)
            hop_to_fasc[h.n_net] = (f, li_h)
            hop_to_fasc[h.pair_id] = (f, li_h)

    # 1b. Assign ONE shared primary signal layer per matched single-ended bus group (layer & via parity)
    for grp in sorted(se_groups, key=lambda x: -len(x.nets)):
        if L_eb < 3 or len(grp.nets) < 4:
            continue
        g_pad_mask = 0
        g_shares = [0.0] * L_eb
        for nn in grp.nets:
            for pk in eb.net_pads.get(nn, ()):
                pd = eb.pads.get(pk)
                if pd is not None:
                    for pli in pd.layers:
                        g_pad_mask |= (1 << pli)
            arr_n = guide.net_flow.get(nn)
            if arr_n is not None:
                for li in range(L_eb):
                    g_shares[li] += float(arr_n[lay_map[li]].sum())
        tot_g = sum(g_shares)
        if tot_g <= 1e-6:
            continue
        # If all endpoints lie on one single surface layer and it carries >= 15% flux, prefer zero-via routing there;
        # otherwise pick the single highest-flux stripline layer (lowest load tie-break) so every bit shares equal vias.
        ep_lays = [li for li in range(L_eb) if (g_pad_mask & (1 << li))]
        if len(ep_lays) == 1 and (g_shares[ep_lays[0]] / tot_g) >= 0.15 and layer_load[ep_lays[0]] == 0:
            pick_li = ep_lays[0]
        else:
            pick_li = min(range(L_eb), key=lambda li: (layer_load[li], -(g_shares[li] / tot_g)))
        layer_load[pick_li] += 1
        g_pref_mask = (1 << pick_li) | g_pad_mask
        g_deltas = tuple(
            -0.08 if li == pick_li else (0.35 if (g_pad_mask & (1 << li)) else 0.45)
            for li in range(L_eb)
        )
        for nn in grp.nets:
            se_net_pref[nn] = (g_pref_mask, g_deltas)

    # 2. Extract compact per-key SlimeCorridors
    corridors: Dict[str, SlimeCorridor] = {}
    for key, arr in guide.net_flow.items():
        sub = arr[list(lay_map)]
        nz = np.argwhere(sub >= corridor_thresh)
        if nz.size > 0:
            cy0 = max(0, int(nz[:, 1].min()) - 1)
            cx0 = max(0, int(nz[:, 2].min()) - 1)
            cy1 = min(guide.ny, int(nz[:, 1].max()) + 2)
            cx1 = min(guide.nx, int(nz[:, 2].max()) + 2)
        else:
            cy0, cx0, cy1, cx1 = 0, 0, guide.ny, guide.nx
        crop_fp16 = sub[:, cy0:cy1, cx0:cx1].astype(np.float16)

        min_x = guide.x0_mm + cx0 * guide.pitch_mm
        max_x = guide.x0_mm + cx1 * guide.pitch_mm
        min_y = guide.y0_mm + cy0 * guide.pitch_mm
        max_y = guide.y0_mm + cy1 * guide.pitch_mm
        pad_lmask = 0
        for pk in eb.net_pads.get(key, ()):
            pd = eb.pads.get(pk)
            if pd is not None:
                min_x = min(min_x, pd.xy_mm[0])
                max_x = max(max_x, pd.xy_mm[0])
                min_y = min(min_y, pd.xy_mm[1])
                max_y = max(max_y, pd.xy_mm[1])
                for pli in pd.layers:
                    pad_lmask |= (1 << pli)
        bx0 = max(0, int(math.floor((min_x - eb.x0_mm) / step_mm)) - pad_cells_m)
        by0 = max(0, int(math.floor((min_y - eb.y0_mm) / step_mm)) - pad_cells_m)
        bx1 = min(eb.W - 1, int(math.ceil((max_x - eb.x0_mm) / step_mm)) + pad_cells_m)
        by1 = min(eb.H - 1, int(math.ceil((max_y - eb.y0_mm) / step_mm)) + pad_cells_m)

        shares = [float(sub[li].sum()) for li in range(L_eb)]
        tot_s = sum(shares)
        if tot_s > 1e-6:
            mean_s = 1.0 / max(1, L_eb)
            pref_m = pad_lmask
            deltas = []
            for li in range(L_eb):
                frac = shares[li] / tot_s
                if frac >= 0.15:
                    pref_m |= (1 << li)
                d_c = -0.10 * (frac - mean_s) / max(mean_s, 0.25)
                deltas.append(max(-0.08, min(0.12, d_c)))
            if pref_m == 0:
                pref_m = all_lmask
        else:
            pref_m = all_lmask
            deltas = [0.0] * L_eb

        f_info = hop_to_fasc.get(key)
        if f_info is not None:
            f_obj, l_idx = f_info
            corridors[key] = SlimeCorridor(
                key=key,
                coarse_bbox=(cy0, cx0, cy1, cx1),
                tight_bbox_cells=(bx0, by0, bx1, by1),
                preferred_layer_mask=fasc_spines[f_obj.fascicle_id].preferred_layer_mask,
                layer_costs_delta=tuple(deltas),
                flow_crop_fp16=crop_fp16,
                fascicle_id=f_obj.fascicle_id,
                lane_idx=l_idx,
                n_lanes=len(f_obj.hops),
                lane_pitch_mm=f_obj.lane_pitch_mm,
                normal_xy=f_obj.normal_xy,
            )
        else:
            se_info = se_net_pref.get(key)
            if se_info is not None:
                se_mask, se_deltas = se_info
                corridors[key] = SlimeCorridor(
                    key=key,
                    coarse_bbox=(cy0, cx0, cy1, cx1),
                    tight_bbox_cells=(bx0, by0, bx1, by1),
                    preferred_layer_mask=se_mask,
                    layer_costs_delta=se_deltas,
                    flow_crop_fp16=crop_fp16,
                )
            else:
                corridors[key] = SlimeCorridor(
                    key=key,
                    coarse_bbox=(cy0, cx0, cy1, cx1),
                    tight_bbox_cells=(bx0, by0, bx1, by1),
                    preferred_layer_mask=pref_m,
                    layer_costs_delta=tuple(deltas),
                    flow_crop_fp16=crop_fp16,
                )

    return SlimePlan(guide=guide, route_layer_map=lay_map, corridors=corridors, fascicles=fasc_spines)


def infer_board_net_currents(
    eb: ExtractedBoard,
    *,
    eligible_nets: Optional[Set[str]] = None,
    diff_pair_hops: Sequence[Any] = (),
    fascicles: Sequence[Any] = (),
) -> Dict[str, List[Tuple[str, float]]]:
    """Infer signed Kirchhoff current injections (Amps, balanced per net) for all multi-pad non-plane nets.

    - Multi-lane `fascicles` (M >= 2 pairs sharing endpoints) collapse into ONE weighted arterial
      super-commodity in `L(D)P = S`, shrinking `K` on GPU while carving a wide shared vascular sheath.
    - Standalone `diff_pair_hops` collapse each pair `(p_net, n_net)` into one ribbon commodity.
    """
    out: Dict[str, List[Tuple[str, float]]] = {}
    skip = set(eb.plane_nets.keys())
    collapsed_nets: Set[str] = set()

    min_w_mm = eb.width_um[0] / 1000.0
    clr_mm = eb.clearance_um / 1000.0

    # 1. Vascular-fascicle super-commodities (M >= 2 co-directed bus pairs)
    for fasc in fascicles:
        f_hops = [
            h for h in fasc.hops
            if (eligible_nets is None or (h.p_net in eligible_nets and h.n_net in eligible_nets))
            and h.p_net not in skip and h.n_net not in skip
            and all(pk in eb.pads for pk in (h.p_pad_a, h.n_pad_a, h.p_pad_b, h.n_pad_b))
        ]
        if len(f_hops) < 2:
            continue
        m_lanes = len(f_hops)
        h0 = f_hops[0]
        scale = (2.0 * h0.width_mm + h0.gap_mm + clr_mm) / max(0.15, min_w_mm + clr_mm)
        i_fasc = min(0.85, max(0.28, 0.14 * scale * m_lanes * 0.65))
        per_pin = i_fasc / (2.0 * m_lanes)
        entries: List[Tuple[str, float]] = []
        for h in f_hops:
            entries.extend([
                (h.p_pad_a, +per_pin),
                (h.n_pad_a, +per_pin),
                (h.p_pad_b, -per_pin),
                (h.n_pad_b, -per_pin),
            ])
            collapsed_nets.add(h.p_net)
            collapsed_nets.add(h.n_net)
        out[fasc.fascicle_id] = entries

    # 2. Standalone ribbon commodities for single-pair hops
    for hop in diff_pair_hops:
        if hop.p_net in collapsed_nets or hop.n_net in collapsed_nets:
            continue
        if eligible_nets is not None and (hop.p_net not in eligible_nets or hop.n_net not in eligible_nets):
            continue
        if hop.p_net in skip or hop.n_net in skip:
            continue
        if not all(pk in eb.pads for pk in (hop.p_pad_a, hop.n_pad_a, hop.p_pad_b, hop.n_pad_b)):
            continue
        scale = (2.0 * hop.width_mm + hop.gap_mm + clr_mm) / max(0.15, min_w_mm + clr_mm)
        i_pair = min(0.42, max(0.18, 0.14 * scale))
        out[hop.pair_id] = [
            (hop.p_pad_a, +0.5 * i_pair),
            (hop.n_pad_a, +0.5 * i_pair),
            (hop.p_pad_b, -0.5 * i_pair),
            (hop.n_pad_b, -0.5 * i_pair),
        ]
        collapsed_nets.add(hop.p_net)
        collapsed_nets.add(hop.n_net)

    for net_name, pks_all in sorted(eb.net_pads.items()):
        if eligible_nets is not None and net_name not in eligible_nets:
            continue
        if net_name in skip or net_name in collapsed_nets or is_ground_net(net_name) or net_name.startswith("unconnected-"):
            continue
        pks = [pk for pk in pks_all if pk in eb.pin_nodes]
        if len(pks) < 2:
            continue

        # Heuristic source selection: connectors/regulators/ICs first, passives last
        def src_rank(pk: str) -> Tuple[int, str]:
            ref = eb.pads[pk].ref
            if ref.startswith("J"):
                return (0, pk)
            if ref.startswith("U"):
                return (1, pk)
            if ref.startswith(("L", "Q", "SW")):
                return (2, pk)
            return (3, pk)

        pks_s = sorted(pks, key=src_rank)
        if is_power_net(net_name):
            amp = 0.50 if len(pks_s) <= 12 else 0.40
        elif is_fast_signal_net(net_name):
            amp = 0.14
        else:
            amp = 0.06

        # Weight multi-pin power sinks so big ICs draw proportionally more current than decoupling/pull-ups
        sinks = pks_s[1:]
        ws = [8.0 if eb.pads[pk].ref.startswith(("U", "J", "D")) else 1.0 for pk in sinks]
        wsum = sum(ws) or 1.0
        entries = [(pks_s[0], +amp)]
        for pk, w in zip(sinks, ws):
            entries.append((pk, -amp * (w / wsum)))
        out[net_name] = entries
    return out


# ---------------------------------------------------------------------------
# Binary PH01/PHR1 Codec for Optional Remote CUDA Physarum Worker (op=2)
# ---------------------------------------------------------------------------

# Cap K * M float elements at 16M (matching slime/cpp/slime_proto.h kMaxPhysarumElements).
MAX_PHYSARUM_ELEMENTS = 16 * 1024 * 1024


def _validate_ph_dims(
    nx: int,
    ny: int,
    n_layers: int,
    K: int,
    *,
    require_commodities: bool = True,
) -> None:
    for name, val in (("nx", nx), ("ny", ny), ("n_layers", n_layers), ("K", K)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Physarum {name} must be an int, got {val!r}")
    if nx < 2 or ny < 2:
        raise ValueError(f"Invalid Physarum grid dims nx={nx!r}, ny={ny!r} (require >= 2)")
    if nx > PHYSARUM.max_grid_dim or ny > PHYSARUM.max_grid_dim:
        raise ValueError(
            f"Physarum grid dims ({nx}x{ny}) exceed max_grid_dim={PHYSARUM.max_grid_dim}; "
            f"increase physarum_pitch_mm"
        )
    if n_layers not in (1, 2):
        raise ValueError(f"Physarum n_layers must be 1 or 2, got {n_layers!r}")
    min_k = 1 if require_commodities else 0
    if K < min_k or K > PHYSARUM.max_commodities:
        raise ValueError(
            f"Physarum commodity count K={K!r} out of range [{min_k}, {PHYSARUM.max_commodities}]"
        )
    m_cells = n_layers * ny * nx
    if K > 0 and K * m_cells > MAX_PHYSARUM_ELEMENTS:
        raise ValueError(
            f"Physarum K*M={K * m_cells:,} ({K}x{n_layers}x{ny}x{nx}) exceeds "
            f"MAX_PHYSARUM_ELEMENTS={MAX_PHYSARUM_ELEMENTS:,}; increase physarum_pitch_mm"
        )


def _coarsen_physarum_pitch(
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    pitch_mm: float,
    n_layers: int,
    K: int,
) -> Tuple[float, int, int]:
    """Scale `pitch_mm` upward cleanly until grid dims and `K * n_layers * nx * ny` fit wire/GPU bounds."""
    nx = max(6, int(math.ceil((bx1 - bx0) / pitch_mm)))
    ny = max(6, int(math.ceil((by1 - by0) / pitch_mm)))
    while (
        (K > 0 and K * n_layers * ny * nx > MAX_PHYSARUM_ELEMENTS)
        or nx > PHYSARUM.max_grid_dim
        or ny > PHYSARUM.max_grid_dim
    ):
        pitch_mm *= 1.25
        nx = max(6, int(math.ceil((bx1 - bx0) / pitch_mm)))
        ny = max(6, int(math.ceil((by1 - by0) / pitch_mm)))
    return pitch_mm, nx, ny


def _validate_ph_scalars(
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    via_len_mm: float,
) -> None:
    if isinstance(n_iters, bool) or not isinstance(n_iters, int) or n_iters < 0 or n_iters > PHYSARUM.max_iters:
        raise ValueError(f"n_iters={n_iters!r} out of range [0, {PHYSARUM.max_iters}]")
    for name, val in (("pitch_mm", pitch_mm), ("gamma", gamma), ("dt", dt), ("via_len_mm", via_len_mm)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{name} must be a finite positive number, got {val!r}")
        fv = float(val)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {val!r}")
        f32 = float(np.float32(fv))
        if not math.isfinite(f32) or f32 <= 0.0:
            raise ValueError(f"{name} overflows/underflows float32, got {val!r}")
    if float(gamma) > 4.0:
        raise ValueError(f"gamma must be in (0, 4], got {gamma!r}")
    if float(dt) > 1.0:
        raise ValueError(f"dt must be in (0, 1], got {dt!r}")


def encode_physarum_request(
    nx: int,
    ny: int,
    n_layers: int,
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    via_len_mm: float,
    valid: np.ndarray,       # uint8[L, ny, nx]
    resist: np.ndarray,      # float32[L, ny, nx] (local edge resistance multiplier)
    sources: np.ndarray,     # float32[K, L, ny, nx] (current injection per commodity)
) -> bytes:
    """Encode and validate a PH01 binary frame for the CUDA 2-layer multi-commodity Physarum solver."""
    src_arr = np.asarray(sources)
    if src_arr.ndim != 4:
        raise ValueError(f"sources must be 4D [K,L,ny,nx], got shape {src_arr.shape}")
    K = int(src_arr.shape[0])
    _validate_ph_dims(nx, ny, n_layers, K, require_commodities=True)
    _validate_ph_scalars(pitch_mm, n_iters, gamma, dt, via_len_mm)

    m_cells = n_layers * ny * nx
    expected_bytes = 40 + m_cells + m_cells * 4 + K * m_cells * 4
    if expected_bytes > MAX_WIRE_FRAME_BYTES:
        raise ValueError(
            f"PH01 frame size ({expected_bytes} bytes) exceeds MAX_WIRE_FRAME_BYTES ({MAX_WIRE_FRAME_BYTES})"
        )

    expected_grid = (n_layers, ny, nx)
    v_in = np.asarray(valid)
    r_in = np.asarray(resist)
    if v_in.shape != expected_grid:
        raise ValueError(f"valid shape {v_in.shape} != expected {expected_grid}")
    if r_in.shape != expected_grid:
        raise ValueError(f"resist shape {r_in.shape} != expected {expected_grid}")
    if src_arr.shape[1:] != expected_grid:
        raise ValueError(f"sources grid shape {src_arr.shape[1:]} != expected {expected_grid}")

    v_arr = np.ascontiguousarray(v_in, dtype=np.uint8)
    r_arr = np.ascontiguousarray(r_in, dtype="<f4")
    s_arr = np.ascontiguousarray(src_arr, dtype="<f4")
    if not np.isfinite(r_arr).all():
        raise ValueError("resist contains NaN or Inf")
    active_mask = v_arr > 0
    if active_mask.any() and not np.all(r_arr[active_mask] > 0.0):
        raise ValueError("resist must be strictly positive on all valid cells")
    if not np.isfinite(s_arr).all():
        raise ValueError("sources contains NaN or Inf")

    hdr = struct.pack(
        "<4sIIIIIffff",
        b"PH01", nx, ny, n_layers, K, n_iters,
        float(pitch_mm), float(gamma), float(dt), float(via_len_mm),
    )
    payload = hdr + v_arr.tobytes() + r_arr.tobytes() + s_arr.tobytes()
    return payload


def decode_physarum_response(data: bytes, nx: int, ny: int, n_layers: int, K: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decode PHR1 binary frame -> (total_vein[L,ny,nx], comm_flow[K,L,ny,nx], gpu_ms)."""
    _validate_ph_dims(nx, ny, n_layers, K, require_commodities=True)
    if len(data) < 12:
        raise ValueError("truncated PHR1 header")
    if len(data) > MAX_WIRE_FRAME_BYTES:
        raise ValueError(f"PHR1 frame exceeds MAX_WIRE_FRAME_BYTES ({MAX_WIRE_FRAME_BYTES})")
    magic, status, gpu_ms = struct.unpack_from("<4sIf", data, 0)
    if magic != b"PHR1":
        raise ValueError(f"bad PHR1 magic: {magic!r}")
    if status != 0:
        msg = data[12:].decode("utf-8", errors="replace")
        raise RuntimeError(f"CUDA Physarum server error: {msg}")
    n_cells = n_layers * ny * nx
    expected = 12 + (1 + K) * n_cells * 4
    if expected > MAX_WIRE_FRAME_BYTES:
        raise ValueError(f"PHR1 expected size ({expected} bytes) exceeds MAX_WIRE_FRAME_BYTES ({MAX_WIRE_FRAME_BYTES})")
    if len(data) != expected:
        raise ValueError(f"PHR1 length mismatch: got {len(data)}, expected {expected}")
    arr = np.frombuffer(data, dtype="<f4", offset=12)
    total = np.asarray(arr[:n_cells].reshape((n_layers, ny, nx)), dtype=np.float32).copy()
    flows = np.asarray(arr[n_cells:].reshape((K, n_layers, ny, nx)), dtype=np.float32).copy()
    if not (np.isfinite(total).all() and np.isfinite(flows).all()):
        raise ValueError("PHR1 response contains NaN or Inf")
    return total, flows, float(gpu_ms)


def _solve_physarum_scipy(
    nx: int,
    ny: int,
    n_layers: int,
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    via_len_mm: float,
    valid: np.ndarray,
    resist: np.ndarray,
    sources: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Exact local SciPy sparse LU 2-layer multi-commodity Physarum solver."""
    layer_size = ny * nx
    cell_to_node = np.full(n_layers * layer_size, -1, dtype=np.int32)
    active_cells = np.nonzero(valid.ravel())[0]
    n_nodes = len(active_cells)
    K = sources.shape[0]
    if n_nodes < 4 or K == 0:
        return (
            np.zeros((n_layers, ny, nx), dtype=np.float32),
            np.zeros((K, n_layers, ny, nx), dtype=np.float32),
            n_nodes,
        )
    cell_to_node[active_cells] = np.arange(n_nodes, dtype=np.int32)

    u_l, v_l, len_l, cap_l = [], [], [], []
    diag_penalty = PHYSARUM.diag_len_factor / math.sqrt(2.0)

    def add_edges(lay: int, dx: int, dy: int, bl: float, dp: float):
        y_s = slice(max(0, -dy), ny - max(0, dy))
        x_s = slice(max(0, -dx), nx - max(0, dx))
        y_d = slice(max(0, dy), ny - max(0, -dy))
        x_d = slice(max(0, dx), nx - max(0, -dx))
        m = (valid[lay, y_s, x_s] > 0) & (valid[lay, y_d, x_d] > 0)
        ys_i, xs_i = np.nonzero(m)
        if len(xs_i) == 0:
            return
        sy_i, sx_i = ys_i + max(0, -dy), xs_i + max(0, -dx)
        dy_i, dx_i = ys_i + max(0, dy), xs_i + max(0, dx)
        n1 = cell_to_node[lay * layer_size + sy_i * nx + sx_i]
        n2 = cell_to_node[lay * layer_size + dy_i * nx + dx_i]
        pen = 0.5 * (resist[lay, sy_i, sx_i] + resist[lay, dy_i, dx_i])
        u_l.append(n1)
        v_l.append(n2)
        len_l.append(bl * dp * pen)
        cap_l.append(np.full(len(n1), PHYSARUM.edge_cap, dtype=np.float64))

    for lay in range(n_layers):
        add_edges(lay, 1, 0, pitch_mm, 1.0)
        add_edges(lay, 0, 1, pitch_mm, 1.0)
        add_edges(lay, 1, 1, pitch_mm * math.sqrt(2.0), diag_penalty)
        add_edges(lay, 1, -1, pitch_mm * math.sqrt(2.0), diag_penalty)

    if n_layers >= 2:
        # Keep PH01 SciPy via-gating aligned with CUDA physarum_cuda.cu (gates layer 0).
        # PH02 (L-layer) gates both outer faces (l_lo == 0 and l_hi == nl - 1).
        both = (valid[0] > 0) & (valid[1] > 0) & (resist[0] < PHYSARUM.via_resist_gate)
        ys_i, xs_i = np.nonzero(both)
        if len(xs_i):
            c0 = ys_i * nx + xs_i
            u_l.append(cell_to_node[c0])
            v_l.append(cell_to_node[layer_size + c0])
            len_l.append(np.full(len(c0), via_len_mm, dtype=np.float64))
            cap_l.append(np.full(len(c0), PHYSARUM.via_cap, dtype=np.float64))

    if not u_l:
        return (
            np.zeros((n_layers, ny, nx), dtype=np.float32),
            np.zeros((K, n_layers, ny, nx), dtype=np.float32),
            n_nodes,
        )

    eu = np.concatenate(u_l)
    ev = np.concatenate(v_l)
    elen = np.concatenate(len_l)
    ecap = np.concatenate(cap_l)

    S = sources.reshape((K, n_layers * layer_size))[:, active_cells].T.astype(np.float64, copy=True)
    for k_i in range(K):
        nz = np.nonzero(S[:, k_i])[0]
        if len(nz) >= 2:
            S[nz[-1], k_i] -= S[:, k_i].sum()

    D = np.ones(len(eu), dtype=np.float64)
    # Pin EVERY active node by pin_eps (matching CUDA kPinEps) so disconnected islands never crash splu!
    pin_diag = np.full(n_nodes, PHYSARUM.pin_eps, dtype=np.float64)
    rows_sp = np.concatenate([eu, ev, np.arange(n_nodes)])
    cols_sp = np.concatenate([ev, eu, np.arange(n_nodes)])
    Q_comm = np.zeros((len(eu), K), dtype=np.float64)

    for _ in range(n_iters):
        w = D / elen
        deg = np.bincount(eu, weights=w, minlength=n_nodes) + np.bincount(ev, weights=w, minlength=n_nodes) + pin_diag
        L_mat = sp.csc_matrix((np.concatenate([-w, -w, deg]), (rows_sp, cols_sp)), shape=(n_nodes, n_nodes))
        P = spla.splu(
            L_mat,
            permc_spec="MMD_AT_PLUS_A",
            options={"SymmetricMode": True, "DiagPivotThresh": 0.0},
        ).solve(S)
        Q_comm = w[:, None] * (P[eu, :] - P[ev, :])
        Q_mag = np.sqrt(np.sum(Q_comm * Q_comm, axis=1))
        ratio = Q_mag / ecap
        f_q = (Q_mag ** gamma) / (1.0 + PHYSARUM.saturation_k * (ratio ** gamma))
        D = np.clip((1.0 - dt) * D + dt * f_q, PHYSARUM.conductance_min, PHYSARUM.conductance_max)

    # Aggregate total flux in Q-space (matching per-net flows_norm) so total_vein - net_flow[k] compares apples to apples
    q_tot_edge = np.sqrt(np.sum(Q_comm * Q_comm, axis=1)) if len(eu) > 0 else np.zeros(0, dtype=np.float64)
    nv = np.zeros(n_nodes, dtype=np.float64)
    if len(eu) > 0:
        np.add.at(nv, eu, 0.5 * q_tot_edge)
        np.add.at(nv, ev, 0.5 * q_tot_edge)
    tot_g = np.zeros(n_layers * layer_size, dtype=np.float64)
    tot_g[active_cells] = nv
    tot_2l = tot_g.reshape((n_layers, ny, nx))
    vmax_all = float(np.percentile(tot_2l[tot_2l > 0], PHYSARUM.norm_pct_total)) if np.any(tot_2l > 0) else 1.0
    total_norm = np.clip(tot_2l / max(vmax_all, 1e-6), 0.0, 1.0).astype(np.float32)

    flows_norm = np.zeros((K, n_layers, ny, nx), dtype=np.float32)
    for k_i in range(K):
        nf = np.zeros(n_nodes, dtype=np.float64)
        qk = np.abs(Q_comm[:, k_i])
        np.add.at(nf, eu, 0.5 * qk)
        np.add.at(nf, ev, 0.5 * qk)
        fg = np.zeros(n_layers * layer_size, dtype=np.float64)
        fg[active_cells] = nf
        f2 = fg.reshape((n_layers, ny, nx))
        fmax = float(np.percentile(f2[f2 > 0], PHYSARUM.norm_pct_net)) if np.any(f2 > 0) else 1.0
        flows_norm[k_i] = np.clip(f2 / max(fmax, 1e-6), 0.0, 1.0).astype(np.float32)
    return total_norm, flows_norm, n_nodes


def _apply_organ_capsule_resist(
    resist: np.ndarray,
    bx0: float,
    by0: float,
    pitch_mm: float,
    nx: int,
    ny: int,
    n_layers: int,
    fp_capsules: Sequence[Tuple[str, bool, sh.Geometry]],
    layer_roles: Optional[Sequence[int]] = None,
) -> None:
    """Biomimetic organ-capsule impedance: graded all-layer signed-distance ramp inside IC/BGA pad hulls.

    - Mounting outer face rises to `1.0 + 3.2 * ramp` toward package center (up to 4.2x).
    - Inner signal layers & opposite face rise to `1.0 + 1.8 * ramp` (up to 2.8x) instead of 1.0x!
    Physics payoff: interior pins exit radially to the nearest perimeter rim while through-transit
    arteries wrap cleanly around the package outside instead of tunneling under the die.
    """
    if not fp_capsules:
        return
    xs = bx0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch_mm
    ys = by0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch_mm

    for _ref, is_back, hull in fp_capsules:
        if hull is None or hull.is_empty or hull.area < 4.0:
            continue
        gx0, gy0, gx1, gy1 = hull.bounds
        ix0 = max(0, int(math.floor((gx0 - bx0) / pitch_mm)))
        iy0 = max(0, int(math.floor((gy0 - by0) / pitch_mm)))
        ix1 = min(nx, int(math.ceil((gx1 - bx0) / pitch_mm)) + 1)
        iy1 = min(ny, int(math.ceil((gy1 - by0) / pitch_mm)) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        sub_x = xs[ix0:ix1]
        sub_y = ys[iy0:iy1]
        gx_m, gy_m = np.meshgrid(sub_x, sub_y)
        pts = sh.points(gx_m.ravel(), gy_m.ravel())
        inside = sh.contains(hull, pts).reshape(iy1 - iy0, ix1 - ix0)
        if not np.any(inside):
            continue
        # Smooth interior depth ramp (0 at perimeter rim -> 1 at >= 2.2 mm inside the hull)
        bnd = hull.boundary
        dists = np.zeros_like(gx_m, dtype=np.float32)
        in_idx = np.flatnonzero(inside)
        if in_idx.size > 0:
            d_vals = sh.distance(pts[in_idx], bnd)
            dists.ravel()[in_idx] = np.clip(d_vals / 2.2, 0.15, 1.0).astype(np.float32)

        mount_li = (n_layers - 1) if (is_back and n_layers > 1) else 0
        for li in range(n_layers):
            if layer_roles is not None and layer_roles[li] == LAYER_PLANE_DEDICATED:
                continue
            gain = 3.2 if li == mount_li else 1.8
            r_add = np.where(inside, 1.0 + gain * dists, 1.0).astype(np.float32)
            resist[li, iy0:iy1, ix0:ix1] = np.maximum(resist[li, iy0:iy1, ix0:ix1], r_add)


def _mark_geom_bbox(
    mask: np.ndarray,
    geom: sh.Geometry,
    bx0: float,
    by0: float,
    pitch_mm: float,
    nx: int,
    ny: int,
) -> None:
    if geom is None or geom.is_empty:
        return
    gx0, gy0, gx1, gy1 = geom.bounds
    ix0 = max(0, int(math.floor((gx0 - bx0) / pitch_mm)))
    iy0 = max(0, int(math.floor((gy0 - by0) / pitch_mm)))
    ix1 = min(nx, int(math.ceil((gx1 - bx0) / pitch_mm)) + 1)
    iy1 = min(ny, int(math.ceil((gy1 - by0) / pitch_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs_sub = bx0 + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * pitch_mm
    ys_sub = by0 + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * pitch_mm
    gx_s, gy_s = np.meshgrid(xs_sub, ys_sub, indexing="xy")
    mask[iy0:iy1, ix0:ix1] |= sh.intersects_xy(geom, gx_s, gy_s)


def _reconstruct_q_total_vein(flows: np.ndarray, weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """Reconstruct current-weighted Q-space L2 total vein from per-commodity Q-flows (CUDA/SciPy parity)."""
    if flows.size == 0:
        return np.zeros(flows.shape[1:], dtype=np.float32)
    f32 = flows.astype(np.float32, copy=False)
    if weights is not None and len(weights) == f32.shape[0]:
        w = np.asarray(weights, dtype=np.float32).reshape(-1, 1, 1, 1)
        q_l2 = np.sqrt(np.sum((f32 * w) ** 2, axis=0))
    else:
        q_l2 = np.sqrt(np.sum(f32 ** 2, axis=0))
    pos = q_l2[q_l2 > 0]
    vmax = float(np.percentile(pos, PHYSARUM.norm_pct_total)) if pos.size > 0 else 1.0
    return np.clip(q_l2 / max(vmax, 1e-6), 0.0, 1.0).astype(np.float32)


def _alias_ribbon_flows(
    net_flow: Dict[str, np.ndarray],
    diff_pair_hops: Sequence[Any],
    fascicles: Sequence[Any] = (),
) -> Dict[str, np.ndarray]:
    """Alias each fascicle/diff-pair's `(pair_id, p_net, n_net)` onto its shared arterial flow array."""
    for fasc in fascicles:
        f_arr = net_flow.get(fasc.fascicle_id)
        if f_arr is not None:
            for hop in fasc.hops:
                net_flow.setdefault(hop.pair_id, f_arr)
                net_flow.setdefault(hop.p_net, f_arr)
                net_flow.setdefault(hop.n_net, f_arr)
    for hop in diff_pair_hops:
        arr = net_flow.get(hop.pair_id)
        if arr is not None:
            net_flow.setdefault(hop.p_net, arr)
            net_flow.setdefault(hop.n_net, arr)
    return net_flow


def solve_physarum_2layer(
    eb: ExtractedBoard,
    *,
    net_currents: Optional[Dict[str, List[Tuple[str, float]]]] = None,
    rule_keepouts: Sequence[sh.Geometry] = (),
    fp_bodies: Sequence[sh.Geometry] = (),
    fp_bodies_back: Sequence[sh.Geometry] = (),
    pitch_mm: float = DEFAULT_PHYSARUM_PITCH_MM,
    n_iters: int = DEFAULT_PHYSARUM_ITERS,
    gamma: float = DEFAULT_PHYSARUM_GAMMA,
    dt: float = 0.45,
    via_len_mm: float = DEFAULT_VIA_MM,
    remote_url: Optional[str] = None,
    eligible_nets: Optional[Set[str]] = None,
    diff_pair_hops: Sequence[Any] = (),
    fascicles: Sequence[Any] = (),
) -> PhysarumGuide:
    """Solve 2-layer multi-commodity Physarum global corridors for a KiCad board.

    Uses a remote CUDA `slime_server` worker (`SLIME_SOLVER_REMOTE=host:port`, SLT1 op=2)
    when configured and reachable, falling back transparently to local SciPy sparse LU
    with explicit logging and `fallback_reason` populated.
    """
    t0 = time.perf_counter()
    _validate_ph_scalars(pitch_mm, n_iters, gamma, dt, via_len_mm)
    currents = (
        net_currents
        if net_currents is not None
        else infer_board_net_currents(eb, eligible_nets=eligible_nets, diff_pair_hops=diff_pair_hops, fascicles=fascicles)
    )
    net_names = sorted(k for k, v in currents.items() if len(v) >= 2)
    K = len(net_names)
    bx0, by0, bx1, by1 = eb.board_poly.bounds
    n_layers = 2
    pitch_mm, nx, ny = _coarsen_physarum_pitch(bx0, by0, bx1, by1, pitch_mm, n_layers, K)
    _validate_ph_dims(nx, ny, n_layers, K, require_commodities=False)
    xs = bx0 + (np.arange(nx) + 0.5) * pitch_mm
    ys = by0 + (np.arange(ny) + 0.5) * pitch_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")

    inset_poly = eb.board_poly.buffer(-0.20)
    if inset_poly.is_empty:
        inset_poly = eb.board_poly
    interior = sh.contains_xy(inset_poly, gx, gy)
    keep_mask = np.zeros((ny, nx), dtype=bool)
    for kg in rule_keepouts:
        _mark_geom_bbox(keep_mask, kg, bx0, by0, pitch_mm, nx, ny)
    for hg in eb.holes:
        if hg is not None and not hg.is_empty:
            _mark_geom_bbox(keep_mask, hg.buffer(0.18), bx0, by0, pitch_mm, nx, ny)

    front_body = np.zeros((ny, nx), dtype=bool)
    for bg in fp_bodies:
        _mark_geom_bbox(front_body, bg, bx0, by0, pitch_mm, nx, ny)
    back_body = np.zeros((ny, nx), dtype=bool)
    for bg in fp_bodies_back:
        _mark_geom_bbox(back_body, bg, bx0, by0, pitch_mm, nx, ny)

    valid = np.zeros((n_layers, ny, nx), dtype=np.uint8)
    valid[0] = (interior & (~keep_mask)).astype(np.uint8)
    valid[1] = (interior & (~keep_mask)).astype(np.uint8)

    sources = np.zeros((K, n_layers, ny, nx), dtype=np.float32)
    for k_i, nn in enumerate(net_names):
        for pk, cur in currents[nn]:
            pad = eb.pads[pk]
            px, py = pad.xy_mm
            ix = int(np.clip(round((px - bx0) / pitch_mm - 0.5), 0, nx - 1))
            iy = int(np.clip(round((py - by0) / pitch_mm - 0.5), 0, ny - 1))
            lay = 0 if (0 in pad.layers or not pad.layers) else 1
            valid[lay, iy, ix] = 1
            if lay == 0 or 0 in pad.layers or not pad.layers:
                front_body[iy, ix] = False
            if lay == 1 or 1 in pad.layers:
                back_body[iy, ix] = False
            sources[k_i, lay, iy, ix] += float(cur)
        s_sum = float(sources[k_i].sum())
        if abs(s_sum) > 1e-7:
            nz = np.argwhere(sources[k_i] != 0)
            if len(nz) >= 2:
                l0, y0, x0 = nz[-1]
                sources[k_i, l0, y0, x0] -= s_sum
            elif len(nz) == 1:
                l0, y0, x0 = nz[0]
                sources[k_i, l0, y0, x0] = 0.0

    resist = np.ones((n_layers, ny, nx), dtype=np.float32)
    resist[0] = np.where(front_body, 3.2, 1.0).astype(np.float32)
    resist[1] = np.where(back_body, 3.2, 1.28).astype(np.float32)
    cap_resist = np.ones((n_layers, ny, nx), dtype=np.float32)
    _apply_organ_capsule_resist(
        cap_resist, bx0, by0, pitch_mm, nx, ny, n_layers,
        getattr(eb, "fp_capsules", ()),
    )
    resist = np.maximum(resist, cap_resist)

    n_nodes = int(valid.sum())
    url = resolve_remote_url(remote_url)
    fallback_reason: Optional[str] = None

    if K > 0 and url and url.lower() not in ("off", "0"):
        try:
            req = encode_physarum_request(
                nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources,
            )
            with RemoteSolverClient(url, connect_timeout=0.35, timeout=30.0) as client:
                raw = client.physarum_binary(req)
            total_2l, flows_2l, _gpu_ms = decode_physarum_response(raw, nx, ny, n_layers, K)
            if K > 0:
                w_cur = [max(0.02, sum(v for _, v in currents[nn] if v > 0)) for nn in net_names]
                total_2l = _reconstruct_q_total_vein(flows_2l, w_cur)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return PhysarumGuide(
                x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
                total_vein=total_2l,
                net_flow=_alias_ribbon_flows({nn: flows_2l[i] for i, nn in enumerate(net_names)}, diff_pair_hops, fascicles),
                runtime_ms=elapsed_ms, n_nodes=n_nodes, backend="cuda",
                fallback_reason=None,
                capsule_resist=cap_resist,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
            log.warning("Remote CUDA Physarum (%s) failed, falling back to SciPy: %s", url, fallback_reason)

    total_2l, flows_2l, n_nodes = _solve_physarum_scipy(
        nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PhysarumGuide(
        x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
        total_vein=total_2l,
        net_flow=_alias_ribbon_flows({nn: flows_2l[i] for i, nn in enumerate(net_names)}, diff_pair_hops, fascicles),
        runtime_ms=elapsed_ms, n_nodes=n_nodes, backend="scipy",
        fallback_reason=fallback_reason,
        capsule_resist=cap_resist,
    )


def solve_physarum_for_board_spec(
    spec,
    poses: Mapping[str, object],
    *,
    pitch_mm: float = 0.85,
    n_iters: int = 14,
    gamma: float = 1.24,
    dt: float = 0.45,
    via_len_mm: float = 2.8,
    remote_url: Optional[str] = None,
) -> Tuple[PhysarumGuide, Dict[str, float]]:
    """Run 2-layer multi-commodity Physarum directly on a placed BoardSpec (no pcbnew needed).

    Returns `(PhysarumGuide, foreign_congestion_by_part)` for placement-routing feedback.
    """
    from slime.model import NM, part_court_at, part_pad_xy_at

    t0 = time.perf_counter()
    xmin_nm, ymin_nm, xmax_nm, ymax_nm = spec.edge_poly.bounds
    bx0 = xmin_nm / NM - 1.5
    by0 = ymin_nm / NM - 1.5
    bx1 = xmax_nm / NM + 1.5
    by1 = ymax_nm / NM + 1.5
    nx = max(12, math.ceil((bx1 - bx0) / pitch_mm))
    ny = max(12, math.ceil((by1 - by0) / pitch_mm))
    n_layers = 2

    xs = bx0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch_mm
    ys = by0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch_mm
    gx_nm, gy_nm = np.meshgrid(xs * NM, ys * NM)

    edge_inner = spec.edge_poly.buffer(-0.20 * NM)
    if edge_inner.is_empty:
        edge_inner = spec.edge_poly
    valid_2d = sh.intersects_xy(edge_inner, gx_nm, gy_nm)
    for obs in spec.obstacles:
        if obs.kind in ("rule", "drill"):
            g = obs.poly.buffer(0.18 * NM) if obs.kind == "drill" else obs.poly
            valid_2d &= ~sh.intersects_xy(g, gx_nm, gy_nm)
    valid = np.broadcast_to(valid_2d[None, :, :], (n_layers, ny, nx)).copy()

    resist = np.ones((n_layers, ny, nx), dtype=np.float32)
    resist[1] = 1.28
    for ref, part in spec.parts.items():
        if ref.startswith("OPP_") or ref not in poses or len(part.pads) < 6 or ref.startswith("J"):
            continue
        court = part_court_at(part, poses[ref])
        if not court.is_empty:
            lay = 1 if part.face == "B" else 0
            bmask = sh.intersects_xy(court, gx_nm, gy_nm)
            resist[lay, bmask] = np.maximum(resist[lay, bmask], 3.2)

    pad_xy_mm: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for ref, part in spec.parts.items():
        if ref not in poses:
            continue
        for pd in part.pads:
            px_nm, py_nm = part_pad_xy_at(part, pd, poses[ref])
            pad_xy_mm[(ref, pd.num)] = (px_nm / NM, py_nm / NM)

    net_names: List[str] = []
    src_list: List[np.ndarray] = []
    for net in spec.nets:
        if net.name == "GND" or len(net.pins) < 2:
            continue
        pts = [(r, pnum, pad_xy_mm[(r, pnum)]) for r, pnum in net.pins if (r, pnum) in pad_xy_mm]
        if len(pts) < 2:
            continue
        amp = 0.50 if net.tier == 1 else (0.14 if net.tier == 2 else 0.06)
        src_idx = min(range(len(pts)), key=lambda i: (0 if pts[i][0].startswith("J") else (1 if pts[i][0].startswith("U") else 2), pts[i][0]))
        s_grid = np.zeros((n_layers, ny, nx), dtype=np.float32)
        s_pts = [pts[i] for i in range(len(pts)) if i != src_idx]
        weights = [8.0 if p[0].startswith(("U", "J", "D")) else 1.0 for p in s_pts]
        wsum = sum(weights) or 1.0

        def _cell(xy: Tuple[float, float]) -> Tuple[int, int]:
            ix = max(0, min(nx - 1, int((xy[0] - bx0) / pitch_mm)))
            iy = max(0, min(ny - 1, int((xy[1] - by0) / pitch_mm)))
            if not valid_2d[iy, ix]:
                best_d = 1e18
                bi, bj = ix, iy
                for dj in range(-2, 3):
                    for di in range(-2, 3):
                        jj, ii = iy + dj, ix + di
                        if 0 <= jj < ny and 0 <= ii < nx and valid_2d[jj, ii]:
                            d = dj * dj + di * di
                            if d < best_d:
                                best_d, bi, bj = d, ii, jj
                return bi, bj
            return ix, iy

        sx, sy = _cell(pts[src_idx][2])
        src_lay = 1 if spec.parts[pts[src_idx][0]].face == "B" else 0
        s_grid[src_lay, sy, sx] += amp
        for (r, _pn, xy), w_i in zip(s_pts, weights):
            tx, ty = _cell(xy)
            t_lay = 1 if spec.parts[r].face == "B" else 0
            s_grid[t_lay, ty, tx] -= amp * (w_i / wsum)
        if np.count_nonzero(s_grid) < 2:
            continue
        net_names.append(net.name)
        src_list.append(s_grid)

    K = len(src_list)
    if K == 0:
        guide = PhysarumGuide(
            x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
            total_vein=np.zeros((n_layers, ny, nx), dtype=np.float32),
            net_flow={}, runtime_ms=(time.perf_counter() - t0) * 1000.0, n_nodes=int(valid.sum()), backend="empty",
        )
        return guide, {}

    sources = np.stack(src_list, axis=0)
    n_nodes = int(valid.sum())
    url = resolve_remote_url(remote_url)
    total_2l, flows_2l, backend = None, None, "scipy"
    if url and url.lower() not in ("off", "0"):
        try:
            req = encode_physarum_request(nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources)
            with RemoteSolverClient(url, connect_timeout=0.35, timeout=30.0) as client:
                raw = client.physarum_binary(req)
            total_2l, flows_2l, _ = decode_physarum_response(raw, nx, ny, n_layers, K)
            backend = "cuda"
        except Exception:
            total_2l = None
    if total_2l is None or flows_2l is None:
        total_2l, flows_2l, n_nodes = _solve_physarum_scipy(
            nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources
        )

    guide = PhysarumGuide(
        x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
        total_vein=total_2l,
        net_flow={nn: flows_2l[i] for i, nn in enumerate(net_names)},
        runtime_ms=(time.perf_counter() - t0) * 1000.0, n_nodes=n_nodes, backend=backend,
    )

    part_nets: Dict[str, Set[str]] = {}
    for net in spec.nets:
        for r, _pn in net.pins:
            part_nets.setdefault(r, set()).add(net.name)

    congestion_by_part: Dict[str, float] = {}
    vein_2d = total_2l.sum(axis=0)
    for ref, part in spec.parts.items():
        if part.fixed or ref.startswith("OPP_") or ref not in poses:
            continue
        halo = part_court_at(part, poses[ref]).buffer(0.5 * NM)
        mask = sh.intersects_xy(halo, gx_nm, gy_nm)
        if not np.any(mask):
            congestion_by_part[ref] = 0.0
            continue
        own_2d = np.zeros_like(vein_2d)
        for nn in part_nets.get(ref, ()):
            if nn in guide.net_flow:
                own_2d += guide.net_flow[nn].sum(axis=0)
        foreign = np.maximum(0.0, vein_2d - own_2d)
        congestion_by_part[ref] = float(np.mean(foreign[mask]))

    return guide, congestion_by_part


# ---------------------------------------------------------------------------
# Binary PH02/PHR2 Codec & L-Layer Star-Node Multi-Commodity Physarum Solver
# ---------------------------------------------------------------------------

def _validate_ph2_dims(
    nx: int,
    ny: int,
    n_layers: int,
    K: int,
    n_via_types: int,
    *,
    require_commodities: bool = True,
) -> None:
    for name, val in (
        ("nx", nx),
        ("ny", ny),
        ("n_layers", n_layers),
        ("K", K),
        ("n_via_types", n_via_types),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Physarum PH02 {name} must be an int, got {val!r}")
    if nx < 2 or ny < 2:
        raise ValueError(f"Invalid Physarum PH02 grid dims nx={nx!r}, ny={ny!r} (require >= 2)")
    if nx > PHYSARUM.max_grid_dim or ny > PHYSARUM.max_grid_dim:
        raise ValueError(
            f"Physarum PH02 grid dims ({nx}x{ny}) exceed max_grid_dim={PHYSARUM.max_grid_dim}"
        )
    if n_layers < 1 or n_layers > PHYSARUM.max_layers:
        raise ValueError(
            f"Physarum PH02 n_layers={n_layers!r} out of range [1, {PHYSARUM.max_layers}]"
        )
    if n_via_types < 0 or n_via_types > PHYSARUM.max_via_types:
        raise ValueError(
            f"Physarum PH02 n_via_types={n_via_types!r} out of range [0, {PHYSARUM.max_via_types}]"
        )
    min_k = 1 if require_commodities else 0
    if K < min_k or K > PHYSARUM.max_commodities:
        raise ValueError(
            f"Physarum PH02 commodity count K={K!r} out of range [{min_k}, {PHYSARUM.max_commodities}]"
        )
    m_cells = n_layers * ny * nx
    if K > 0 and K * m_cells > MAX_PHYSARUM_ELEMENTS:
        raise ValueError(
            f"Physarum PH02 K*M={K * m_cells:,} ({K}x{n_layers}x{ny}x{nx}) exceeds "
            f"MAX_PHYSARUM_ELEMENTS={MAX_PHYSARUM_ELEMENTS:,}"
        )


def _validate_positive_f32(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {val!r}")
    f32 = float(np.float32(fv))
    if not math.isfinite(f32) or f32 <= 0.0:
        raise ValueError(f"{name} overflows/underflows float32, got {val!r}")
    return fv


def _validate_ph2_specs(
    layers: Sequence[LayerSpec],
    via_types: Sequence[ViaTypeSpec],
    n_layers: int,
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    plane_cut_alpha: float,
) -> None:
    if len(layers) != n_layers:
        raise ValueError(f"layers length ({len(layers)}) != n_layers ({n_layers})")
    if isinstance(n_iters, bool) or not isinstance(n_iters, int) or n_iters < 0 or n_iters > PHYSARUM.max_iters:
        raise ValueError(f"n_iters={n_iters!r} out of range [0, {PHYSARUM.max_iters}]")
    _validate_positive_f32(pitch_mm, "pitch_mm")
    g = _validate_positive_f32(gamma, "gamma")
    if g > 4.0:
        raise ValueError(f"gamma must be in (0, 4], got {gamma!r}")
    d = _validate_positive_f32(dt, "dt")
    if d > 1.0:
        raise ValueError(f"dt must be in (0, 1], got {dt!r}")
    if isinstance(plane_cut_alpha, bool) or not isinstance(plane_cut_alpha, (int, float)):
        raise ValueError(f"plane_cut_alpha must be a finite number in [0, 10], got {plane_cut_alpha!r}")
    pca = float(plane_cut_alpha)
    if not math.isfinite(pca) or pca < 0.0 or pca > 10.0:
        raise ValueError(f"plane_cut_alpha must be in [0, 10], got {plane_cut_alpha!r}")

    for i, ls in enumerate(layers):
        if isinstance(ls.role, bool) or not isinstance(ls.role, int) or ls.role < 0 or ls.role > LAYER_PLANE_MIXED:
            raise ValueError(f"layers[{i}].role={ls.role!r} out of range [0, {LAYER_PLANE_MIXED}]")
        _validate_positive_f32(ls.cost_x, f"layers[{i}].cost_x")
        _validate_positive_f32(ls.cost_y, f"layers[{i}].cost_y")
        _validate_positive_f32(ls.cost_diag, f"layers[{i}].cost_diag")
        _validate_positive_f32(ls.base_cost, f"layers[{i}].base_cost")
        _validate_positive_f32(ls.cap_edge, f"layers[{i}].cap_edge")

    for i, vt in enumerate(via_types):
        if isinstance(vt.kind, bool) or not isinstance(vt.kind, int) or vt.kind < 0 or vt.kind > VIA_KIND_MICROVIA:
            raise ValueError(f"via_types[{i}].kind={vt.kind!r} out of range [0, {VIA_KIND_MICROVIA}]")
        if (
            isinstance(vt.l_lo, bool) or not isinstance(vt.l_lo, int)
            or isinstance(vt.l_hi, bool) or not isinstance(vt.l_hi, int)
            or vt.l_lo < 0 or vt.l_hi >= n_layers or vt.l_lo >= vt.l_hi
        ):
            raise ValueError(
                f"via_types[{i}] invalid span ({vt.l_lo}, {vt.l_hi}) for n_layers={n_layers}"
            )
        _validate_positive_f32(vt.via_len_mm, f"via_types[{i}].via_len_mm")
        _validate_positive_f32(vt.cap, f"via_types[{i}].cap")
        _validate_positive_f32(vt.cost_mul, f"via_types[{i}].cost_mul")


def encode_physarum_v2_request(
    nx: int,
    ny: int,
    layers: Sequence[LayerSpec],
    via_types: Sequence[ViaTypeSpec],
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    valid: np.ndarray,       # uint8[nl, ny, nx]
    resist: np.ndarray,      # float32[nl, ny, nx]
    sources: np.ndarray,     # float32[K, nl, ny, nx]
    *,
    plane_cut_alpha: float = PHYSARUM.plane_cut_alpha,
    fp16_bbox: bool = False,
) -> bytes:
    """Encode and validate a 4-byte aligned PH02 binary frame for L-layer multi-commodity Physarum."""
    src_arr = np.asarray(sources)
    if src_arr.ndim != 4:
        raise ValueError(f"sources must be 4D [K,nl,ny,nx], got shape {src_arr.shape}")
    K = int(src_arr.shape[0])
    n_layers = len(layers)
    n_via_types = len(via_types)
    _validate_ph2_dims(nx, ny, n_layers, K, n_via_types, require_commodities=True)
    _validate_ph2_specs(layers, via_types, n_layers, pitch_mm, n_iters, gamma, dt, plane_cut_alpha)

    m_cells = n_layers * ny * nx
    valid_padded = (m_cells + 3) & ~3
    expected_bytes = (
        48
        + n_layers * 24
        + n_via_types * 28
        + valid_padded
        + m_cells * 4
        + K * m_cells * 4
    )
    if expected_bytes > MAX_WIRE_FRAME_BYTES:
        raise ValueError(
            f"PH02 frame size ({expected_bytes} bytes) exceeds MAX_WIRE_FRAME_BYTES ({MAX_WIRE_FRAME_BYTES})"
        )

    expected_grid = (n_layers, ny, nx)
    v_in = np.asarray(valid)
    r_in = np.asarray(resist)
    if v_in.shape != expected_grid:
        raise ValueError(f"valid shape {v_in.shape} != expected {expected_grid}")
    if r_in.shape != expected_grid:
        raise ValueError(f"resist shape {r_in.shape} != expected {expected_grid}")
    if src_arr.shape[1:] != expected_grid:
        raise ValueError(f"sources grid shape {src_arr.shape[1:]} != expected {expected_grid}")

    v_arr = np.ascontiguousarray(v_in, dtype=np.uint8)
    r_arr = np.ascontiguousarray(r_in, dtype="<f4")
    s_arr = np.ascontiguousarray(src_arr, dtype="<f4")
    if not np.isfinite(r_arr).all():
        raise ValueError("resist contains NaN or Inf")
    active_mask = v_arr > 0
    for li, ls in enumerate(layers):
        if ls.role == LAYER_PLANE_DEDICATED:
            active_mask[li] = False
    if active_mask.any() and not np.all(r_arr[active_mask] > 0.0):
        raise ValueError("resist must be strictly positive on all valid non-dedicated cells")
    if not np.isfinite(s_arr).all():
        raise ValueError("sources contains NaN or Inf")

    flags = PH02_FLAG_FP16_BBOX if fp16_bbox else 0
    parts: List[bytes] = [
        struct.pack(
            "<4sIIIIIIIffff",
            b"PH02",
            nx,
            ny,
            n_layers,
            K,
            n_iters,
            n_via_types,
            flags,
            float(pitch_mm),
            float(gamma),
            float(dt),
            float(plane_cut_alpha),
        )
    ]
    for ls in layers:
        parts.append(
            struct.pack(
                "<Ifffff",
                int(ls.role),
                float(ls.cost_x),
                float(ls.cost_y),
                float(ls.cost_diag),
                float(ls.base_cost),
                float(ls.cap_edge),
            )
        )
    for vt in via_types:
        parts.append(
            struct.pack(
                "<IIIIfff",
                int(vt.kind),
                int(vt.l_lo),
                int(vt.l_hi),
                int(vt.effective_allow_mask(n_layers)),
                float(vt.via_len_mm),
                float(vt.cap),
                float(vt.cost_mul),
            )
        )
    pad_len = valid_padded - m_cells
    parts.append(v_arr.tobytes())
    if pad_len:
        parts.append(b"\x00" * pad_len)
    parts.append(r_arr.tobytes())
    parts.append(s_arr.tobytes())
    return b"".join(parts)


def encode_physarum_v2_response(
    total_vein: np.ndarray,  # float32[nl, ny, nx]
    comm_flow: np.ndarray,   # float32[K, nl, ny, nx]
    gpu_ms: float = 0.0,
    *,
    fp16_bbox: bool = False,
    bbox_eps: float = PHYSARUM.fp16_bbox_eps,
) -> bytes:
    """Encode a PHR2 binary response (dense float32 or fp16 bbox-cropped per-net flows)."""
    tot = np.ascontiguousarray(total_vein, dtype="<f4")
    flw = np.ascontiguousarray(comm_flow, dtype="<f4")
    if tot.ndim != 3 or flw.ndim != 4 or flw.shape[1:] != tot.shape:
        raise ValueError(f"Mismatched shapes total_vein={tot.shape}, comm_flow={flw.shape}")
    K, nl, ny, nx = flw.shape
    _validate_ph2_dims(nx, ny, nl, K, 0, require_commodities=True)
    if not (np.isfinite(tot).all() and np.isfinite(flw).all()):
        raise ValueError("PHR2 payload contains NaN or Inf")

    flags = PH02_FLAG_FP16_BBOX if fp16_bbox else 0
    hdr = struct.pack("<4sIfI", b"PHR2", 0, float(gpu_ms), flags)
    if not fp16_bbox:
        payload = hdr + tot.tobytes() + flw.tobytes()
        if len(payload) > MAX_WIRE_FRAME_BYTES:
            raise ValueError(f"PHR2 dense response ({len(payload)} bytes) exceeds MAX_WIRE_FRAME_BYTES")
        return payload

    bbox_entries: List[bytes] = []
    slice_blobs: List[bytes] = []
    for k_i in range(K):
        fk = flw[k_i]
        nz = np.argwhere(fk > bbox_eps)
        if len(nz) == 0:
            bbox_entries.append(struct.pack("<HHHHHHHH", 0, 0, 0, 0, 0, 0, 0, 0))
            continue
        l0, y0, x0 = (int(v) for v in nz.min(axis=0))
        l1, y1, x1 = (int(v) + 1 for v in nz.max(axis=0))
        bbox_entries.append(struct.pack("<HHHHHHHH", x0, y0, x1, y1, l0, l1, 0, 0))
        sub16 = np.ascontiguousarray(fk[l0:l1, y0:y1, x0:x1], dtype="<f2")
        raw16 = sub16.tobytes()
        pad = (4 - (len(raw16) & 3)) & 3
        slice_blobs.append(raw16 + (b"\x00" * pad if pad else b""))

    payload = hdr + tot.tobytes() + b"".join(bbox_entries) + b"".join(slice_blobs)
    if len(payload) > MAX_WIRE_FRAME_BYTES:
        raise ValueError(f"PHR2 fp16-bbox response ({len(payload)} bytes) exceeds MAX_WIRE_FRAME_BYTES")
    return payload


def decode_physarum_v2_response(
    data: bytes,
    nx: int,
    ny: int,
    n_layers: int,
    K: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decode PHR2 binary frame (dense or fp16 bbox-cropped) -> (total_vein[nl,ny,nx], comm_flow[K,nl,ny,nx], gpu_ms)."""
    _validate_ph2_dims(nx, ny, n_layers, K, 0, require_commodities=True)
    if len(data) < 16:
        raise ValueError("truncated PHR2 header")
    if len(data) > MAX_WIRE_FRAME_BYTES:
        raise ValueError(f"PHR2 frame exceeds MAX_WIRE_FRAME_BYTES ({MAX_WIRE_FRAME_BYTES})")
    magic, status, gpu_ms, flags = struct.unpack_from("<4sIfI", data, 0)
    if magic != b"PHR2":
        raise ValueError(f"bad PHR2 magic: {magic!r}")
    if status != 0:
        msg = data[16:].decode("utf-8", errors="replace")
        raise RuntimeError(f"CUDA Physarum PHR2 server error: {msg}")
    if flags & ~PH02_FLAG_FP16_BBOX:
        raise ValueError(f"unsupported PHR2 flags: {flags:#x}")

    n_cells = n_layers * ny * nx
    tot_end = 16 + n_cells * 4
    if len(data) < tot_end:
        raise ValueError(f"truncated PHR2 total_vein: got {len(data)}, need >= {tot_end}")
    total = np.asarray(
        np.frombuffer(data, dtype="<f4", count=n_cells, offset=16).reshape((n_layers, ny, nx)),
        dtype=np.float32,
    ).copy()
    if not np.isfinite(total).all():
        raise ValueError("PHR2 total_vein contains NaN or Inf")

    if (flags & PH02_FLAG_FP16_BBOX) == 0:
        expected = tot_end + K * n_cells * 4
        if expected > MAX_WIRE_FRAME_BYTES:
            raise ValueError(f"PHR2 expected size ({expected} bytes) exceeds MAX_WIRE_FRAME_BYTES")
        if len(data) != expected:
            raise ValueError(f"PHR2 dense length mismatch: got {len(data)}, expected {expected}")
        flows = np.asarray(
            np.frombuffer(data, dtype="<f4", count=K * n_cells, offset=tot_end).reshape((K, n_layers, ny, nx)),
            dtype=np.float32,
        ).copy()
        if not np.isfinite(flows).all():
            raise ValueError("PHR2 dense flows contain NaN or Inf")
        return total, flows, float(gpu_ms)

    # fp16 bbox-cropped mode
    table_end = tot_end + K * 16
    if len(data) < table_end:
        raise ValueError(f"truncated PHR2 bbox table: got {len(data)}, need >= {table_end}")
    bboxes: List[Tuple[int, int, int, int, int, int]] = []
    pos = tot_end
    for k_i in range(K):
        x0, y0, x1, y1, l0, l1, _rsv, _pad = struct.unpack_from("<HHHHHHHH", data, pos)
        pos += 16
        if not (0 <= x0 <= x1 <= nx and 0 <= y0 <= y1 <= ny and 0 <= l0 <= l1 <= n_layers):
            raise ValueError(
                f"PHR2 bbox[{k_i}] out of bounds: x=[{x0},{x1}) y=[{y0},{y1}) l=[{l0},{l1}) for ({nx},{ny},{n_layers})"
            )
        bboxes.append((x0, y0, x1, y1, l0, l1))

    flows = np.zeros((K, n_layers, ny, nx), dtype=np.float32)
    cur = table_end
    for k_i, (x0, y0, x1, y1, l0, l1) in enumerate(bboxes):
        cnt = (l1 - l0) * (y1 - y0) * (x1 - x0)
        if cnt == 0:
            continue
        raw_bytes = cnt * 2
        aligned_bytes = (raw_bytes + 3) & ~3
        if cur + aligned_bytes > len(data):
            raise ValueError(
                f"truncated PHR2 fp16 payload at commodity {k_i}: need {cur + aligned_bytes}, got {len(data)}"
            )
        sub16 = np.frombuffer(data, dtype="<f2", count=cnt, offset=cur).reshape((l1 - l0, y1 - y0, x1 - x0))
        sub32 = sub16.astype(np.float32)
        if not np.isfinite(sub32).all():
            raise ValueError(f"PHR2 fp16 slice[{k_i}] contains NaN or Inf")
        flows[k_i, l0:l1, y0:y1, x0:x1] = sub32
        cur += aligned_bytes

    if cur != len(data):
        raise ValueError(f"PHR2 fp16 length mismatch: consumed {cur} bytes, frame has {len(data)} bytes")
    return total, flows, float(gpu_ms)


def _smooth_plane_cut_8nbr(raw_2d: np.ndarray) -> np.ndarray:
    """Compute 8-neighbor average of via perforation density (excluding self so isolated vias stay unpenalized)."""
    padded = np.pad(raw_2d, 1, mode="constant", constant_values=0.0)
    nbr_sum = (
        padded[0:-2, 0:-2] + padded[0:-2, 1:-1] + padded[0:-2, 2:]
        + padded[1:-1, 0:-2]                    + padded[1:-1, 2:]
        + padded[2:, 0:-2]   + padded[2:, 1:-1] + padded[2:, 2:]
    )
    return nbr_sum * 0.125


def _solve_physarum_nlayer_scipy(
    nx: int,
    ny: int,
    layers: Sequence[LayerSpec],
    via_types: Sequence[ViaTypeSpec],
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    valid: np.ndarray,
    resist: np.ndarray,
    sources: np.ndarray,
    *,
    plane_cut_alpha: float = PHYSARUM.plane_cut_alpha,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact local SciPy sparse LU L-layer multi-commodity Physarum solver with star-node via hubs.

    Features:
      - Per-layer H/V directional edge lengths (`cost_x`, `cost_y`, `cost_diag`, `base_cost`, `cap_edge`).
      - Dedicated planes (`LAYER_PLANE_DEDICATED`) excluded from lateral edges (`valid=0`), while
        tracking 8-neighbor via-antipad perforation density (`plane_cut`) that softly penalizes
        nearby via barrel lengths.
      - One virtual star-node hub per `(via_type, y, x)` connected to every tapped layer in
        `[l_lo, l_hi]` by `0.5 * via_len_mm * cost_mul` sharing one barrel conductance/capacity.
      - Coupled `Q_bar` span-occlusion flux (overlapping via spans + traversed lateral trace flux)
        plus `Q_adj` stacked-microvia penalty.

    Returns `(total_norm[nl,ny,nx], flows_norm[K,nl,ny,nx], plane_cut[nl,ny,nx], n_cell_nodes)`.
    """
    nl = len(layers)
    n_vias = len(via_types)
    layer_size = ny * nx
    K = int(sources.shape[0])

    # Dedicated planes are strictly excluded from lateral signal routing (`valid = 0`).
    valid_eff = np.asarray(valid, dtype=np.uint8).copy()
    dedicated_layers: List[int] = []
    for li, ls in enumerate(layers):
        if ls.role == LAYER_PLANE_DEDICATED:
            valid_eff[li] = 0
            dedicated_layers.append(li)

    cell_to_node = np.full(nl * layer_size, -1, dtype=np.int32)
    active_cells = np.nonzero(valid_eff.ravel())[0]
    n_cell_nodes = len(active_cells)
    plane_cut = np.zeros((nl, ny, nx), dtype=np.float64)
    if n_cell_nodes < 2 or K == 0:
        if diagnostics is not None:
            diagnostics.update({"max_kcl_rel_err": 0.0, "n_hubs": 0})
        return (
            np.zeros((nl, ny, nx), dtype=np.float32),
            np.zeros((K, nl, ny, nx), dtype=np.float32),
            plane_cut.astype(np.float32),
            n_cell_nodes,
        )
    cell_to_node[active_cells] = np.arange(n_cell_nodes, dtype=np.int32)

    # 1. Lateral signal edges per non-dedicated layer with directional costs
    lat_u_l: List[np.ndarray] = []
    lat_v_l: List[np.ndarray] = []
    lat_len_l: List[np.ndarray] = []
    lat_cap_l: List[np.ndarray] = []
    lat_lay_l: List[np.ndarray] = []
    lat_c1_l: List[np.ndarray] = []
    lat_c2_l: List[np.ndarray] = []

    sqrt2 = math.sqrt(2.0)

    def add_lat_edges(lay: int, dx: int, dy: int, dir_len_mm: float, cap_e: float) -> None:
        y_s = slice(max(0, -dy), ny - max(0, dy))
        x_s = slice(max(0, -dx), nx - max(0, dx))
        y_d = slice(max(0, dy), ny - max(0, -dy))
        x_d = slice(max(0, dx), nx - max(0, -dx))
        m = (valid_eff[lay, y_s, x_s] > 0) & (valid_eff[lay, y_d, x_d] > 0)
        ys_i, xs_i = np.nonzero(m)
        if len(xs_i) == 0:
            return
        sy_i, sx_i = ys_i + max(0, -dy), xs_i + max(0, -dx)
        dy_i, dx_i = ys_i + max(0, dy), xs_i + max(0, dx)
        c1 = lay * layer_size + sy_i * nx + sx_i
        c2 = lay * layer_size + dy_i * nx + dx_i
        n1 = cell_to_node[c1]
        n2 = cell_to_node[c2]
        pen = 0.5 * (resist[lay, sy_i, sx_i].astype(np.float64) + resist[lay, dy_i, dx_i].astype(np.float64))
        lat_u_l.append(n1)
        lat_v_l.append(n2)
        lat_len_l.append(dir_len_mm * pen)
        lat_cap_l.append(np.full(len(n1), cap_e, dtype=np.float64))
        lat_lay_l.append(np.full(len(n1), lay, dtype=np.int32))
        lat_c1_l.append(c1.astype(np.int32))
        lat_c2_l.append(c2.astype(np.int32))

    for li, ls in enumerate(layers):
        if ls.role == LAYER_PLANE_DEDICATED:
            continue
        bc = float(ls.base_cost)
        add_lat_edges(li, 1, 0, pitch_mm * float(ls.cost_x) * bc, float(ls.cap_edge))
        add_lat_edges(li, 0, 1, pitch_mm * float(ls.cost_y) * bc, float(ls.cap_edge))
        add_lat_edges(li, 1, 1, pitch_mm * sqrt2 * float(ls.cost_diag) * bc, float(ls.cap_edge))
        add_lat_edges(li, 1, -1, pitch_mm * sqrt2 * float(ls.cost_diag) * bc, float(ls.cap_edge))

    # 2. Star-node via hubs: one virtual hub per (vt, y, x) connected to each tapped layer in [l_lo, l_hi]
    hub_vt_l: List[int] = []
    hub_xy_l: List[int] = []
    hub_cap_l: List[float] = []
    hub_base_spoke_len_l: List[float] = []
    hub_tapped_cells_l: List[List[int]] = []

    spoke_u_l: List[int] = []   # layer cell node
    spoke_v_l: List[int] = []   # hub node (n_cell_nodes + hub_idx)
    spoke_hub_l: List[int] = [] # hub_idx

    # Pre-index hub id by (vt, xy) for O(1) span-occlusion lookup
    hub_id_by_vt_xy = np.full((n_vias, layer_size), -1, dtype=np.int32)
    # Precompute via-type overlap and stacked-microvia adjacency tables
    vt_overlaps: List[List[int]] = [[] for _ in range(n_vias)]
    vt_stacked_uvia: List[List[int]] = [[] for _ in range(n_vias)]
    for i in range(n_vias):
        for j in range(n_vias):
            if i == j:
                continue
            if via_types[i].spans_overlap(via_types[j]):
                vt_overlaps[i].append(j)
            if via_types[i].is_stacked_microvia_pair(via_types[j]):
                vt_stacked_uvia[i].append(j)

    gate = float(PHYSARUM.via_resist_gate)
    for vt_idx, vt in enumerate(via_types):
        amask = vt.effective_allow_mask(nl)
        cand_layers = [
            li for li in range(vt.l_lo, vt.l_hi + 1)
            if ((amask >> li) & 1) and layers[li].role != LAYER_PLANE_DEDICATED
        ]
        if len(cand_layers) < 2:
            continue
        # Outer-face courtyard resist gate (matching PH01 front-body via gate)
        face_ok = np.ones(layer_size, dtype=bool)
        if vt.l_lo == 0:
            face_ok &= (resist[0].ravel() < gate)
        if vt.l_hi == nl - 1:
            face_ok &= (resist[nl - 1].ravel() < gate)

        # Build per-candidate-layer connectability mask
        conn_masks = np.zeros((len(cand_layers), layer_size), dtype=bool)
        for ci, li in enumerate(cand_layers):
            conn_masks[ci] = face_ok & (valid_eff[li].ravel() > 0) & (resist[li].ravel() < gate)
        counts = conn_masks.sum(axis=0)
        active_xys = np.nonzero(counts >= 2)[0]
        base_spoke = 0.5 * float(vt.via_len_mm) * float(vt.cost_mul)
        cap_v = float(vt.cap)
        for xy_i in active_xys.tolist():
            h_idx = len(hub_vt_l)
            h_node = n_cell_nodes + h_idx
            hub_id_by_vt_xy[vt_idx, xy_i] = h_idx
            hub_vt_l.append(vt_idx)
            hub_xy_l.append(xy_i)
            hub_cap_l.append(cap_v)
            hub_base_spoke_len_l.append(base_spoke)
            tapped: List[int] = []
            for ci, li in enumerate(cand_layers):
                if conn_masks[ci, xy_i]:
                    cell_flat = li * layer_size + xy_i
                    tapped.append(cell_flat)
                    spoke_u_l.append(int(cell_to_node[cell_flat]))
                    spoke_v_l.append(h_node)
                    spoke_hub_l.append(h_idx)
            hub_tapped_cells_l.append(tapped)

    n_hubs = len(hub_vt_l)
    n_total_nodes = n_cell_nodes + n_hubs

    if not lat_u_l and n_hubs == 0:
        if diagnostics is not None:
            diagnostics.update({"max_kcl_rel_err": 0.0, "n_hubs": 0})
        return (
            np.zeros((nl, ny, nx), dtype=np.float32),
            np.zeros((K, nl, ny, nx), dtype=np.float32),
            plane_cut.astype(np.float32),
            n_cell_nodes,
        )

    lat_u = np.concatenate(lat_u_l) if lat_u_l else np.empty(0, dtype=np.int32)
    lat_v = np.concatenate(lat_v_l) if lat_v_l else np.empty(0, dtype=np.int32)
    lat_len = np.concatenate(lat_len_l) if lat_len_l else np.empty(0, dtype=np.float64)
    lat_cap = np.concatenate(lat_cap_l) if lat_cap_l else np.empty(0, dtype=np.float64)
    lat_c1 = np.concatenate(lat_c1_l) if lat_c1_l else np.empty(0, dtype=np.int32)
    lat_c2 = np.concatenate(lat_c2_l) if lat_c2_l else np.empty(0, dtype=np.int32)

    spoke_u = np.asarray(spoke_u_l, dtype=np.int32)
    spoke_v = np.asarray(spoke_v_l, dtype=np.int32)
    spoke_hub = np.asarray(spoke_hub_l, dtype=np.int32)

    hub_vt = np.asarray(hub_vt_l, dtype=np.int32)
    hub_xy = np.asarray(hub_xy_l, dtype=np.int32)
    hub_cap = np.asarray(hub_cap_l, dtype=np.float64)
    hub_base_spoke_len = np.asarray(hub_base_spoke_len_l, dtype=np.float64)
    hub_l_lo = np.asarray([via_types[v].l_lo for v in hub_vt_l], dtype=np.int32)
    hub_l_hi = np.asarray([via_types[v].l_hi for v in hub_vt_l], dtype=np.int32)

    eu_all = np.concatenate([lat_u, spoke_u])
    ev_all = np.concatenate([lat_v, spoke_v])
    rows_sp = np.concatenate([eu_all, ev_all, np.arange(n_total_nodes, dtype=np.int32)])
    cols_sp = np.concatenate([ev_all, eu_all, np.arange(n_total_nodes, dtype=np.int32)])

    # Source matrix over (n_total_nodes, K); hub nodes have 0 external source and 0 pin_eps (exact KCL)
    S = np.zeros((n_total_nodes, K), dtype=np.float64)
    S[:n_cell_nodes, :] = sources.reshape((K, nl * layer_size))[:, active_cells].T.astype(np.float64, copy=True)
    for k_i in range(K):
        nz = np.nonzero(S[:n_cell_nodes, k_i])[0]
        if len(nz) >= 2:
            S[nz[-1], k_i] -= S[:n_cell_nodes, k_i].sum()
        elif len(nz) == 1:
            S[nz[0], k_i] = 0.0

    pin_diag = np.zeros(n_total_nodes, dtype=np.float64)
    pin_diag[:n_cell_nodes] = PHYSARUM.pin_eps

    D_lat = np.ones(len(lat_u), dtype=np.float64)
    D_via = np.ones(n_hubs, dtype=np.float64)
    hub_spoke_len_eff = hub_base_spoke_len.copy()

    Q_lat_comm = np.zeros((len(lat_u), K), dtype=np.float64)
    Q_spoke_comm = np.zeros((len(spoke_u), K), dtype=np.float64)
    Q_barrel = np.zeros(n_hubs, dtype=np.float64)
    P_last = np.zeros((n_total_nodes, K), dtype=np.float64)
    w_all_last = np.zeros(len(eu_all), dtype=np.float64)

    n_lat = len(lat_u)
    lat_via_c = float(PHYSARUM.lat_via_coupling)
    via_lat_c = float(PHYSARUM.via_lat_coupling)
    uvia_pen = float(PHYSARUM.microvia_stack_penalty)
    sat_k = float(PHYSARUM.saturation_k)

    for _ in range(n_iters):
        # Update effective via spoke lengths from dedicated-plane antipad perforation density
        if n_hubs > 0:
            if dedicated_layers and plane_cut_alpha > 0.0:
                cut_pen = np.zeros(n_hubs, dtype=np.float64)
                for lp in dedicated_layers:
                    pierces = (hub_l_lo <= lp) & (lp <= hub_l_hi)
                    if np.any(pierces):
                        pc_flat = plane_cut[lp].ravel()
                        cut_pen[pierces] += np.minimum(pc_flat[hub_xy[pierces]], 2.0)
                hub_spoke_len_eff = hub_base_spoke_len * (1.0 + plane_cut_alpha * cut_pen)
            else:
                hub_spoke_len_eff = hub_base_spoke_len

        w_lat = D_lat / lat_len if n_lat > 0 else np.empty(0, dtype=np.float64)
        w_spoke = (D_via[spoke_hub] / hub_spoke_len_eff[spoke_hub]) if len(spoke_u) > 0 else np.empty(0, dtype=np.float64)
        w_all = np.concatenate([w_lat, w_spoke])
        w_all_last = w_all

        deg = (
            np.bincount(eu_all, weights=w_all, minlength=n_total_nodes)
            + np.bincount(ev_all, weights=w_all, minlength=n_total_nodes)
            + pin_diag
        )
        L_mat = sp.csc_matrix(
            (np.concatenate([-w_all, -w_all, deg]), (rows_sp, cols_sp)),
            shape=(n_total_nodes, n_total_nodes),
        )
        P_last = spla.splu(
            L_mat,
            permc_spec="MMD_AT_PLUS_A",
            options={"SymmetricMode": True, "DiagPivotThresh": 0.0},
        ).solve(S)

        Q_lat_comm = w_lat[:, None] * (P_last[lat_u, :] - P_last[lat_v, :]) if n_lat > 0 else np.zeros((0, K))
        Q_spoke_comm = w_spoke[:, None] * (P_last[spoke_u, :] - P_last[spoke_v, :]) if len(spoke_u) > 0 else np.zeros((0, K))

        Q_lat_mag = np.sqrt(np.sum(Q_lat_comm * Q_lat_comm, axis=1)) if n_lat > 0 else np.empty(0, dtype=np.float64)

        # Per-hub barrel flux Q_barrel[h] = sqrt(sum_k (0.5 * sum_{spokes of h} |Q_spoke[s,k]|)^2)
        if n_hubs > 0:
            Q_hub_comm = np.zeros((n_hubs, K), dtype=np.float64)
            np.add.at(Q_hub_comm, spoke_hub, 0.5 * np.abs(Q_spoke_comm))
            Q_barrel = np.sqrt(np.sum(Q_hub_comm * Q_hub_comm, axis=1))
        else:
            Q_barrel = np.empty(0, dtype=np.float64)

        # Per-cell via-piercing flux V_pierce[l, y, x] (every via whose physical drill span crosses l)
        v_pierce_flat = np.zeros(nl * layer_size, dtype=np.float64)
        if n_hubs > 0:
            for li in range(nl):
                pierces = (hub_l_lo <= li) & (li <= hub_l_hi)
                if np.any(pierces):
                    np.add.at(v_pierce_flat, li * layer_size + hub_xy[pierces], Q_barrel[pierces])

        # Per-cell lateral trace flux Q_lat_cell[l, y, x]
        q_lat_cell_flat = np.zeros(nl * layer_size, dtype=np.float64)
        if n_lat > 0:
            np.add.at(q_lat_cell_flat, lat_c1, 0.5 * Q_lat_mag)
            np.add.at(q_lat_cell_flat, lat_c2, 0.5 * Q_lat_mag)

        # Update lateral conductances with coupled Q_bar_lat
        if n_lat > 0:
            q_bar_lat = Q_lat_mag + lat_via_c * 0.5 * (v_pierce_flat[lat_c1] + v_pierce_flat[lat_c2])
            ratio_l = q_bar_lat / lat_cap
            f_lat = (Q_lat_mag ** gamma) / (1.0 + sat_k * (ratio_l ** gamma))
            D_lat = np.clip((1.0 - dt) * D_lat + dt * f_lat, PHYSARUM.conductance_min, PHYSARUM.conductance_max)

        # Update hub barrel conductances with coupled Q_bar_via (overlap + traversed lateral + stacked microvia Q_adj)
        if n_hubs > 0:
            q_overlap = np.zeros(n_hubs, dtype=np.float64)
            q_adj = np.zeros(n_hubs, dtype=np.float64)
            for vt_i in range(n_vias):
                h_mask = (hub_vt == vt_i)
                if not np.any(h_mask):
                    continue
                h_idxs = np.nonzero(h_mask)[0]
                xys_i = hub_xy[h_idxs]
                for vt_j in vt_overlaps[vt_i]:
                    other_h = hub_id_by_vt_xy[vt_j, xys_i]
                    valid_o = other_h >= 0
                    if np.any(valid_o):
                        q_overlap[h_idxs[valid_o]] += Q_barrel[other_h[valid_o]]
                for vt_j in vt_stacked_uvia[vt_i]:
                    other_h = hub_id_by_vt_xy[vt_j, xys_i]
                    valid_o = other_h >= 0
                    if np.any(valid_o):
                        q_adj[h_idxs[valid_o]] += uvia_pen * Q_barrel[other_h[valid_o]]

            q_trav = np.zeros(n_hubs, dtype=np.float64)
            for li in range(nl):
                in_span = (hub_l_lo <= li) & (li <= hub_l_hi)
                if np.any(in_span):
                    q_trav[in_span] += q_lat_cell_flat[li * layer_size + hub_xy[in_span]]
            q_trav *= via_lat_c

            q_bar_via = Q_barrel + q_overlap + q_trav + q_adj
            ratio_v = q_bar_via / hub_cap
            f_via = (Q_barrel ** gamma) / (1.0 + sat_k * (ratio_v ** gamma))
            D_via = np.clip((1.0 - dt) * D_via + dt * f_via, PHYSARUM.conductance_min, PHYSARUM.conductance_max)

        # Track dedicated-plane via-antipad perforation density `plane_cut`
        if dedicated_layers and n_hubs > 0:
            for lp in dedicated_layers:
                raw_lp = np.zeros(layer_size, dtype=np.float64)
                pierces = (hub_l_lo <= lp) & (lp <= hub_l_hi)
                if np.any(pierces):
                    np.add.at(raw_lp, hub_xy[pierces], Q_barrel[pierces] / hub_cap[pierces])
                plane_cut[lp] = _smooth_plane_cut_8nbr(raw_lp.reshape((ny, nx)))

    # Diagnostics: exact Kirchhoff current conservation check on the star-node network
    if diagnostics is not None:
        max_s = float(np.max(np.abs(S))) if S.size else 0.0
        if n_iters > 0 and max_s > 0.0:
            Q_all = np.vstack([Q_lat_comm, Q_spoke_comm]) if (n_lat > 0 and len(spoke_u) > 0) else (
                Q_lat_comm if n_lat > 0 else Q_spoke_comm
            )
            div_q = np.zeros((n_total_nodes, K), dtype=np.float64)
            for k_i in range(K):
                np.add.at(div_q[:, k_i], eu_all, Q_all[:, k_i])
                np.add.at(div_q[:, k_i], ev_all, -Q_all[:, k_i])
            max_kcl_err = float(np.max(np.abs(div_q - S))) / max_s
            max_hub_err = float(np.max(np.abs(div_q[n_cell_nodes:, :]))) / max_s if n_hubs > 0 else 0.0
        else:
            max_kcl_err = 0.0
            max_hub_err = 0.0
        diagnostics["max_kcl_rel_err"] = max_kcl_err
        diagnostics["max_hub_kcl_rel_err"] = max_hub_err
        diagnostics["n_hubs"] = n_hubs
        diagnostics["plane_cut"] = plane_cut.astype(np.float32)
        diagnostics["final_spoke_len_eff"] = hub_spoke_len_eff.copy()
        diagnostics["final_D_via"] = D_via.copy()
        diagnostics["final_Q_barrel"] = Q_barrel.copy()
        diagnostics["hub_vt"] = hub_vt.copy()
        diagnostics["hub_xy"] = hub_xy.copy()
        diagnostics["w_all_len"] = len(w_all_last)

    # Extract total_vein (from updated conductances) and per-net flows (from final Kirchhoff Q_comm)
    nv = np.zeros(n_cell_nodes, dtype=np.float64)
    # Aggregate total flux in Q-space (matching per-net flows_norm) so total_vein - net_flow[k] compares apples to apples
    nv = np.zeros(n_cell_nodes, dtype=np.float64)
    if n_lat > 0:
        q_lat_tot = np.sqrt(np.sum(Q_lat_comm * Q_lat_comm, axis=1))
        np.add.at(nv, lat_u, 0.5 * q_lat_tot)
        np.add.at(nv, lat_v, 0.5 * q_lat_tot)
    if len(spoke_u) > 0:
        q_sp_tot = np.sqrt(np.sum(Q_spoke_comm * Q_spoke_comm, axis=1))
        np.add.at(nv, spoke_u, 0.5 * q_sp_tot)

    tot_g = np.zeros(nl * layer_size, dtype=np.float64)
    tot_g[active_cells] = nv
    tot_nl = tot_g.reshape((nl, ny, nx))
    vmax_all = float(np.percentile(tot_nl[tot_nl > 0], PHYSARUM.norm_pct_total)) if np.any(tot_nl > 0) else 1.0
    total_norm = np.clip(tot_nl / max(vmax_all, 1e-6), 0.0, 1.0).astype(np.float32)

    flows_norm = np.zeros((K, nl, ny, nx), dtype=np.float32)
    for k_i in range(K):
        nf = np.zeros(n_cell_nodes, dtype=np.float64)
        if n_lat > 0:
            qk = np.abs(Q_lat_comm[:, k_i])
            np.add.at(nf, lat_u, 0.5 * qk)
            np.add.at(nf, lat_v, 0.5 * qk)
        if len(spoke_u) > 0:
            qs = np.abs(Q_spoke_comm[:, k_i])
            np.add.at(nf, spoke_u, 0.5 * qs)
        fg = np.zeros(nl * layer_size, dtype=np.float64)
        fg[active_cells] = nf
        fnl = fg.reshape((nl, ny, nx))
        fmax = float(np.percentile(fnl[fnl > 0], PHYSARUM.norm_pct_net)) if np.any(fnl > 0) else 1.0
        flows_norm[k_i] = np.clip(fnl / max(fmax, 1e-6), 0.0, 1.0).astype(np.float32)

    return total_norm, flows_norm, plane_cut.astype(np.float32), n_cell_nodes


def build_board_stackup_specs(
    eb: ExtractedBoard,
    *,
    allow_blind_buried: bool = False,
    allow_microvias: bool = False,
    via_len_mm: float = DEFAULT_VIA_MM,
) -> Tuple[List[LayerSpec], List[ViaTypeSpec]]:
    """Build physical stackup `LayerSpec` and `ViaTypeSpec` lists from an `ExtractedBoard`."""
    all_layers = list(getattr(eb, "all_copper_layers", ()) or ())
    ded_planes = set(getattr(eb, "dedicated_plane_layers", ()) or ())
    if not all_layers:
        layer_set = set(eb.route_layers)
        for p_layers in eb.plane_nets.values():
            layer_set.update(p_layers)
        all_layers = sorted(layer_set, key=_stack_layer_sort_key)
    if not ded_planes:
        route_set = set(eb.route_layers)
        ded_planes = {ln for ln in all_layers if ln not in route_set}
    mixed_planes: Set[str] = set()
    for p_layers in eb.plane_nets.values():
        for ln in p_layers:
            if ln not in ded_planes and ln in all_layers:
                mixed_planes.add(ln)
    layer_specs = build_stackup_layer_specs(
        all_layers,
        dedicated_planes=sorted(ded_planes),
        mixed_planes=sorted(mixed_planes),
    )
    via_specs = build_default_via_specs(
        layer_specs,
        allow_blind_buried=allow_blind_buried,
        allow_microvias=allow_microvias,
        via_len_mm=via_len_mm,
        via_od_um=eb.via_od_um,
        via_drill_um=eb.via_drill_um,
    )
    return layer_specs, via_specs


def solve_physarum_nlayer(
    eb: ExtractedBoard,
    *,
    layer_specs: Optional[Sequence[LayerSpec]] = None,
    via_specs: Optional[Sequence[ViaTypeSpec]] = None,
    net_currents: Optional[Dict[str, List[Tuple[str, float]]]] = None,
    rule_keepouts: Sequence[sh.Geometry] = (),
    fp_bodies: Sequence[sh.Geometry] = (),
    fp_bodies_back: Sequence[sh.Geometry] = (),
    pitch_mm: float = DEFAULT_PHYSARUM_PITCH_MM,
    n_iters: int = DEFAULT_PHYSARUM_ITERS,
    gamma: float = DEFAULT_PHYSARUM_GAMMA,
    dt: float = 0.45,
    via_len_mm: float = DEFAULT_VIA_MM,
    plane_cut_alpha: float = PHYSARUM.plane_cut_alpha,
    allow_blind_buried: bool = False,
    allow_microvias: bool = False,
    fp16_bbox: bool = True,
    remote_url: Optional[str] = None,
    eligible_nets: Optional[Set[str]] = None,
    diff_pair_hops: Sequence[Any] = (),
    fascicles: Sequence[Any] = (),
) -> PhysarumGuide:
    """Solve true L-layer multi-commodity Physarum (PH02/PHR2) for an `ExtractedBoard`.

    Uses optional remote CUDA offload (`PH02`/`PHR2`) when configured and reachable,
    falling back transparently to the local SciPy sparse LU star-node solver.
    """
    t0 = time.perf_counter()
    if layer_specs is None or via_specs is None:
        auto_ls, auto_vs = build_board_stackup_specs(
            eb,
            allow_blind_buried=allow_blind_buried,
            allow_microvias=allow_microvias,
            via_len_mm=via_len_mm,
        )
        ls_list = list(layer_specs) if layer_specs is not None else auto_ls
        vs_list = list(via_specs) if via_specs is not None else auto_vs
    else:
        ls_list = list(layer_specs)
        vs_list = list(via_specs)

    n_layers = len(ls_list)
    currents = (
        net_currents
        if net_currents is not None
        else infer_board_net_currents(eb, eligible_nets=eligible_nets, diff_pair_hops=diff_pair_hops, fascicles=fascicles)
    )
    net_names = sorted(k for k, v in currents.items() if len(v) >= 2)
    K = len(net_names)
    bx0, by0, bx1, by1 = eb.board_poly.bounds
    pitch_mm, nx, ny = _coarsen_physarum_pitch(bx0, by0, bx1, by1, pitch_mm, n_layers, K)
    _validate_ph2_dims(nx, ny, n_layers, K, len(vs_list), require_commodities=False)
    _validate_ph2_specs(ls_list, vs_list, n_layers, pitch_mm, n_iters, gamma, dt, plane_cut_alpha)

    xs = bx0 + (np.arange(nx) + 0.5) * pitch_mm
    ys = by0 + (np.arange(ny) + 0.5) * pitch_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")

    inset_poly = eb.board_poly.buffer(-0.20)
    if inset_poly.is_empty:
        inset_poly = eb.board_poly
    interior = sh.contains_xy(inset_poly, gx, gy)
    keep_mask = np.zeros((ny, nx), dtype=bool)
    for kg in rule_keepouts:
        _mark_geom_bbox(keep_mask, kg, bx0, by0, pitch_mm, nx, ny)
    for hg in eb.holes:
        if hg is not None and not hg.is_empty:
            _mark_geom_bbox(keep_mask, hg.buffer(0.18), bx0, by0, pitch_mm, nx, ny)

    front_body = np.zeros((ny, nx), dtype=bool)
    for bg in fp_bodies:
        _mark_geom_bbox(front_body, bg, bx0, by0, pitch_mm, nx, ny)
    back_body = np.zeros((ny, nx), dtype=bool)
    for bg in fp_bodies_back:
        _mark_geom_bbox(back_body, bg, bx0, by0, pitch_mm, nx, ny)

    valid = np.zeros((n_layers, ny, nx), dtype=np.uint8)
    base_valid_2d = (interior & (~keep_mask)).astype(np.uint8)
    for li, ls in enumerate(ls_list):
        if ls.role != LAYER_PLANE_DEDICATED:
            valid[li] = base_valid_2d

    # Map route_layer index -> stack index
    name_to_stack = {ls.name: idx for idx, ls in enumerate(ls_list)}
    route_to_stack = [
        name_to_stack.get(ln, min(n_layers - 1, ri))
        for ri, ln in enumerate(eb.route_layers)
    ]
    non_ded_stacks = [idx for idx, ls in enumerate(ls_list) if ls.role != LAYER_PLANE_DEDICATED]
    default_top = non_ded_stacks[0] if non_ded_stacks else 0
    default_bot = non_ded_stacks[-1] if non_ded_stacks else (n_layers - 1)

    sources = np.zeros((K, n_layers, ny, nx), dtype=np.float32)
    for k_i, nn in enumerate(net_names):
        for pk, cur in currents[nn]:
            pad = eb.pads[pk]
            px, py = pad.xy_mm
            ix = int(np.clip(round((px - bx0) / pitch_mm - 0.5), 0, nx - 1))
            iy = int(np.clip(round((py - by0) / pitch_mm - 0.5), 0, ny - 1))
            cand_s: List[int] = []
            if pad.layers:
                cand_s = [route_to_stack[rli] for rli in pad.layers if 0 <= rli < len(route_to_stack)]
                cand_s = [si for si in cand_s if ls_list[si].role != LAYER_PLANE_DEDICATED]
                lay = cand_s[0] if cand_s else default_top
            else:
                lay = default_top
            if ls_list[lay].role == LAYER_PLANE_DEDICATED:
                lay = default_bot if ls_list[default_bot].role != LAYER_PLANE_DEDICATED else default_top
            valid[lay, iy, ix] = 1
            if lay == 0 or 0 in cand_s:
                front_body[iy, ix] = False
            if (n_layers > 1) and (lay == n_layers - 1 or (n_layers - 1) in cand_s):
                back_body[iy, ix] = False
            sources[k_i, lay, iy, ix] += float(cur)
        s_sum = float(sources[k_i].sum())
        if abs(s_sum) > 1e-7:
            nz = np.argwhere(sources[k_i] != 0)
            if len(nz) >= 2:
                l0, y0, x0 = nz[-1]
                sources[k_i, l0, y0, x0] -= s_sum
            elif len(nz) == 1:
                l0, y0, x0 = nz[0]
                sources[k_i, l0, y0, x0] = 0.0

    resist = np.ones((n_layers, ny, nx), dtype=np.float32)
    if n_layers > 0 and ls_list[0].role != LAYER_PLANE_DEDICATED:
        resist[0] = np.where(front_body, 3.2, 1.0).astype(np.float32)
    if n_layers > 1 and ls_list[n_layers - 1].role != LAYER_PLANE_DEDICATED:
        resist[n_layers - 1] = np.where(back_body, 3.2, resist[n_layers - 1]).astype(np.float32)
    cap_resist_nl = np.ones((n_layers, ny, nx), dtype=np.float32)
    _apply_organ_capsule_resist(
        cap_resist_nl, bx0, by0, pitch_mm, nx, ny, n_layers,
        getattr(eb, "fp_capsules", ()),
        layer_roles=[ls.role for ls in ls_list],
    )
    resist = np.maximum(resist, cap_resist_nl)

    n_nodes = int(valid.sum())
    url = resolve_remote_url(remote_url)
    fallback_reason: Optional[str] = None
    layer_names_t = tuple(ls.name for ls in ls_list)
    layer_specs_t = tuple(ls_list)
    via_specs_t = tuple(vs_list)

    if K > 0 and url and url.lower() not in ("off", "0"):
        try:
            req = encode_physarum_v2_request(
                nx,
                ny,
                ls_list,
                vs_list,
                pitch_mm,
                n_iters,
                gamma,
                dt,
                valid,
                resist,
                sources,
                plane_cut_alpha=plane_cut_alpha,
                fp16_bbox=fp16_bbox,
            )
            with RemoteSolverClient(url, connect_timeout=0.35, timeout=30.0) as client:
                raw = client.physarum_binary(req)
            tot_nl, flw_nl, _gpu_ms = decode_physarum_v2_response(raw, nx, ny, n_layers, K)
            if K > 0:
                w_cur = [max(0.02, sum(v for _, v in currents[nn] if v > 0)) for nn in net_names]
                tot_nl = _reconstruct_q_total_vein(flw_nl, w_cur)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return PhysarumGuide(
                x0_mm=bx0,
                y0_mm=by0,
                pitch_mm=pitch_mm,
                nx=nx,
                ny=ny,
                n_layers=n_layers,
                total_vein=tot_nl,
                net_flow=_alias_ribbon_flows({nn: flw_nl[i] for i, nn in enumerate(net_names)}, diff_pair_hops, fascicles),
                runtime_ms=elapsed_ms,
                n_nodes=n_nodes,
                backend="cuda",
                fallback_reason=None,
                layer_names=layer_names_t,
                layer_specs=layer_specs_t,
                via_specs=via_specs_t,
                plane_cut=None,
                capsule_resist=cap_resist_nl,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
            log.warning("Remote CUDA Physarum PH02 (%s) failed, falling back to SciPy: %s", url, fallback_reason)

    tot_nl, flw_nl, plane_cut, n_nodes = _solve_physarum_nlayer_scipy(
        nx,
        ny,
        ls_list,
        vs_list,
        pitch_mm,
        n_iters,
        gamma,
        dt,
        valid,
        resist,
        sources,
        plane_cut_alpha=plane_cut_alpha,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PhysarumGuide(
        x0_mm=bx0,
        y0_mm=by0,
        pitch_mm=pitch_mm,
        nx=nx,
        ny=ny,
        n_layers=n_layers,
        total_vein=tot_nl,
        net_flow=_alias_ribbon_flows({nn: flw_nl[i] for i, nn in enumerate(net_names)}, diff_pair_hops, fascicles),
        runtime_ms=elapsed_ms,
        n_nodes=n_nodes,
        backend="scipy",
        fallback_reason=fallback_reason,
        layer_names=layer_names_t,
        layer_specs=layer_specs_t,
        via_specs=via_specs_t,
        plane_cut=plane_cut,
        capsule_resist=cap_resist_nl,
    )
