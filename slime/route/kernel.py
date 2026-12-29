"""C compiler discovery, atomic kernel build, and validated ctypes wrapper for `libslime_route.so`."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional, Sequence, Tuple

import numpy as np

from slime.config import resolve_route_lib

HERE = Path(__file__).resolve().parent
SRC_PATH = HERE / "kernel.c"


def _find_c_compiler() -> List[str]:
    env_cc = os.environ.get("SLIME_CC")
    if env_cc and env_cc.strip():
        parts = shlex.split(env_cc)
        if parts:
            return parts
    zig_env = os.environ.get("ZIG_BIN")
    if zig_env and Path(zig_env).is_file():
        return [zig_env, "cc"]
    zig_path = shutil.which("zig")
    if zig_path:
        return [zig_path, "cc"]
    for cand in sorted((Path.home() / "opt").glob("zig-*/zig"), reverse=True):
        if cand.is_file():
            return [str(cand), "cc"]
    for compiler in ("cc", "gcc", "clang"):
        found = shutil.which(compiler)
        if found:
            return [found]
    return ["cc"]


def ensure_kernel_built(force: bool = False) -> Path:
    """Ensure `libslime_route.so` is compiled and up to date, using an atomic temp-file swap.

    Resolves the output path via `slime.config.resolve_route_lib()`, which honors `SLIME_ROUTE_LIB`
    and automatically falls back to `$XDG_CACHE_HOME/slime/` when the package directory is read-only.
    """
    lib_path = resolve_route_lib()
    needs_build = force or (not lib_path.is_file())
    if not needs_build and SRC_PATH.is_file():
        needs_build = lib_path.stat().st_mtime < SRC_PATH.stat().st_mtime
    if not needs_build:
        return lib_path

    if not SRC_PATH.is_file():
        raise FileNotFoundError(f"Routing kernel source not found: {SRC_PATH}")

    lib_path.parent.mkdir(parents=True, exist_ok=True)
    cc = _find_c_compiler()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{lib_path.name}.",
        suffix=".tmp",
        dir=str(lib_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd = [*cc, "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", str(tmp_path), str(SRC_PATH), "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Failed to compile {lib_path.name} with {' '.join(cc)}: {err}")
        warn = (proc.stderr or "").strip()
        if warn:
            print(warn, file=sys.stderr, flush=True)
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, lib_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return lib_path


class KernelHandle:
    """Validated, context-managed ctypes wrapper around the dynamic C routing kernel."""

    def __init__(
        self,
        W: int,
        H: int,
        L: int,
        step_um: int,
        clearance_um: int,
        width_um: Sequence[int],
        via_od_um: int,
        via_clearance_um: int,
        static: np.ndarray,
        via_drill_um: int = 200,
        hole_to_hole_um: int = 250,
    ):
        if W <= 0 or H <= 0 or L <= 0 or L > 31:
            raise ValueError(f"Invalid grid dimensions W={W}, H={H}, L={L} (require >0 and L<=31)")
        if step_um <= 0 or clearance_um < 0 or via_od_um <= 0 or via_clearance_um < 0:
            raise ValueError(
                f"Invalid rule params step_um={step_um}, clearance_um={clearance_um}, "
                f"via_od_um={via_od_um}, via_clearance_um={via_clearance_um}"
            )
        if via_drill_um < 0 or hole_to_hole_um < 0:
            raise ValueError(f"Invalid drill params via_drill_um={via_drill_um}, hole_to_hole_um={hole_to_hole_um}")
        widths = [int(w) for w in width_um]
        if not widths or any(w <= 0 for w in widths):
            raise ValueError(f"width_um must be a non-empty sequence of positive ints, got {widths!r}")

        self.W = int(W)
        self.H = int(H)
        self.L = int(L)
        self.K = len(widths)
        self.N = self.W * self.H
        self.M = self.L * self.N

        self._static = np.ascontiguousarray(static, dtype=np.int16)
        expected_static = (self.K + 1) * self.M
        if self._static.size != expected_static:
            raise ValueError(
                f"static array size mismatch: got {self._static.size}, expected {expected_static} "
                f"((K+1)*L*H*W = ({self.K}+1)*{self.L}*{self.H}*{self.W})"
            )

        lib = ct.CDLL(str(ensure_kernel_built()))
        self._lib = lib
        vp = ct.c_void_p
        ci = ct.c_int
        cu32 = ct.c_uint32
        cf = ct.c_float
        lib.rt_create.argtypes = [ci, ci, ci, ci, ci, ci, vp, ci, ci, ci, ci, vp]
        lib.rt_create.restype = vp
        lib.rt_free.argtypes = [vp]
        lib.rt_clear_history.argtypes = [vp]
        lib.rt_decay.argtypes = [vp, cf]
        lib.rt_paint.argtypes = [vp, vp, vp, ci, ci]
        lib.rt_conflicts.argtypes = [vp, vp, vp, ci, cf]
        lib.rt_conflicts.restype = ci
        lib.rt_available.argtypes = [vp, ci, ci, vp]
        lib.rt_route_branch.argtypes = [vp, ci, vp, ci, ci, ci, ci, cu32, cf, vp, cf, cf, cf, vp, ci, vp, vp, vp, ci]
        lib.rt_route_branch.restype = ci
        lib.rt_route_plane_drop.argtypes = [vp, ci, ci, ci, cf, vp, cf, cf, vp, ci, vp, vp, vp, ci, vp]
        lib.rt_route_plane_drop.restype = ci

        w_arr = np.ascontiguousarray(widths, dtype=np.int32)
        self._ptr = lib.rt_create(
            self.W, self.H, self.L, self.K,
            int(step_um), int(clearance_um), w_arr.ctypes.data,
            int(via_od_um), int(via_clearance_um), int(via_drill_um), int(hole_to_hole_um),
            self._static.ctypes.data,
        )
        if not self._ptr:
            raise RuntimeError("rt_create failed (invalid parameters or out of memory)")
        self._out_n = np.empty(self.M, dtype=np.int32)
        self._out_w = np.empty(self.M, dtype=np.int32)

    def _require_open(self) -> int:
        ptr = getattr(self, "_ptr", None)
        if not ptr:
            raise RuntimeError("KernelHandle is closed")
        return ptr

    def __enter__(self) -> "KernelHandle":
        self._require_open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.rt_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def clear_history(self) -> None:
        ptr = self._require_open()
        self._lib.rt_clear_history(ptr)

    def decay(self, factor: float) -> None:
        ptr = self._require_open()
        self._lib.rt_decay(ptr, ct.c_float(factor))

    def _validate_nodes_widths(self, nodes: np.ndarray, widths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_a = np.ascontiguousarray(nodes, dtype=np.int32).ravel()
        w_a = np.ascontiguousarray(widths, dtype=np.int32).ravel()
        if n_a.size != w_a.size:
            raise ValueError(f"nodes length ({n_a.size}) != widths length ({w_a.size})")
        if n_a.size > 0:
            if int(n_a.min()) < 0 or int(n_a.max()) >= self.M:
                raise ValueError(f"node index out of bounds [0, {self.M})")
            if int(w_a.min()) < 0 or int(w_a.max()) > self.K:
                raise ValueError(f"width class out of bounds [0, {self.K}]")
        return n_a, w_a

    def paint(self, nodes: np.ndarray, widths: np.ndarray, sign: int) -> None:
        ptr = self._require_open()
        if len(nodes) == 0 and len(widths) == 0:
            return
        n_a, w_a = self._validate_nodes_widths(nodes, widths)
        if n_a.size == 0:
            return
        self._lib.rt_paint(ptr, n_a.ctypes.data, w_a.ctypes.data, int(n_a.size), int(sign))

    def conflicts(self, nodes: np.ndarray, widths: np.ndarray, add_hist: float = 0.0) -> int:
        ptr = self._require_open()
        if len(nodes) == 0 and len(widths) == 0:
            return 0
        n_a, w_a = self._validate_nodes_widths(nodes, widths)
        if n_a.size == 0:
            return 0
        return int(self._lib.rt_conflicts(ptr, n_a.ctypes.data, w_a.ctypes.data, int(n_a.size), ct.c_float(add_hist)))

    def available(self, net_id: int, w_class: int) -> np.ndarray:
        ptr = self._require_open()
        wc = int(w_class)
        if wc < 0 or wc > self.K:
            raise ValueError(f"w_class={wc} out of bounds [0, {self.K}]")
        sz = self.N if wc == self.K else self.M
        out = np.empty(sz, dtype=np.uint8)
        self._lib.rt_available(ptr, int(net_id), wc, out.ctypes.data)
        return out

    def route_branch(
        self,
        net_id: int,
        starts: np.ndarray,
        target: int,
        base_w: int,
        wide_w: int,
        layer_mask: int,
        present: float,
        layer_costs: Sequence[float],
        hf: float,
        via_cost: float,
        own_vias: np.ndarray,
        turn_cost: float = 2.2,
        phys_cost: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ptr = self._require_open()
        bw, ww, tgt = int(base_w), int(wide_w), int(target)
        if bw < 0 or bw >= self.K or ww < 0 or ww >= self.K:
            raise ValueError(f"base_w={bw}, wide_w={ww} must be in [0, {self.K - 1}]")
        if tgt < 0 or tgt >= self.M:
            raise ValueError(f"target={tgt} out of bounds [0, {self.M})")
        lc_a = np.ascontiguousarray(layer_costs, dtype=np.float32).ravel()
        if lc_a.size != self.L:
            raise ValueError(f"layer_costs length ({lc_a.size}) != L ({self.L})")
        st_a = np.ascontiguousarray(starts, dtype=np.int32).ravel()
        if st_a.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        if int(st_a.min()) < 0 or int(st_a.max()) >= self.M:
            raise ValueError(f"starts node index out of bounds [0, {self.M})")
        ov_a = np.ascontiguousarray(own_vias, dtype=np.int32).ravel()
        if ov_a.size > 0 and (int(ov_a.min()) < 0 or int(ov_a.max()) >= self.M):
            raise ValueError(f"own_vias index out of bounds [0, {self.M})")
        pc_ptr = 0
        pc_a = None
        if phys_cost is not None:
            pc_a = np.ascontiguousarray(phys_cost, dtype=np.float32).ravel()
            if pc_a.size != self.M:
                raise ValueError(f"phys_cost size ({pc_a.size}) != M ({self.M})")
            pc_ptr = pc_a.ctypes.data
        u_mask = int(layer_mask) & 0xFFFFFFFF
        r = int(self._lib.rt_route_branch(
            ptr, int(net_id), st_a.ctypes.data, int(st_a.size), tgt,
            bw, ww, ct.c_uint32(u_mask), ct.c_float(present),
            lc_a.ctypes.data, ct.c_float(turn_cost), ct.c_float(hf), ct.c_float(via_cost),
            ov_a.ctypes.data, int(ov_a.size), pc_ptr,
            self._out_n.ctypes.data, self._out_w.ctypes.data, self.M,
        ))
        if r < 0:
            raise RuntimeError(f"rt_route_branch failed with error code {r}")
        if r == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return self._out_n[:r].copy(), self._out_w[:r].copy()

    def route_plane_drop(
        self,
        net_id: int,
        start: int,
        base_w: int,
        present: float,
        layer_costs: Sequence[float],
        via_cost: float,
        own_vias: np.ndarray,
        target_mask: Optional[np.ndarray] = None,
        turn_cost: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        ptr = self._require_open()
        bw, st = int(base_w), int(start)
        if bw < 0 or bw >= self.K:
            raise ValueError(f"base_w={bw} must be in [0, {self.K - 1}]")
        if st < 0 or st >= self.M:
            raise ValueError(f"start={st} out of bounds [0, {self.M})")
        lc_a = np.ascontiguousarray(layer_costs, dtype=np.float32).ravel()
        if lc_a.size != self.L:
            raise ValueError(f"layer_costs length ({lc_a.size}) != L ({self.L})")
        ov_a = np.ascontiguousarray(own_vias, dtype=np.int32).ravel()
        if ov_a.size > 0 and (int(ov_a.min()) < 0 or int(ov_a.max()) >= self.M):
            raise ValueError(f"own_vias index out of bounds [0, {self.M})")
        tm_ptr = 0
        tm_a = None
        if target_mask is not None:
            tm_a = np.ascontiguousarray(target_mask, dtype=np.uint8).ravel()
            if tm_a.size != self.M:
                raise ValueError(f"target_mask size ({tm_a.size}) != M ({self.M})")
            tm_ptr = tm_a.ctypes.data
        out_via = ct.c_int(-1)
        r = int(self._lib.rt_route_plane_drop(
            ptr, int(net_id), st, bw, ct.c_float(present),
            lc_a.ctypes.data, ct.c_float(turn_cost), ct.c_float(via_cost),
            ov_a.ctypes.data, int(ov_a.size), tm_ptr,
            self._out_n.ctypes.data, self._out_w.ctypes.data, self.M, ct.byref(out_via),
        ))
        if r < 0:
            raise RuntimeError(f"rt_route_plane_drop failed with error code {r}")
        if r == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), -1
        return self._out_n[:r].copy(), self._out_w[:r].copy(), int(out_via.value)
