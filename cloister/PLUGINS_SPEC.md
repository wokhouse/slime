# Pluggable Default RouteFlow Architecture Contract

Shared target directory: `/home/fungj/projects/pcb-placer/cloister/`

## Worker A owns: `kicad_io.py`, `overrides.py`, `test_kicad_overrides.py`

### `cloister/kicad_io.py`
- `load_kicad_board(pcb_path: str | Path, face: str = "F", *, edge_inset_mm: float = 0.5, gap_mm: float = 0.25, copper_gap_mm: float = 0.15, fix_locked: bool = True, fix_connectors: bool = True, fix_mounting: bool = True, allow_routed: bool = False, include_opposite_anchors: bool = True) -> BoardSpec`
  - Reads KiCad 10 `.kicad_pcb` via `pcbnew.LoadBoard` (read-only; never modifies input).
  - Extracts `Edge.Cuts` polygon (with cutouts/holes), `allowed_poly = edge_poly.buffer(-edge_inset_mm * NM, join_style="mitre")` (fallback to `edge_poly` if inset empties a tiny board).
  - Extracts footprints on `face`: primary courtyard (`F_CrtYd`/`B_CrtYd`, falling back to transformed pad/body union if courtyard absent), pad polygons (`TransformShapeToPolygon` + `Unfracture()`), fab layer, native locks (`IsLocked()` or locked pad or parent group).
  - Auto-fixes connectors (`J*`, `P*`, `CON*`, `USB*`), switches/buttons (`SW*`, `BTN*`), mounting holes (`H*`, `MH*`), testpoints (`TP*`), fiducials (`FID*`) when `fix_connectors`/`fix_mounting` is True.
  - Adds opposite-face multi-pin footprints (`>=3` pads) as fixed zero-courtyard virtual `OPP_<ref>` parts (not in static obstacles!) when `include_opposite_anchors=True` so cross-face nets attract parts over their mates.
  - Extracts rule areas (`GetIsRuleArea()` with `DoNotAllowPads` or `DoNotAllowFootprints`) and through-hole drills on non-movable parts as `ObstacleSpec`.
  - Builds `NetSpec` list with automatic tier inference:
    - Tier 1 (weight 16.0): `SW`, `LX`, `BST`, `BOOT`, `ANT`, `RF`, `XTAL`, `OSC`, `USB_D`, `DP`/`DM`, or 2-3 pin non-GND nets touching an IC + cap/inductor.
    - Tier 2 (weight 10.0): `VBUS`, `VBAT`, `VDD`, `VCC`, `3V3`, `5V`, `I2S`, `SPI`, `I2C`, `SDA`, `SCL`, `CLK`, `MCLK`, `BCLK`, `HP_`, `DAC`, `AMP`, differential `_P`/`_N`.
    - Tier 3 (weight 4.0): ordinary signals (`GND` weight 1.0, tier 3).
- `apply_poses_to_kicad(src_pcb_path: str | Path, dst_pcb_path: str | Path, poses: Mapping[str, Pose], *, copy_project_files: bool = True) -> Path`
  - Never modifies `src_pcb_path`! Refuses if `dst_pcb_path.resolve() == src_pcb_path.resolve()`.
  - Copies `src_pcb_path` (and sibling `.kicad_pro`/`.kicad_dru` when `copy_project_files=True` and dst is in a different dir) to `dst_pcb_path`, applies exact integer-nm `SetPosition(VECTOR2I(q.x_nm, q.y_nm))` and `SetOrientationDegrees(q.ang_deg)` for every ref in `poses` (skipping `OPP_*` virtual parts), saves via `SaveBoard`, and verifies reloaded positions match within 1 nm.
- `save_poses_json(path: str | Path, poses: Mapping[str, Pose]) -> Path` and `load_poses_json(path: str | Path) -> dict[str, Pose]`
  - Exact lossless JSON format: `{"ref": {"x_nm": int, "y_nm": int, "x_mm": float, "y_mm": float, "ang_deg": float}}` (reads `x_nm`/`y_nm` when present, falling back to `round(x_mm * NM)`).

### `cloister/overrides.py`
- `@dataclass class BoardOverrides`:
  - `fix_parts: list[str]`
  - `unfix_parts: list[str]`
  - `pin_poses: dict[str, list[float]]` (`[x_mm, y_mm, ang_deg]`; pins part as fixed at that exact pose)
  - `nudge_mm: dict[str, list[float]]` (`[dx_mm, dy_mm, dang_deg]`; nudges relative to warm pose or native pose and pins as fixed)
  - `allowed_angles: dict[str, list[float]]`
  - `explicit_nuclei: list[str]`
  - `rigid_couples: list[list[str]]`
  - `net_weights: dict[str, float]`
  - `net_tiers: dict[str, int]`
  - `extra_keepouts: list[dict[str, Any]]` (`{"id": str, "x0_mm": float, "y0_mm": float, "x1_mm": float, "y1_mm": float, "gap_mm": float, "kind": str}`)
  - `dirty_parts: list[str]` (when non-empty + `warm_poses` provided, triggers incremental mode!)
  - `solver: dict[str, Any]` (overrides fields on `RouteFlowConfig`, e.g. `seeds`, `angle_mode`, `alns_budget_ms`, `porosity_strength`, `detour_grid_mm`, `remote_url`)
  - `hooks: list[str]` (plugin names from `cloister/plugins/` or filesystem `.py` paths)
  - `disable_default_hooks: bool = False`
  - Methods: `from_dict(d)`, `to_dict()`, `load(path)`, `save(path)`.
- `apply_overrides(spec: BoardSpec, config: RouteFlowConfig, overrides: BoardOverrides, *, warm_poses: Mapping[str, Pose] | None = None) -> tuple[BoardSpec, RouteFlowConfig, dict[str, Pose] | None]`
  - Returns a fresh non-mutated copy of `BoardSpec`, updated `RouteFlowConfig`, and updated `warm_poses` (applying `pin_poses` and `nudge_mm` cleanly into both `BoardSpec` fixed parts and `warm_poses`, updating `explicit_nuclei`/`explicit_couples`/`dirty_parts`, net weights/tiers, extra keepouts, and solver knobs).
- `diagnose_result(spec: BoardSpec, result: RouteFlowResult, *, top_k: int = 5) -> dict[str, Any]`
  - Returns clean JSON-serializable report:
    - `ok: bool` (`hard_ok` and `unroutable_count == 0` and `overlap_cells == 0`)
    - `summary`: `hard_ok`, `hard_error`, `backend`, `runtime_ms`, `seed_used`, `alns_accepted`, `weighted_hpwl_mm`, `local_loop_mm`, `crossings`, `unroutable_count`, `overlap_cells`, `total_vias`, `worst_detour_ratio`, `mean_detour_ratio`, `stage_timings_ms`
    - `trouble_branches`: top-K branches ordered by `(not found, detour_ratio desc, via_count desc)` with `branch_id`, `found`, `detour_ratio`, `via_count`, `straight_mm`, `length_mm`
    - `tight_clearances`: top-K tightest movable-part courtyard clearances (`ref_a`, `ref_b`, `gap_mm`, `required_mm`, `margin_mm`)
    - `suggested_dirty_parts`: list of movable refs tied to trouble branches or tight margins
    - `starter_overrides`: valid `BoardOverrides.to_dict()` pre-populated with `dirty_parts` and comments/hints so editing is trivial!

## Worker B owns: `plugins/__init__.py`, `plugins/defaults.json`, `plugins/rf_keepout_guard.py`, `plugins/bus_corridor_polish.py`, `pipeline.py`, `test_plugins_pipeline.py`

### `cloister/plugins/__init__.py`
- `@dataclass class HookContext`: `board_path: Path | None`, `out_dir: Path | None`, `overrides: BoardOverrides | None`, `notes: list[str]`
- `class RouteFlowPlugin`:
  - `name: str`
  - `description: str`
  - `def pre_condition(self, spec: BoardSpec, config: RouteFlowConfig, ctx: HookContext) -> tuple[BoardSpec, RouteFlowConfig]`
  - `def post_solve(self, spec: BoardSpec, result: RouteFlowResult, ctx: HookContext) -> RouteFlowResult`
  - `def rank_key(self, spec: BoardSpec, result: RouteFlowResult) -> tuple | None`
- Also supports plain module-level functions (`NAME`, `DESCRIPTION`, `pre_condition`, `post_solve`, `rank_key`) wrapped automatically into a `RouteFlowPlugin` adapter so writing a one-off board tweak `.py` file takes 10 lines!
- Functions:
  - `list_plugins() -> list[dict[str, Any]]` (built-in plugins in `cloister/plugins/*.py` + whether enabled in `defaults.json`)
  - `load_plugin(name_or_path: str | Path) -> RouteFlowPlugin` (resolves built-in name or arbitrary `.py` file path)
  - `load_active_plugins(hook_specs: Sequence[str] = (), *, include_defaults: bool = True) -> list[RouteFlowPlugin]`
  - `promote_plugin(src_path: str | Path, *, name: str | None = None, enable_default: bool = False, run_selftest: bool = True) -> dict[str, Any]`
    - Validates `src_path` loads as a valid `RouteFlowPlugin` (rejects invalid names/syntax/empty hooks).
    - Atomically installs to `cloister/plugins/<name>.py` (backing up prior file + `defaults.json`), updates `defaults.json` if `enable_default=True`, runs `python -B -m cloister selftest` if `run_selftest=True`, and **rolls back cleanly** if selftest fails!
  - `set_default_plugins(names: Sequence[str]) -> list[str]`

### Built-in plugins
- `cloister/plugins/rf_keepout_guard.py`: boosts RF/antenna/crystal nets (`ANT`, `RF`, `XTAL`, `OSC`, `CLK_32K`) to Tier 1 with higher weight (`>= 20.0`) in `pre_condition`.
- `cloister/plugins/bus_corridor_polish.py`: in `post_solve`, if any branch has `not found`, `overlap_cells > 0`, or `detour_ratio > 1.25`, identifies the movable refs touching the worst branches and runs one bounded `solve_routeflow_incremental` repair pass (accepting ONLY if `hard_ok` and strictly better Pareto rank!).
- `cloister/plugins/defaults.json`: `{"enabled": ["rf_keepout_guard", "bus_corridor_polish"]}`

### `cloister/pipeline.py`
- `@dataclass class PlanArtifacts`:
  - `result: RouteFlowResult`
  - `report: dict[str, Any]`
  - `placed_pcb: Path | None`
  - `poses_json: Path | None`
  - `report_json: Path | None`
  - `overrides_json: Path | None`
  - `active_hooks: list[str]`
- `plan_board(source: str | Path | BoardSpec, *, out_dir: str | Path | None = None, face: str = "F", overrides: BoardOverrides | str | Path | None = None, warm_poses: Mapping[str, Pose] | str | Path | None = None, hooks: Sequence[str] = (), disable_default_hooks: bool = False, config: RouteFlowConfig | None = None, remote_url: str | None = None, verify: bool = True) -> PlanArtifacts`
  - Zero-friction default entry point!
  - Accepts either a `.kicad_pcb` path (loaded via `load_kicad_board`) OR an in-memory `BoardSpec`.
  - Applies `overrides` -> loads active hooks (defaults + `overrides.hooks` + `hooks`) -> runs `pre_condition` hooks -> runs `solve_routeflow_incremental` if `dirty_parts` and `warm_poses` are set, else `solve_routeflow_portfolio` -> runs `post_solve` hooks -> runs Shapely `verify_hard_geometry` when `verify=True` -> builds `diagnose_result` report.
  - If `out_dir` is provided, writes `<stem>.placed.kicad_pcb` (when `source` is a `.kicad_pcb`), `poses.json`, `report.json`, and `overrides.json` (only writing starter `overrides.json` if none existed at that path so we never clobber user edits!).
