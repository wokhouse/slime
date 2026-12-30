<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/slime-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/slime-logo-light.svg">
    <img alt="slime" src="assets/slime-logo-light.svg" width="300">
  </picture>
</h1>

**Biomimetic PCB floorplanning and trace routing.**

`slime` places components and routes multi-layer KiCad 10 boards. Prior sequential routers rely on tracing one net at a time, which allows early tracks to block later ones. However, `slime` solves a *Physarum* (slime-mold) flow field across every net together. A C router traces copper paths from that field. A Shapely straightener snaps every segment to `0°/45°/90°`, and `kicad-cli pcb drc` checks the board. You can fabricate the boards `slime` outputs without manual trace cleanup.

<p align="center">
  <img src="assets/hero-arteries-to-copper-dark.png" alt="Dark-mode ggplot2 plot of CUDA 2-layer Physarum flow field, emitted 0/45/90 F.Cu copper, and B.Cu ground plane on a 54 mm circular 2-layer PCB" width="100%">
</p>

> We tested a circular 54 mm 2-layer board with 75 SMT parts, 62 nets, four M3 holes, and an antenna keepout. The CUDA *Physarum* guide ran in **99.5 ms**, and the `80 µm` C router reached **0 conflicts in 6.26 s** across 22 iterations. The board holds **1,709** pure `0°/45°/90°` segments with `0.000°` angle error. KiCad 10 DRC reports **0 violations, 0 unconnected nets, and 0 schematic parity errors**. The copper pours refill identically on every run.

## How `slime` routes boards you can fabricate

Prior maze routers rely on ordering nets one by one, so early routes claim shared channels before later nets run. However, `slime` solves Kirchhoff's Laplacian across all $K$ nets together (`L(D)P = S`) and updates edge conductance `D` from total flux. Because the solver runs on the active copper grid, circular outlines, mounting holes, and antenna keepouts shape the flow before routing starts.

`slime plan` lowers the board (and any sibling `.kicad_sch` schematic) into a typed **Pin-Relation IR** (`flying_cap`, `hot_loop`, `esd_guard`, `decouples`, `rc_snubber`, `resistor_ladder`, `series_inline`, `diff_pair`, `bus_bundle`, and directed `power_stage`). Instead of flat netlist rings and Voronoi territories, it solves an active-device Laplacian with per-IC local passive-area halos, orients ICs by cyclic pin-edge uncrossing, protects fine-pitch QFN signal rows with a signal-only escape porosity field (while letting bypass and flying caps hug their exact pads), packs relation-priority `0°/45°/90°` micro-cells, and refines hotspots with C++20 CG-ALNS and *Physarum* feedback.

The *Physarum* field guides the router, and discrete rules keep the board within fab limits. The C router (`slime/route/kernel.c`) enforces clearances, via rules, and per-pad overrides. `slime/route/straighten.py` miters pad escapes to exact `0°/45°/90°` and moves small trace jogs out of tight corners. The pipeline then stitches ground islands with vias and runs `kicad-cli pcb drc`.

<p align="center">
  <img src="assets/physarum-evolution.png" alt="Physarum conductance adapting from diffuse foam to converged arteries over 14 iterations" width="100%">
</p>

## Pipeline steps

1. `slime plan` extracts typed pin-to-pin relations (`slime.schematic`, `slime.relations`), spreads active ICs with local passive-area halos, computes signal-only QFN escape porosity, packs relation-priority octilinear micro-cells, and refines placement with C++20 local search (`slime.engine`, `SL01`/`SL02`, pluggable hooks in `slime/plugins/`).
2. `slime.route.physarum` solves the 2-layer *Physarum* conductance field locally with SciPy sparse LU, or remotely on CUDA over TCP.
3. `slime route` runs the `80 µm` C router with the *Physarum* cost map, straightens tracks to `0°/45°/90°`, stitches ground planes, and runs KiCad 10 DRC.

## Shrinking board size benchmark

We tested a 27-part circuit (PMIC, MCU, and audio amp with a central keepout) across five board sizes and two random seeds. Placing and routing together with *Physarum* kept **0 overlaps and 0 nets left unrouted** down to **29.5 × 21.0 mm**. That shrinks the board area by 53 percent. At the baseline `44 × 30 mm` board size, *Physarum* guidance cut copper area by 49 percent (`108.3 → 55.6 mm²`). It also shortened the critical loop by 55 percent (`151.3 → 67.5 mm`).

<p align="center">
  <img src="assets/ggplot-envelope-benchmark.png" alt="Dark-mode ggplot2 plot of routed copper area and critical loop length across smaller boards over 40 trials" width="100%">
</p>

<p align="center">
  <img src="assets/shrinking-envelopes.png" alt="Dark-mode ggplot2 plot of the same 27-part circuit placed and routed from 44x30 mm down to 29.5x21.0 mm with zero overlaps" width="100%">
</p>

At the tightest `29.5 × 21.0 mm` board size, the uniform baseline stalled at 1,327 to 2,707 ms with 323 to 349 overlaps. Balanced *Physarum* finished with 0 overlaps in 319 to 352 ms.

<p align="center">
  <img src="assets/ggplot-route-speed.png" alt="Dark-mode ggplot2 plot of routing wall time across smaller boards over 40 trials" width="100%">
</p>

## Speed and measured results

You run `slime` locally on CPU by default through `libslime.so` (C++20/OpenMP), `libslime_route.so` (`-O3` C), and SciPy sparse LU. You can point `SLIME_SOLVER_REMOTE` at `slime_server` on a LAN or VPN host to offload *Physarum* solves to CUDA.

<p align="center">
  <img src="assets/ggplot-gpu-scaling.png" alt="Dark-mode ggplot2 plot of RTX 4090 batched CUDA Physarum solve time per board across batch sizes" width="100%">
</p>

On an RTX 4090 (`sm_89`, 72 MB L2), batched CUDA solves dropped from 0.952 ms per board at `B = 16` to 0.296 ms at `B = 64`. Peak throughput reached **0.282 ms per board** at `B = 128` (36.04 ms total, ~60 MB working set inside L2). At `B = 256`, the working set spilled past L2 into GDDR6X, and per-board time rose to 0.554 ms (141.73 ms total).

| Stage | Board / Workload | Measured Time | Backend |
|---|---|---:|---|
| `slime plan` (Pin-Relation IR) | 54 mm `WT-54v2`, 89 movable parts (4 seeds) | **456.9 ms** | C++20/OpenMP (`libslime.so`, `SL02`) |
| `slime plan` | 27-part circuit (`44×30 mm`) | **174–278 ms** | C++20/OpenMP (`libslime.so`) |
| 2-layer *Physarum* (single) | 54 mm PCB, 5,796 nodes × 62 nets | **99.5 ms** | RTX 4090 CUDA (incl. LAN RPC) |
| 2-layer *Physarum* (`B = 128`) | 128 boards in parallel (~60 MB) | **0.282 ms / board** | RTX 4090 CUDA (in L2 cache) |
| `80 µm` C route + DRC | 54 mm 75-SMT 2L board (22 iters) | **6.26 s** | Single-threaded C kernel |
| `straighten.py` audit | 1,709 routed segments (54 mm board) | **0 non-oct (0.000°)** | Shapely `0°/45°/90°` pass |

## Hardware example

<p align="center">
  <img src="assets/showcase-54mm-3d.png" alt="Populated 54 mm circular 2-layer whale-talkie WT-54v2 PCB placed and routed end to end by slime" width="100%">
</p>

We placed and routed a 54 mm 2-layer ESP32 + WM8904 audio pendant ([whale-talkie `WT-54v2`](https://github.com/wokhouse/whale-talkie/tree/main/whale-talkie-54mm-slime-v2)) end to end with `slime` (including the `made with slime` silkscreen badge on the back edge and icon on the front). The board carries 99 SMT parts (38 unique SKUs, octilinear 45° passives), two M3 mounting holes, a lanyard cutout, flush edge wire-wrap NTC pads, and a clean chord-trimmed antenna keepout. The router converged in 45.9 s with KiCad 10 DRC reporting 0 violations, 0 unconnected nets, and 0 schematic parity errors across 1,243.1 mm of copper, 1,285 pure `0°/45°/90°` segments (`0.000°` max angle error), 144 signal / 142 ground `0.50/0.30 mm` vias, and a 96.4% continuous `1,583.8 mm²` `B.Cu` ground plane.

## Quick start (local)

You need Python 3.11 or later, KiCad 10 (`kicad-cli` and `pcbnew`), `numpy`, `scipy`, `shapely`, and a C/C++20 compiler (`g++`, `clang`, or `zig cc`).

```bash
# Create venv inheriting system KiCad pcbnew bindings and install slime (pyproject.toml)
uv venv --system-site-packages --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python -e .
# Or with standard pip (pass `--seed` so `.venv/bin/pip` is installed):
# uv venv --seed --system-site-packages --python /usr/bin/python3 .venv
# .venv/bin/pip install -e .

# Build native C++20 shared library (plus optional CUDA slime_server) and run C++ tests
make -C slime/cpp all test

# Place an unrouted KiCad 10 board (auto-loads sibling .kicad_sch for SL02 pin-relation hints, or pass --schematic)
.venv/bin/slime plan board.kicad_pcb -o /tmp/slime-plan --angle-mode octilinear

# Route a KiCad 10 board with Physarum guidance + pure 0/45/90 straightening + KiCad DRC
.venv/bin/slime route board.kicad_pcb -o /tmp/slime-route

# Run Python unit test suites
.venv/bin/slime selftest
.venv/bin/python -B -m slime.route selftest
```

## Drop-in compatibility & KiCad 9/10/11 plugin

Install `slime-pcb` (`pip install -e .`) to expose `slime`, `slime-freerouting`, and `slime-serve` alongside existing KiCad and autorouter toolchains.

- **`slime-freerouting` / `slime freerouting`** — Drop-in Freerouting CLI shim supporting Specctra `.dsn`/`.ses`, `tscircuit` `SimpleRouteJson`, and native `.kicad_pcb` inputs, plus `--feature_flags.load_adjacent_files=true` (auto-loading `.kicad_pro`/`.kicad_pcb`/`.kicad_dru`/`.rules`), `--slime.stitch-gnd`, `-drc`, and `--router.result_json`.
  ```bash
  slime-freerouting -de board.dsn -do board.ses --feature_flags.load_adjacent_files=true --slime.stitch-gnd -drc drc.json --router.result_json result.json
  ```
- **`slime serve` / `slime-serve`** — Runs a local HTTP server (`--host 127.0.0.1 --port 37864` by default) implementing the Freerouting REST API v1 (`/v1/*` with SSE streaming and OpenAPI 3.0.3), `tscircuit` `/autorouting/*` `SimpleRouteJson` endpoints, and MCP JSON-RPC at `POST /v1/mcp` (`slime_route`, `slime_place`, `slime_build`, `slime_drc`, `slime_audit`, `slime_status`). Auth fails closed unless `--api-key` / `SLIME_API_KEY` is provided or `--no-auth` is explicitly passed on loopback.
  ```bash
  slime serve --host 127.0.0.1 --port 37864 --no-auth
  ```
- **`slime daemon`** — Runs a bidirectional UTF-8 NDJSON stdio daemon for headless integration, progress streaming, and cooperative cancellation.
- **`integrations/kicad/`** — Pure-IPC KiCad 9/10/11 plugin (`kicad-python` / `kipy`, install optional extra `.[ipc]`) exposing one-click **Autoroute**, **Floorplan**, and **Place & Route** actions with single-commit atomic undo. Build and validate the PCM v2 package with:
  ```bash
  python3 integrations/kicad/build_pcm_zip.py
  ```

## Board silkscreen badge

Drop the `1:1 mm` KiCad Newstroke silkscreen badge (`15.79 × 3.52 mm`, pure vector paths with no font dependencies) onto your boards:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/slime-made-badge-white.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/slime-made-badge.svg">
    <img alt="made with slime — wokhouse/slime" src="assets/slime-made-badge.svg" width="260">
  </picture>
</p>

- Dark ink (`#14171A`): [`assets/slime-made-badge.svg`](assets/slime-made-badge.svg)
- White ink (`#FFFFFF`): [`assets/slime-made-badge-white.svg`](assets/slime-made-badge-white.svg)
- Standalone brand marks: [`assets/slime-icon.svg`](assets/slime-icon.svg), [`assets/slime-favicon.svg`](assets/slime-favicon.svg), [`assets/slime-icon-mono.svg`](assets/slime-icon-mono.svg)

## Optional network offload (compute & 3D rendering)

`slime` runs locally on CPU by default. If you have a faster multi-core or CUDA GPU workstation on your LAN or VPN, you can offload heavy steps over the network:

1. Remote C++20 / CUDA `slime_server`:
   - Build and start the TCP server bound to loopback by default (`make -C slime/cpp all && ./slime/cpp/slime_server 127.0.0.1 8741`); if offloading across a private VPN or trusted LAN, pass your VPN/LAN interface address instead of `127.0.0.1` (the binary solver protocol does not authenticate clients). Or sync, build, deploy, and smoke-test from your client with:
     ```bash
     SLIME_REMOTE_HOST=<gpu-host> bash slime/cpp/build_and_deploy.sh
     ```
   - Point your client at the worker via `SLIME_SOLVER_REMOTE=<gpu-host>:8741` (or `--remote <gpu-host>:8741`). If the worker does not respond, `slime` falls back to local `libslime.so` and SciPy.
2. Optional networked 3D catalog rendering (`slime render`):
   - 3D rendering is optional and is not needed for placement, routing, or DRC.
   - When invoked, `slime render` prepares the board geometry locally inside a `bwrap` sandbox (using `kicad-cli` and the bundle at `SLIME_SEXYRENDR_BUNDLE`) and invokes the launcher at `SLIME_CATALOG_LAUNCHER` (default `~/bin/pcb-catalog`). That launcher runs local GPU Blender/Cycles directly or copies the prepared scene over SSH to a networked GPU box and pulls the rendered PNGs back.

## Fieldplace (legacy placement benchmark)

Use `fieldplace` to compare local compaction and bounded placement policies on an unrouted KiCad board. It returns one JSON proposal to stdout without editing the board. See [REPORT.md](REPORT.md) for the historical benchmark comparison.

```bash
.venv/bin/python -B -m fieldplace <board.kicad_pcb> <policy.json>
.venv/bin/python -B -m pytest -q tests
```

Use `--local-only` to omit Backplane, or `--bp PATH` to select another `bp-placement` executable. The output uses absolute integer nanometres in KiCad's front view and angles in KiCad degrees. Exit 0 means at least one candidate passed the placement checks; exit 2 means none passed; exit 1 means an input or runtime error.
