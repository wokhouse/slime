<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/slime-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/slime-logo-light.svg">
    <img alt="slime" src="assets/slime-logo-light.svg" width="300">
  </picture>
</h1>

Physarum (slime-mold) multi-commodity vascular PCB floorplanner, C++20/CUDA multi-layer KiCad 10 router, and exact `0°/45°/90°` octilinear straightener.

## What's inside

- **Placement (`slime plan`, `slime.engine`, `slime.onion`):** Onion-Skin concentric Power-Diagram floorplanner + C++20/OpenMP route-aware solver (`libslime.so`) with Anderson-accelerated optimal transport, CRISP pin-escape porosity, 1-layer *Physarum* vascular guidance, wide-rail decoupling parent binding, `45°` octilinear rim alignment, and pluggable Python hooks (`slime/plugins/`).
- **Routing (`slime route`, `slime.route`):** 2-layer multi-commodity *Physarum* global flow guide (local SciPy sparse LU or optional CUDA offload) biasing a C negotiated multi-layer KiCad 10 router (`slime/route/kernel.c`), followed by exact Shapely `0°/45°/90°` pad-escape mitering, mid-line jog pushing (`slime/route/straighten.py`), copper-pour refill, and `kicad-cli pcb drc`.
- **Optional 3D rendering (`slime render`, `slime.render`):** Sandboxed KiCad/SexyRendr scene preparation dispatching to an external local or SSH-networked GPU Blender/Cycles launcher when installed.

## Quick start (local)

Requires Python 3.11+, KiCad 10 (`kicad-cli` and `pcbnew`), `numpy`, `scipy`, `shapely`, and a C/C++20 compiler (`g++`, `clang`, or `zig cc`).

```bash
# Create venv inheriting system KiCad pcbnew bindings
uv venv --system-site-packages --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Build native C++20 shared library (and optional CUDA slime_server if nvcc is installed)
make -C slime/cpp all

# Place an unrouted KiCad 10 board
.venv/bin/python -B -m slime plan board.kicad_pcb -o /tmp/slime-plan --angle-mode octilinear

# Route a KiCad 10 board with Physarum guidance + pure 0/45/90 straightening + KiCad DRC
.venv/bin/python -B -m slime route board.kicad_pcb -o /tmp/slime-route

# Run unit test suites
.venv/bin/python -B -m slime selftest
.venv/bin/python -B -m slime.route selftest
```

## Optional network offload (compute & 3D rendering)

Everything in `slime` runs locally on CPU by default. If you have a faster multi-core or CUDA GPU workstation on your LAN/VPN, you can optionally offload heavy steps over the network:

1. **Remote C++20 / CUDA `slime_server`:**
   - Build and start the TCP server on the remote machine (`make -C slime/cpp all && ./slime/cpp/slime_server 0.0.0.0 8741`), or sync, build, deploy, and smoke-test from your client with:
     ```bash
     SLIME_REMOTE_HOST=<gpu-host> bash slime/cpp/build_and_deploy.sh
     ```
   - Point any client invocation at the worker via `SLIME_SOLVER_REMOTE=<gpu-host>:8741` (or `--remote <gpu-host>:8741`). If the server is unreachable, `slime` automatically falls back to local `libslime.so` / SciPy.
2. **Optional networked 3D catalog rendering (`slime render`):**
   - 3D rendering is optional and not needed for placement, routing, or DRC.
   - When invoked, `slime render` prepares the board geometry locally inside a `bwrap` sandbox (using `kicad-cli` and the bundle at `SLIME_SEXYRENDR_BUNDLE`) and invokes the launcher at `SLIME_CATALOG_LAUNCHER` (default `~/bin/pcb-catalog`). That launcher can either run local GPU Blender/Cycles directly or copy the prepared scene over SSH to a networked GPU box and pull the rendered PNGs back.

## Fieldplace (legacy placement benchmark)

Use `fieldplace` to compare local compaction and bounded placement policies on an unrouted KiCad board. It returns one JSON proposal to stdout without editing the board. See [REPORT.md](REPORT.md) for the historical benchmark comparison.

```bash
.venv/bin/python -B -m fieldplace <board.kicad_pcb> <policy.json>
.venv/bin/python -B -m pytest -q tests
```

Use `--local-only` to omit Backplane, or `--bp PATH` to select another `bp-placement` executable. The output uses absolute integer nanometres in KiCad's front view and angles in KiCad degrees. Exit 0 means at least one candidate passed the placement checks; exit 2 means none passed; exit 1 means an input or runtime error.
