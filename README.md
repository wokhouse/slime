# slime

Physarum (slime-mold) multi-commodity vascular PCB placement, C/CUDA-accelerated routing, and KiCad 10 verification engine.

## Quick start

```bash
cd /home/fungj/projects/slime
# Placement (C++20 / Onion-Skin + Physarum vascular porosity, Bing Bong offload)
.venv/bin/python -B -m slime plan board.kicad_pcb -o /tmp/slime-plan --angle-mode octilinear

# Routing (2-layer multi-commodity Physarum on RTX 4090 CUDA + 80 um C negotiated router + 0/45/90 straightener + KiCad DRC)
.venv/bin/python -B -m slime route board.kicad_pcb -o /tmp/slime-route

# Photorealistic 3D catalog render (Bing Bong RTX 4090 OptiX)
.venv/bin/python -B -m slime render board.kicad_pcb -o /tmp/slime-render

# Rebuild C++20 libslime.so + CUDA sm_89 slime_server on Bing Bong and verify LAN RPC
bash slime/cpp/build_and_deploy.sh

# Full unit test suites
.venv/bin/python -B -m slime selftest
.venv/bin/python -B -m slime.route selftest
```

## Fieldplace (legacy placement benchmark)

Use Fieldplace to compare placements on an unrouted KiCad board. It returns one JSON proposal to stdout. It does not edit the board. The [comparison](REPORT.md) shows where the global search helps and where the local search wins.

### Run it here

```bash
cd /home/fungj/projects/slime
.venv/bin/python -B -m fieldplace private/results/control/order.kicad_pcb private/results/control/order.json
```

Use `--local-only` to omit Backplane. Use `--bp PATH` to select another local `bp-placement` executable. If the binary is absent or reports an error, the JSON identifies the fallback. Check `backplane`, `winner`, `reports`, `board_sha256` and `policy_sha256` before you use the result. Exit 0 means at least one candidate passed the placement checks. Exit 2 means none passed and `poses` is null. Exit 1 means an input or runtime error.

The output uses absolute integer nanometres in KiCad's front view. It reports angles in KiCad degrees. The back coordinates are not a mirrored rear view. All candidates retain their original faces and angles. The winner can be the input itself.

## Supply a policy

Make a JSON file for the exact board revision. [This control](private/results/control/order.json) shows the minimum useful fields. You can use `fieldplace.board.read(path)` to inspect the pad keys and net names. `private/results/check48/policy.json` is a board-specific example. Do not apply it to any other revision.

```json
{
  "movable": ["C1", "C2"],
  "clearance_mm": 0.2,
  "edge_mm": 0.25,
  "travel_mm": {"C1": [20, 2], "C2": [20, 2]},
  "links": [
    {"a": "J1.1", "b": "C2.1", "net": "LEFT", "kind": "signal", "growth_mm": 0},
    {"a": "J2.1", "b": "C1.1", "net": "RIGHT", "kind": "local", "weight": 2}
  ]
}
```

- Only `movable` parts may move. Unlisted parts stay fixed. A native lock or parent group blocks a move. Keep connectors, edge controls and mechanical datums fixed unless the design permits a move.
- Give each link its exact scoped net and two physical pins. For duplicate numbers, use `REF.NUMBER#INDEX` with the zero-based index in KiCad's native pad list. The indices include unnumbered pads. Do not rebuild the link list between trials.
- Use `cap_mm` for an absolute hard distance limit or `growth_mm` for the permitted increase from the input. Do not use both. `target_mm` and positive `weight` affect the score only. The default weight is 1. A positive target adds a penalty for distance above the target. Use `signal` or `local` for separate totals.
- Set both `clearance_mm` and `edge_mm` explicitly. Omission means zero, not a fabrication default. `setbacks_mm` overrides the edge distance per reference. `pair_clearances_mm` accepts `[ref1, ref2, gap]` entries. Use exceptions only for documented clearances. `overhang` may list fixed parts only.
- Set `travel_mm` per reference to the two absolute displacement limits for X and Y. Otherwise local search uses a 2 mm window per axis, but the global proposal has no travel limit. Specify both limits when travel is a hard rule.
- Use `groups` for disjoint arrays of references. The first entry is each group's datum. `flex_mm` caps each member's motion relative to its datum on either axis. Set it to 0 for a rigid member. `rows` accepts `["x", ["C1", "C2"]]` to preserve X offsets, or `"y"` for Y. `extent_ratio` caps the sum of the width and height ratios to the input group on each face. The original ratio sum is 2.
- Add `reserves` for insertion paths, screw heads, vents, antenna regions, enclosure or print restrictions. Each uses `name`, `face` (`F`, `B` or `*`), absolute `polygon_mm` vertices and `gap_mm`. Only fixed parts may appear in `except`. The board reader also imports native pad and footprint keepouts.

The placement checks cover declared geometry and paths. They cannot infer undeclared mechanical envelopes. Do not treat these checks as electrical DRC, proof of routability, a 3D collision check or build approval.

## Rebuild and test

Use Python with KiCad 10 `pcbnew`, `kicad-cli`, `uv`, and a Rust toolchain with a C linker. The installed environment and binary are ready on this host. To recreate them in a fresh copy, use:

```bash
uv venv --system-site-packages --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash tools/build-bp.sh
.venv/bin/python -B -m pytest -q
```

The build checks the bundled original source and lockfile, then builds and tests in `$TMPDIR`. Cargo needs its package cache or registry access. No design files enter that build. The general solver requires no network service.

## Repeat the private benchmark

The replay uses the local check-48 archive and its existing `~/venvs/kicad-mcp` interpreter. It checks the archive, copies the recipe to a new scratch directory and stops before saved routing. The benchmark only accepts this scratch copy. Use an unused output directory.

```bash
cd /home/fungj/projects/slime
export OPENBLAS_NUM_THREADS=1
REPLAY48=$(.venv/bin/python -B -m bench.replay) || exit 1
export REPLAY48
.venv/bin/python -B -m pytest -q tests
.venv/bin/python -B -m bench.run "$REPLAY48" private/repeat --trials 3
.venv/bin/python -B -m fieldplace "$REPLAY48/rigid/Pocket.kicad_pcb" private/repeat/check48/policy.json
```

`bench.verify` applies only a passing placement to a temporary copy. It reloads native geometry, compares the pin inventory and runs KiCad DRC with schematic parity. It expects the check-48 count of unconnected items. It never installs a design or sends a board to a service.

## Optional KiStack diagnostic

Run this locally after the private benchmark. The companion includes the original five Python files, pinned requirements and American Embedded's license. It does not install a KiCad plugin or connect to an editor. `bench.ks_panel` supplies native pad polygons and explicit track, clearance, via and edge values. It replaces only the live geometry loader and rule resolver for the comparison. The results do not enter the placement score.

```bash
cd /home/fungj/projects/slime
study=$(mktemp -d "$TMPDIR/ks-panel.XXXXXXXX") || exit 1
tar -xzf vendor/kistack-study.tar.gz -C "$study"
uv venv --python 3.12 "$study/env"
uv pip sync --python "$study/env/bin/python" --require-hashes "$study/skills/layout-placement/requirements.txt"
.venv/bin/python -B -m bench.ks_panel "$REPLAY48/rigid/Pocket.kicad_pcb" private/results/check48 "$study/readout" "$study/env/bin/python"
.venv/bin/python -B -m bench.ks_fronts "$REPLAY48/rigid/Pocket.kicad_pcb" private/results/check48 "$study/readout"
```

Read `fronts.json` for each channel's blocking pads. The all-layer panel must reproduce KiStack's blocked pin set before the comparison filters obstacles by copper layer. The front-only control omits rear surface parts. Its part proposals are not eligible for the primary comparison.
