# When global placement helps and when local placement wins

The shared placer chose our new local search on the dense CARTBOY study. It chose a Backplane-guided change of order on a five-part diagnostic board. Keep both searches. These tests do not establish state of the art.

This is a local experiment on an archived pre-route input. It does not propose a revision to the current board. Do not build, power or order from this result.

## Same input, same independent checks

The input is check-48's `rigid/Pocket.kicad_pcb`. All methods start from the same 161 footprints, 103 front and 58 back. The policy fixes 76 parts. It permits translation of 85 parts in the original frame, with no flips or rotations. The 27 groups, row rules, clearance exceptions and keepouts are in [policy.json](private/results/check48/policy.json).

We froze 98 inter-group or anchor links and 142 local pin pairs. Both columns below sum straight-line pad distances in mm. The score adds the signal total to the weighted local total. Smaller is better. We reject every hard-rule miss before we compare scores. A repeated pin pair can count in both panels.

| Candidate | Signal | Local | Score | Failed checks | Median s |
|---|---:|---:|---:|---:|---:|
| Input, rigid | 1358.499 | 571.816 | 1985.149 | 4 | n/a |
| 48R outer | 1348.510 | 565.713 | 1969.220 | 20 | shared |
| 48R hybrid | 1347.848 | 565.277 | 1968.399 | 19 | shared |
| 48R spine | 1347.046 | 564.841 | 1967.519 | 17 | 3.725 for all three |
| Backplane, as returned | 1279.321 | 593.102 | 2159.242 | 156 | 0.647 |
| New local search without Backplane, `flex5` | 1341.235 | 562.760 | 1959.952 | 0 | 1.660 |
| Best guided branch, `polish5` | 1341.408 | 562.754 | 1960.118 | 0 | included below |
| Full search, chose `flex5` | 1341.235 | 562.760 | 1959.952 | 0 | 3.865 |

The best old search result was `spine`. Δ (old spine − selected): +5.810 mm signal and +2.081 mm local. Positive means the old sum was longer. The old result did **not** pass the new policy. This is not a comparison between two eligible placements. The new local search alone matched the full search here. The global branch did not cause the CARTBOY reduction.

The front group envelopes covered 662.907 mm², versus 662.564 for `spine`. The rear envelopes covered 491.197 mm², versus 489.700. These are unions of group rectangles, not free routing area. The longest increase from the rigid input was 0.477387 mm on `RN6.1#0` to `RN3.6#5`. The largest local increase was 0.189997 mm on `U123.6#5` to `U119.1#0`. None of the 26 zero-growth checks increased. See [every path and cap](private/results/check48/paths.json).

## Why the raw scores differ

- The rigid input missed the USB reserve by 20 nm at D1. C110, C111 and C112 missed the slot reserve by 10 nm each. The original solver used a 2 nm search allowance and rounded to a 10 nm grid. We used no acceptance tolerance.
- `spine` missed four reserve checks, one gap, one group extent and eleven path limits. These are policy failures, not KiCad DRC errors. `fit48` is a separate manual adjustment with changed angles. It does not compete in the fixed-angle comparison.
- Backplane returned zero **movable** conflicts but a false `strict_geometry_pass`. Its own report includes a fixed U3/C18 box intersection. Our independent test found 52 path, 36 flex, 34 travel, 15 row, 11 group extent, four edge and four reserve failures. These are not 156 physical collisions. See [the original solver report](private/results/check48/backplane-raw.json).
- We mapped fixed parts, orientations, faces, groups, row hints, obstacle bounds and 238 unambiguous pin requests. Two links use repeated J6 pad numbers. Only the shared scorer and local search use their exact numbered instances. Backplane treats the mapped `near` limits as soft. Its API also has `hard_near`, but we did not run that alternative.[5]

The baseline is the actual unmodified solver with this [translated guide](private/results/check48/backplane-spec.json), not an expert-tuned competing layout. The two solvers have different native objectives. The common policy is intentionally stricter than either search alone.

## A case where the global guide changed the answer

[The second board](private/results/control/order.kicad_pcb) is an original diagnostic case, not a second product. Two movable parts start in reverse order between two anchors. A rear part shares a front anchor's XY. The travel window limits Y to ±2 mm.

| Search | Signal mm | Failed checks | Median s |
|---|---:|---:|---:|
| Input | 34.000000 | 0 | n/a |
| Local only | 26.190002 | 0 | 0.0120 |
| Backplane, as returned | 4.400002 | 2 | 0.0047 |
| Combined, `topology` | 4.380004 | 0 | 0.0272 |

Backplane reversed the order but exceeded both Y limits. Our projection kept the new order and chose legal positions. The local search alone kept the old order. See [the control results](private/results/crossover/results.json). This control tests a specific search failure. It does not measure prevalence.

## Source comparison

The solver lives in `BackplaneWorks/Backplane`.

i2cjak opened PR #2706, merge `63e7cbb19e9b062ce47d05621f11443b63bbfc00`.[1]

The last change to the crate at this revision was PR #2830, merge `ce41f4ac5f585e59216b9f742319994f59300868`.[2]

We used `main` at `d3b939c7a0df6132d9e352b83efc8b8d751e4260`, MIT, copyright 2026 i2cjak.[3]

**Backplane.** Paths below start at `native/host/crates/bp-placement/src/`.

- `main.rs:12–34` reads a board and spec, calls the solver and scores the returned poses.[4]
- `lib.rs:280–354,1010–1059` defines the guide, seed 0, four starts, hard and soft rules, and ambiguous pad rejection.[5]
- `solve.rs:1154–1273,1354–1450` runs multiple starts, coarse annealing, contact placement with spiral fallback, then legal annealing and greedy refinement.[6]
- `score.rs:35–87,129–192` uses Manhattan distance for two pins and bounding spans for larger nets. It builds a tree for small nets and separates fixed from movable conflicts.[7]
- `input.rs:77–105,124–199` uses enclosing rectangles for obstacle polygons and footprint extents. It also tracks pad offsets and opposite-side drill obstructions.[8]
- `native/host/src/kicad/kedit/placement.rs:66–76,136–142` calls that crate and guards editor changes. We ran the crate's CLI, not this editor.[9]

**Our reference.** `~/projects/kicad-mcp` at `69ab32c82877f20c2b7fef1c3104b06fc0a93d88` exposes transactions in `src/kicad_mcp/pcb_edit.py:2451–2488,2775–2783`. It is not the optimization engine. The placement recipe is under `/home/fungj/projects/gameyboy-cart/layout/stage-2c/check-48/private/inputs/`.

- `graph.py:12–36` uses schematic scopes, excludes shared rails and freezes one tree across cells per signal. `read_poses.py:6–10` records actual pad offsets. `cverts.py:5–14` reads native courtyards.
- `solve.py:10–45,61–108` builds local compaction, rigid group motion, bounded movement, rows and eight separation directions. `solve.py:113–130,149–156` approximates pin distance with projections and runs the three flex policies. `comparison.py:9–19` remeasures actual paths and group areas.
- The checkout HEAD is `50a97e098cd179064b2b220b7e5eb06070368ee2`. The check archive is **untracked**. Its content pin is the hash of `SHA256SUMS`, not HEAD. We verified all 496 entries and reproduced `comparison.log`, `layout.csv`, `links.csv` and `pairs.csv` byte-for-byte.
- `check-49/decision.md:1–3` changes the power cell. `check-50/README.md:1–3` is on hold. `check-51/scope.md:1–5` forbids other placement changes. We verified all four manifests without changing these projects. No later routed snapshot was an input to the search.

**Shared implementation.** `fieldplace/board.py:40–114,132–222` imports front-frame KiCad geometry, both courtyards, pad contours, drills, board cutouts, locks and native placement keepouts. The explicit movement list never unlocks native locks. `bench/check48.py:57–170` supplies the board-specific rules.

`fieldplace/backplane.py:13–71` invokes the unchanged Rust executable. `fieldplace/search.py:87–181,182–280,283–314` uses its proposal both for alternate relative order and as a soft position guide. A separate local branch compacts cells, translates each group as a unit, then permits bounded movement. The solver recomputes separating directions from nearby features. It uses second-order cones to bound the Euclidean distance of actual pin pairs without sampling directions.

`fieldplace/score.py:96–159,162–217` rebuilds placed polygons and measures the final integer-nm poses. Only legal candidates enter the weighted comparison. A missing candidate or infeasible branch cannot displace a legal one. On CARTBOY the alternate-order branch returned no candidate. The soft-guided branch did return a legal result. If all fail, the CLI emits no placement.

The general gap is 80 µm. The five explicit inherited pair floors are 69.99 µm for C114/U106, 70 for C24/J5, 60 for J103/P101, 25 for J5/J6 and 20 for J5/SW10. They are not global tolerances. The minimum selected gap involving a movable part was 69.99 µm front and 80 µm rear. Fixed overhangs have a separate named list. The policy forbids new overhangs.

## KiStack comparison at Backplane's actual pin

`docs/kicad-edit.md:233–240` assigns guidance to `layout-placement` and the board solve to Rust. These are complementary tools.[10]

`deploy/kistack.lock:7–8` pins KiStack `58081a5bdfb6513918524bbd16a42a7d13b6b1ca`, skills tree SHA-256 `50d3a01cd0e41781aff71c550a0afebab570c5bbcfec1ddc470ccd60b6aa7cb2`. `python3 -IBS scripts/kistack.py verify` passed in the upstream snapshot. The three executable script hashes also match the exact KiStack commit fetched independently from GitHub.[11]

The license is American Embedded, LLC's permissive grant with a separate logo restriction. It is **not** the Backplane MIT notice. The [diagnostic subset](vendor/kistack-study.tar.gz) contains the original notice. It does not include a logo.[12]

| KiStack stage | What it solves | Corresponding local stage and limits |
|---|---|---|
| `group_search.py:40–73,108–143` | Lifts a few parts. Tries bounded permutations, greedily placing each on a grid. Ranks blocked fan-outs, worst weighted pad-edge gap, then sum. | Local cell compaction solves continuous translations together. Our rigid pass moves whole groups, not individual parts in permutation order. KiStack **divides** by tolerance weights. We **multiply** costs by priority weights. Do not reuse one as the other.[14] |
| `local_search.py:48–65,92–153` | Scans four cardinal rotations on a disk. Checks the target-facing pad, possible partner and three escape directions. | Our flex pass keeps exact input angles and preserves named paths. A shorter centre distance need not mean a shorter copper gap.[15] |
| `placement_audit.py:50–87,115–191,264–267` | Looks for nearest pads on each net, reversed ground pads, ground via space, explicit ties and blocked channels. | Our independent gate checks the declared pairs and native polygons. A nearest pad is not a substitute for the selected net endpoint. Use both panels. Neither proves a route.[16] |

### Offline diagnostic on the same CARTBOY geometry

No compatible KiCad API server held the board open. KiStack's standard loader stopped before the solve. We did not use a live editor or report end-to-end KiStack timings.[17]

`bench/ks_panel.py:18–95` reads native pad polygons and primary courtyards from the real rigid board. It translates them by the selected pose deltas. `bench/ks_worker.py:40–91` supplies this geometry and explicit design values to the stock scripts' `main()` functions. It replaces `ipc_board.load` and `rules.resolve` only. We used the pinned dependencies and supplied a 0.18 mm track, 0.16 mm gap, 0.60 mm via and 0.50 mm edge distance. The gap uses the stricter pad rule. The adapter does not implement the full design rules or IPC netclass lookup.[18]

**Measured here, not published upstream.** The input runs used U1, 2 mm radius, 0.15 mm grid and all four script rotations. C8 targets pin 20. C16 and C9 target pins 23 and 30. `group_search` tried all six orders. The four full-board text logs matched byte-for-byte on a second run. [First invocation times and arguments](private/results/kistack/adapter.json) and [repeat](private/results/kistack-control/adapter.json) cover only the script calls. They exclude native extraction and startup. Do not compare these times with whole-board timing.

| Panel | Full board, first call | Diagnostic control |
|---|---|---|
| [Local](private/results/kistack/input-local_search.txt) | 0 sites for C8, 1.341 s | [78 sites](private/results/kistack-control/front-control-local_search.txt) without rear surface parts |
| [Group](private/results/kistack/input-group_search.txt) | No complete order, 3.557 s | [Best printed order](private/results/kistack-control/front-control-group_search.txt): C8 → C16 → C9, worst weighted gap 0.67 mm, sum 1.75 mm |
| [Input audit](private/results/kistack/input-placement_audit.txt) | 17 blocked fronts, 4 reversed-ground warnings, 1 ground via search miss, 20.041 s | 16 blocked with the copper layer filter |
| [Selected audit](private/results/kistack/selected-placement_audit.txt) | 19 blocked fronts, 4 reversed-ground warnings, 0 via search misses, 16.720 s | The same 16 blocked with the copper layer filter |

The two search loops include all primary courtyards in the occupied set, regardless of face. The control retained the 104 front or through-bearing parts and excluded rear surface-only obstacles. The control is not a proposal. Its best group rotated all three capacitors to 90°. Our policy fixes their angles at 135°, 45° and 45°. We did not install or score these as whole-board candidates.

**The two apparent regressions came from opposite-face pads.** `fieldplace/fronts.py:8–54` and `bench/ks_fronts.py:13–37` independently reproduced both complete blocked-pin sets. Then we filtered only the obstacles by actual copper layer, keeping the same 26 test pins. On U1.3 `BUS_OK`, rear R3.2 blocked the straight ray. On U1.36 `LCD_D5`, rear R25.2 blocked the +45° ray. Both rays clear the small-part test on the front. The same 16 flags remain before and after, including four intentionally unconnected labels. [Per-ray evidence](private/results/kistack/fronts.json) shows the contacts. This test checks only small-part pads, not a routed escape or full via legality.

There is also a real metric difference. The printed U1.23–C16 pad-edge gap changed from 1.003 to 1.004 mm while centre distance decreased by about 3 nm. U1.20–C8 went from 0.708 to 0.705 mm. U1.30–C9 stayed at 0.593 mm to the printed precision. Keep the edge panel for review. The centre-distance caps are not copper-gap caps.

## Published benchmarks only, not local reproductions

PR #2830 reports release-build wall time on generated boards. The timed operation reads, solves and scores. It excludes editor application and DRC. The authors used two threads and interleaved five runs per side except at 600 parts.[2]

| Parts | Before, s | After, s |
|---:|---:|---:|
| 60 | 0.16 | 0.10 |
| 150 | 1.35 | 0.34 |
| 300 | 13.31 | 1.43 |
| 600 | 245, one busy-host run | 6.98, three runs |

The 600-part row is not a clean paired comparison. The change replaces the full product of contact edge coordinates with a nearest-first sweep. It skips ranges that obstacles already cover. `legalize.rs:147–181,650–690` keeps the previous implementation as a reference test. We ran the upstream release tests, not the PR's generated timing workload. No published speedup enters our local benchmark.[13]

## Verification and limits

We timed three trials for each comparison. Every candidate pose map repeated exactly. A separate two-trial replay reproduced the pose, path and policy files byte-for-byte. [Results and raw times](private/results/check48/results.json) include the candidate scores, errors and branches. Medians include proposal generation and independent checks. They exclude common extraction, setup, KiCad round-trip checks and DRC. The legacy time includes one Python process for all three flex variants. Backplane includes its subprocess and parsing. The combined time includes a fresh Backplane invocation. Three trials do not support useful tail latency or confidence estimates.

KiCad 10.0.6 saved and reloaded a disposable copy of the selected placement. We compared all 161 poses, pin maps, regions and the board outline. `bench/verify.py:14–76` checks the scratch copy with schematic parity and all DRC severities. Results: 0 violations, 0 parity differences, 0 ignored checks and 493 unconnected items, as expected on this unrouted fixture. The original input hash stayed unchanged. The standalone CLI matched every pose and score in [proposal.json](private/results/check48/proposal.json).

Tests: 30 Python tests passed with the private replay, and 56 upstream Rust tests passed in release mode. KiCad warns of plans to remove the SWIG Python interface. The build used Rust 1.97.1, Python 3.14.8 and the [pinned packages](requirements.txt). See [replay commands](README.md).

These are exact comparisons against imported polygons, not analytic proofs for arbitrary arcs. KiCad approximates curved shapes. The scorer uses floating-point polygon distances and does not subtract a tolerance. The search can miss legal orders. It rejects routed boards, pours and footprint-local cutouts or rule zones. Additional height, trace-only, graphic, enclosure and process restrictions need explicit review or reserves. We did not route, check an enclosure, change live CAD, publish data or approve fabrication. A stronger claim needs held-out designs, comparable tuning budgets and completed routes.

## Reproduction pins

```text
Backplane downloaded tar   cee52c397990bb97f2aa1868d6f5a450488c479cdb818b3563daa566b729e04c
Original source subset    ff7b3a9d854e4144fa7ef51b9da49a4de027f06d0cc9c6139d9c989c13f07eee
Tested release binary     e1a2ba058a82f2b34f23c6477cf5c0ed601ea10cfecebf99e3ecb6ec84c309aa
check-48 SHA256SUMS       b26f35b92117b9e8edb09c2549cefb7bb74071af5a96b357f560ed17335b5da0
check-48 solve.py         6e2d19a4fca2b4ba7137ad9263730724e5e046e2066cc2785f3a731de9601783
Common rigid input        c0b7e2eaf90eb097e71323b6f9dfe94e8dbff8bec0df7a51af2e93c9078ad034
Frozen links.csv          df0652cde9c4f41344f1d23e98596ad71f4b0cc790b8c7c5e65ff19efc70bd92
Frozen pairs.csv          4e8ae6373e0407418463c3bba866026808a5239cb9e6d25a7803320f63d59abb
check-51 SHA256SUMS       3add59826f64fe7e71623f664ed78b9adbf704157ba6da6c2a167c091ed80022
```

We matched 94 source blobs against the pinned GitHub tree. `vendor/bp-src.tar.gz` contains the unmodified crate sources and required assets. `vendor/Cargo.lock` is the standalone dependency lock. Binary hashes can differ across build directories. `tools/build-bp.sh` checks the bundled inputs and tests the compiled code.

## Sources

[1] https://github.com/BackplaneWorks/Backplane/pull/2706 — i2cjak: guided placement default
[2] https://github.com/BackplaneWorks/Backplane/pull/2830 — i2cjak: contact-site search
[3] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/LICENSE — Backplane license
[4] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/crates/bp-placement/src/main.rs — bp-placement executable, lines 12–34
[5] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/crates/bp-placement/src/lib.rs — Constraints and defaults, lines 280–354, 1010–1059
[6] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/crates/bp-placement/src/solve.rs — Search and legalization, lines 1154–1273, 1354–1450
[7] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/crates/bp-placement/src/score.rs — Net and geometry scores, lines 35–87, 129–192
[8] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/crates/bp-placement/src/input.rs — KiCad import, lines 77–105, 124–199
[9] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/src/kicad/kedit/placement.rs — Editor bridge, lines 66–76 and 136–142
[10] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/docs/kicad-edit.md — Guided workflow, lines 233–240
[11] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack.lock — Bundled revision and tree hash, lines 1–8
[12] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack/LICENSE — American Embedded, LLC license, lines 1–9
[13] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/native/host/crates/bp-placement/src/legalize.rs — Covered site sweep, lines 147–181, 650–690
[14] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack/skills/layout-placement/scripts/group_search.py — Group permutations and gaps, lines 40–73, 108–143
[15] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack/skills/layout-placement/scripts/local_search.py — Fan-out and single-site search, lines 48–65, 92–153
[16] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack/skills/layout-placement/scripts/placement_audit.py — Tie, via and channel heuristics, lines 50–87, 115–191
[17] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack/skills/layout-placement/scripts/ipc_board.py — Live board checks, lines 160–176, 215–229
[18] https://github.com/BackplaneWorks/Backplane/blob/d3b939c7a0df6132d9e352b83efc8b8d751e4260/deploy/kistack/skills/layout-placement/scripts/rules.py — Rule resolution, lines 145–189
