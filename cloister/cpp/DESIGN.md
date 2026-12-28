# RouteFlow C++20 Next-Gen PCB Floorplanning Engine Design

Root directory: `/home/fungj/projects/pcb-placer/cloister/cpp/`
Shared headers (already created, do not break ABI):
- `rf_types.hpp` — all data structures and C++ module function signatures
- `rf_capi.h` — C ABI (`rf_solve_binary`, `rf_free_buffer`, `rf_version_string`)
- `rf_wire.hpp` — exact little-endian binary wire codec (`RF01` request / `RFR1` response)

## Hosts & Compilers
- `hermit` (local host): Intel Core i7-6700T (Skylake, x86-64-v3 / AVX2, 8 threads, GLIBC 2.44), Python 3.14.8 venv at `/home/fungj/projects/pcb-placer/.venv` (numpy 2.5.5, shapely 2.2.0, scipy 1.18.1). No local gcc/clang.
- `bingbong` (`ssh fungj@100.73.247.126`, 0.47 ms LAN RTT): AMD Ryzen 7 7800X3D (16 threads, 96 MB 3D V-Cache, AVX-512, GLIBC 2.43), 60 GiB RAM, RTX 4090, `g++ 15.2.0`, `nvcc 13.1`.
- Cross-host compile rule: compile on `bingbong` with `g++ -std=c++20 -O3 -march=x86-64-v3 -fopenmp -shared -fPIC` for `librouteflow.so` (runs natively on BOTH `bingbong` and `hermit`, since GLIBC 2.43 <= 2.44 and Skylake supports x86-64-v3!). Compile `routeflow_server` with `-std=c++20 -O3 -march=native -fopenmp` for Bing Bong's 7800X3D.

## Disjoint Worker Ownership

### Worker 1: `rf_geom.cpp`, `rf_router.cpp`, `test_geom_router.cpp`
Implement all `rf_geom.cpp` and `rf_router.cpp` declarations in `rf_types.hpp`:
1. Exact KiCad 10 Y-down transforms matching `cloister/model.py`:
   - `da = norm_angle(a0 - a1)`, `(rx, ry) = (cos(da)*dx - sin(da)*dy, sin(da)*dx + cos(da)*dy)` with exact 0/90/180/270 integer fast paths.
2. Exact 2D polygon geometry in integer nm / double precision:
   - `compute_poly_meta` (bbox + shoelace area minus holes)
   - `point_in_poly` (ray-casting + boundary check, honoring holes)
   - `poly_covers_poly` (supports union of `allowed_polys`: all outer vertices inside & no edge crosses outside/into hole)
   - `poly_distance_nm` (exact point-to-segment and segment-to-segment distance, 0.0 if overlapping or contained; AABB early-exit!)
   - `polys_intersect_interior` (edge proper crossing or interior point containment)
3. `build_static_env`: conservative `0.25 mm` SAT grid (`static_grid`), obs_polys, obs_gaps, fixed_pads, max_obs_gap.
4. `build_integral_image`, `query_free_sat` (O(1) per pixel), `stamp_poly_grid` (tight AABB for cardinal angles, exact polygon pixel check for rotated parts).
5. `check_part_legal_exact` & `verify_hard_geometry_cpp`: exact checks against `allowed_polys`, static obstacles (with `gap_nm`), placed courtyards (`board.gap_nm`), fixed & placed pads (`board.copper_gap_nm`, skip same `net_id >= 0`), `ink_polys` (`ink_pad_gap_nm` for pads, `ink_fab_gap_nm` for fab), and `moving_rules`.
6. `rf_router.cpp`:
   - `count_segment_crossings`, `count_incremental_crossings` (strict segment intersection ignoring shared endpoints or same `net_id`), `build_ratsnest_segments` (Prim MST per non-GND net with <= 20 pins).
   - `FastRouter`:
     - Pre-rasterized static board interior (inset 0.30 mm) + drill/antenna/cord/cut/flange keepouts.
     - `hum_probe`: Hybrid Unilateral Monotonic (straight, L-bends, 1-detour U-bends) in < 0.05 ms without priority queue.
     - `route_branch`: flat-array 2-layer octilinear binary-heap A* (preallocated flat vectors, no `std::map`/`std::unordered_map`, via cost = 2.8 mm / grid_mm, matching `cloister/detour.py` conventions) in < 0.3 ms.
     - `negotiate_branches`: **PathFinder-lite** negotiated congestion routing over `present_usage[2][ny*nx]` and `history_cost[2][ny*nx]` for `max_iters` passes so competing branches split around narrow 1-track gaps instead of double-booking them! Report `via_count`, `overlap_cells`, `worst_detour_ratio`, `mean_detour_ratio`, `runtime_ms`.
7. Compile and run `test_geom_router.cpp` on Bing Bong and verify exact geometry + PathFinder contention + < 0.5 ms per branch speed.

### Worker 2: `rf_prep.cpp`, `test_prep.cpp`
Implement all `rf_prep.cpp` declarations in `rf_types.hpp`:
1. `auto_condition_board`:
   - Auto-detect rigid hot-loop micro-couples (e.g., switching `SW`/`LX`/`BST`/`BOOT`/`PH`/`RF`/`ANT` nets or Tier-1 2-3 pin nets tying an IC to an inductor `L*` / diode `D*` / boot cap) merged with `cfg.explicit_couples`. Never merge fixed parts into movable couples.
   - Auto-extract critical `BranchSpec`s when `board.explicit_branches` is empty (or augment it): Tier-1 loops, differential pairs (`_P`/`_N`, `+`/`-`), high-weight Tier-2 nets, and IC-to-IC / IC-to-connector bus nets (capped cleanly e.g. <= 32 highest-priority branches).
   - Compute `scale_diag_mm` from board bbox diagonal and per-part `[N, S, E, W]` pin-edge demand.
2. `peel_circuit_web`:
   - Exact C++ port + enhancement of `cloister/onion.py:peel_circuit_web`:
   - Weighted adjacency (skip `GND` and >20-pin nets), automatic nucleus discovery via `wdeg * sqrt(area)` (capped at 7 movable nuclei per face, respecting `explicit_nuclei`), fixed & `OPP_` nuclei.
   - Personalized absorbing random-walk harmonic diffusion `(I - 0.88*P)*H = B` solved with dense Gaussian elimination with partial pivoting (or LU) in < 0.5 ms.
   - Assigns `owner1`, `owner2`, `is_bridge` (`a2/a1 >= 0.32`), `shell` (`0, 1, 2, 3`), `onion_members`, `affinity`.
3. `equilibrate_power_diagram_ot`:
   - Laplacian electrical spring centers with fixed nuclei as Dirichlet boundary conditions.
   - **Anderson-accelerated Semi-Discrete Optimal Transport** (Kantorovich dual ascent on `0.50 mm` subsampled free pixels with Anderson(m=4) history mixing + safeguarded damping + electrical Laplacian blend), converging in `<= 12` iterations with lower area error than fixed-step Lloyd.
4. `score_nucleus_dps_pose`:
   - **DPS cyclic boundary pin-order alignment** + **fast airwire crossing penalty** + pin-directed wirelength for scoring candidate `Shell 0` IC orientations (`0/90/180/270`) against connected fixed ports and placed/planned neighbor nuclei.
5. `compute_porosity_field`:
   - **CRISP/CoPR pin-density porosity margin field** (`sat_ny * sat_nx` float32 in `[0, 1]`): marks high-pin-count IC escape edges so `Shell 2/3` parts keep 1-2 cells (`0.25-0.50 mm`) of breathing room for track escapes while Tier-1 bypass caps stay tight.
6. Compile and run `test_prep.cpp` on Bing Bong (can stub minimal `rf_geom` helpers locally in test if Worker 1 not finished yet, or link `rf_geom.cpp` if present).

### Worker 3: `rf_solver.cpp`, `rf_capi.cpp`, `test_solver.cpp`
Implement `rf_solver.cpp` and `rf_capi.cpp` (against `rf_types.hpp`, `rf_capi.h`, `rf_wire.hpp`):
1. `solve_single_seed`:
   - Stage 0: `auto_condition_board` + `peel_circuit_web` (timed in `prep_ms`).
   - Stage 1: `equilibrate_power_diagram_ot` (timed in `ot_ms`) + `Shell 0` nucleus placement using `query_free_sat` + `score_nucleus_dps_pose` + `check_part_legal_exact`.
   - Stage 2 (`growth_ms`): concentric `Shell 1 -> 2 -> 3` growth on the `0.25 mm` SAT grid:
     - Vectorized/fast candidate scoring combining: pin-target distance, concentric nucleus distance, radial/port/rim orientation bonus, sibling flush-rank bonus, datum alignment, **CRISP/CoPR porosity penalty** (applied to Shell 2/3, exempting Tier-1 bypass caps), **NS-Place net-separation margin penalty**, and **Tier-A incremental crossing count (`NC`)** + **Tier-B HUM probe** on top candidates for bridge/critical parts!
     - Full-board fallback scan if tight top-K misses.
     - Fast `180°` two-pin polarity flip polish.
   - Stage 3 (`alns_ms`): **CG-ALNS coupled-cluster rip-up & re-place** (bounded by `cfg.alns_budget_ms`):
     - Run `FastRouter::negotiate_branches` (PathFinder-lite) to identify the worst-detour / unroutable / highest-crossing offending branches.
     - For each offending neighborhood (up to 3-6 coupled movable parts, respecting rigid couples), rip them up from `dyn_grid` / placed arrays, compute their **Dirichlet harmonic target** holding neighbors fixed, and re-place jointly with exact legality + PathFinder-lite / `NC` objective. Accept strict improvements (`alns_accepted++`).
     - Also try `90°` nucleus rotation + instant `Shell 1` ring re-pack on the most congested nucleus if budget allows.
   - Final audit (`route_ms`): run `FastRouter::negotiate_branches`, compute `total_wl_mm`, `tier1_wl_mm`, `crossings`, and `verify_hard_geometry_cpp`.
2. `solve_portfolio`:
   - Build `StaticEnv` and `FastRouter` ONCE, then run all `cfg.seeds` in parallel via `#pragma omp parallel for schedule(dynamic)` (honoring `cfg.num_threads` if > 0).
   - Rank strictly by lexicographic Pareto tuple: `(hard_ok desc, unroutable_count asc, worst_detour_ratio asc, crossings asc, total_vias asc, total_wl_mm asc)`.
3. `solve_incremental`:
   - Warm-start from `cfg.warm_poses` (keeping all non-dirty parts committed in `dyn_grid` and `placed_*`), rip up only `cfg.dirty_parts` (plus rigid-couple partners, never fixed parts), and run targeted Dirichlet + CG-ALNS + PathFinder-lite re-place in < 50 ms!
4. `rf_capi.cpp`:
   - Implements `rf_solve_binary`, `rf_free_buffer`, `rf_version_string` using `rf_wire.hpp` (`mode 0=portfolio, 1=single, 2=incremental`). Never throws across C ABI (`try/catch` returns `encode_error_response`).
5. `test_solver.cpp`: unit tests for single seed, OpenMP portfolio, incremental warm-start, and C ABI binary round-trip.

### Worker 4: `rf_server.cpp`, `Makefile`, `build_and_deploy.sh`, `../routeflow.py`, `../test_routeflow.py`
Implement the Bing Bong C++20 offload server, build/deploy pipeline, and Python bridge:
1. `rf_server.cpp`:
   - Pure C++20 POSIX TCP server (no external libs, stdlib + `<sys/socket.h>` + `<thread>` + OpenMP) listening on configurable host:port (default `0.0.0.0:8741` or `100.73.247.126:8741`).
   - Simple binary framing protocol:
     - Client sends `[4B magic "RFT1"][4B uint32_le op][4B uint32_le len][payload]`
     - `op = 0`: health ping -> returns `"OK:<version>:<threads>"`
     - `op = 1`: solve (`payload` is exact `RF01` binary buffer) -> calls `rf_solve_binary` directly, returns `[4B len][RFR1 response]`!
   - Also keep-alive persistent connections + `TCP_NODELAY` so LAN RTT stays < 1 ms!
2. `Makefile` + `build_and_deploy.sh`:
   - Compiles BOTH:
     - `librouteflow.so` (`-std=c++20 -O3 -march=x86-64-v3 -fopenmp -shared -fPIC`) on `bingbong` and copies back to `/home/fungj/projects/pcb-placer/cloister/cpp/librouteflow.so` so `hermit` can load it locally via `ctypes`!
     - `routeflow_server` (`-std=c++20 -O3 -march=native -fopenmp`) on `bingbong` at `~/projects/pcb-placer/cloister/cpp/routeflow_server`.
   - Deploy script syncs `cloister/cpp/` to `fungj@100.73.247.126:~/projects/pcb-placer/cloister/cpp/`, builds both targets on `bingbong`, pulls `librouteflow.so` back to `hermit`, restarts `routeflow_server` in background (`nohup ...`) on `100.73.247.126:8741`, and health-checks it from `hermit`!
3. `/home/fungj/projects/pcb-placer/cloister/routeflow.py`:
   - Clean Python public API: `RouteFlowConfig`, `RouteFlowResult`, `encode_board_request`, `decode_solve_response`, `solve_routeflow`, `solve_routeflow_incremental`, `solve_routeflow_portfolio`, `RemoteSolverClient`.
   - Exact Shapely -> integer-nm ring extraction matching `rf_wire.hpp` byte-for-byte.
   - Auto-routing backend: if `remote_url` (or env `PCB_SOLVER_REMOTE`, default `"100.73.247.126:8741"` when reachable) is alive, sends `RFT1` over `TCP_NODELAY` socket with automatic instant fallback to local `ctypes` `librouteflow.so`!
   - Optional Shapely `verify_hard_geometry(spec, poses)` cross-check in Python and `architectural_metrics` / `DetourResult` conversion so `RouteFlowResult` drops cleanly into `cloister` workflows & `hillclimb-mode`.
4. `/home/fungj/projects/pcb-placer/cloister/test_routeflow.py`:
   - Tests binary codec round-trip, local `librouteflow.so` cold & incremental solves, Shapely `verify_hard_geometry` 0-violation parity, Bing Bong remote offload & failover, and head-to-head speed + quality benchmark vs Python `solve_onion_skin`!
