# Slime C++20 / CUDA Engine Design

Root directory: `slime/cpp/`
Shared headers (ABI-stable):
- `slime_proto.h` — centralized `SL01`/`SLR1`/`PH01`/`PHR1`/`SLT1` magic constants, `SLIME_MAX_FRAME_BYTES`, `SLIME_WIRE_VERSION`, solver DoS bounds, and Physarum constants
- `slime_types.hpp` — data structures, `is_ground_net()`, and C++ module function signatures
- `slime_capi.h` — C ABI (`slime_solve_binary`, `slime_physarum_solve_binary`, `slime_free_buffer`, `slime_version_string`, `slime_has_cuda`) and return-code contract
- `slime_wire.hpp` — exact little-endian binary wire codec (`SL01` request / `SLR1` response) with pre-allocation bounds checking, mode validation, and EOF validation
- `physarum_cuda.cu` — optional CUDA (`nvcc`, default `CUDA_ARCH=sm_89`) batched 2-layer multi-commodity *Physarum* solver (`PH01` / `PHR1`)

## Build Targets & Portability
- `libslime.so`: compiled with `g++ -std=c++20 -O3 -march=x86-64-v3 -fopenmp -shared -fPIC` for portable local `ctypes` loading on any AVX2/x86-64-v3 Linux workstation.
- `slime_server`: compiled with `g++ -std=c++20 -O3 -march=native -fopenmp -pthread` for a dedicated multi-core / GPU compute server. When `nvcc` is present, `Makefile` compiles `physarum_cuda.cu` (`-DSLIME_HAS_CUDA=1 -lcudart`) and links it into `slime_server`.

## Architecture Modules

### 1. Geometry & Fast Detour Router (`slime_geom.cpp`, `slime_router.cpp`, `test_geom_router.cpp`)
- Exact KiCad 10 Y-down transforms matching `slime/model.py` (`da = norm_angle(a0 - a1)` with exact 0/90/180/270 integer fast paths).
- Exact 2D polygon geometry in integer nm / double precision (`compute_poly_meta`, `point_in_poly`, `poly_covers_poly`, `poly_distance_nm`, `polys_intersect_interior`).
- Conservative `0.25 mm` SAT grid (`build_static_env`, `build_integral_image`, `query_free_sat`, `stamp_poly_grid`) and exact legality verification (`check_part_legal_exact`, `verify_hard_geometry_cpp`, including `allowed_angles` enforcement and rotated `moving_rules` when `keep_angle_fixed == false`).
- `FastRouter`: HUM probe (`hum_probe`), flat-array 2-layer octilinear binary-heap A* (`route_branch`, blocking `"rule"`/`"service"` obstacles and diagonal corner-cutting in parity with `slime/detour.py`), and PathFinder-lite negotiated congestion routing (`negotiate_branches`).

### 2. Circuit Conditioning, Web Peeling & Optimal Transport (`slime_prep.cpp`, `test_prep.cpp`)
- `auto_condition_board`: rigid hot-loop micro-couples (exact alphabetic ref-prefix classification matching `slime/nets.py`) and prioritized critical branches.
- `peel_circuit_web`: harmonic absorbing random-walk diffusion assigning `owner1`, `owner2`, `is_bridge`, and concentric shells `0..3`.
- `equilibrate_power_diagram_ot`: Anderson-accelerated Semi-Discrete Optimal Transport Power Diagram equilibration.
- `score_nucleus_dps_pose` (DPS cyclic boundary pin-order + airwire crossings, including indirect bus resolution through series passives/bridges) and `compute_porosity_field` (CRISP/CoPR pin-density escape field).

### 3. Portfolio & Incremental Solver (`slime_solver.cpp`, `slime_capi.cpp`, `test_solver.cpp`)
- `solve_single_seed`: Stage 0 prep → Stage 1 OT + `Shell 0` nuclei → Stage 2 concentric `Shell 1..3` SAT growth (Tier-1 local bypass-loop weighting, bbox-pruned two-phase fallback, Euclidean 2-pin polarity flip) → Stage 3 bounded CG-ALNS coupled-cluster rip-up (multi-angle `+90/+180/+270` nucleus rotation, sibling swap, and stall shuffling) → final PathFinder-lite & geometry audit (reusing exact `incumbent` audit without redundant re-audit).
- `solve_portfolio`: OpenMP parallel multi-seed solve ranked lexicographically by `(!hard_ok, unroutable_count, overlap_cells, detour_band, total_vias, crossings, total_wl_mm, worst_detour_ratio)`.
- `solve_incremental`: warm-started partial rip-up over `dirty_parts` and rigid-couple closures.

### 4. TCP Offload Server & CUDA Physarum (`slime_server.cpp`, `physarum_cuda.cu`, `Makefile`, `build_and_deploy.sh`)
- Pure C++20 POSIX TCP server (`TCP_NODELAY`, `SO_KEEPALIVE` + TCP keepalive tuning, IPv4/IPv6/hostname via `getaddrinfo()`) listening on `host port` (default `127.0.0.1 8741`):
  - Bounded concurrency admission semaphores: CPU solves `<= 2`, CUDA solves `<= 1`
  - Owned worker thread tracking with periodic reaping and mutex-guarded active peer FD tracking; on `SIGTERM`/`SIGINT`, closes the listener, calls `shutdown(fd, SHUT_RDWR)` on active peers, wakes semaphores, and joins exiting workers for up to `10 s` (clean `exit 0` with safe static teardown when all workers finish; logs timeout and calls `std::_Exit(1)` if any long solve outlives the drain deadline so static destructors never race live workers), with `SIGPIPE` ignored, overall frame receive deadlines (anti-slowloris), `60 s` send timeout, and request buffer shrinking above `1 MiB`
  - Frame: `[4B magic "SLT1"][4B uint32_le op][4B uint32_le len][payload]`
  - `op = 0`: health ping → `"OK:<version>:<threads>:cuda=<0|1>"` (CUDA capability cached at startup)
  - `op = 1`: `SL01` placement solve → `SLR1`
  - `op = 2`: `PH01` 2-layer multi-commodity CUDA *Physarum* solve (warm-started 4-way K-tiled Jacobi-PCG with periodic relative-residual convergence checks, per-commodity freeze, `d_z`-free memory layout, fused single-pass conductance update, Kirchhoff-consistent 2D parallel flow extraction, and exact linear-percentile normalization) → `PHR1`
- Python client (`slime/engine.py`, `slime/route/physarum.py`) runs locally by default and offloads over TCP whenever `SLIME_SOLVER_REMOTE=host:port` (or `remote_url='host:port'`) is set, falling back automatically to local `libslime.so` / SciPy sparse LU if unreachable.
