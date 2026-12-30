#pragma once

#include <array>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slime {

constexpr int64_t NM = 1'000'000LL;
constexpr double PI = 3.14159265358979323846;

// Shared ground-net classifier: strips leading KiCad `/.../` sheet prefix and
// performs case-insensitive exact match against common ground/return net names.
inline bool is_ground_net(std::string_view name) {
    const auto slash = name.rfind('/');
    if (slash != std::string_view::npos) name.remove_prefix(slash + 1);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front())))
        name.remove_prefix(1);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())))
        name.remove_suffix(1);
    if (name.size() < 3 || name.size() > 4) return false;
    char buf[4];
    for (size_t i = 0; i < name.size(); ++i)
        buf[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(name[i])));
    const std::string_view up(buf, name.size());
    return up == "GND" || up == "AGND" || up == "DGND" || up == "PGND" ||
           up == "GNDA" || up == "GNDD" || up == "GNDP" ||
           up == "VSS" || up == "AVSS" || up == "DVSS";
}

struct Pt {
    int64_t x = 0;
    int64_t y = 0;
};

struct Box {
    int64_t x0 = 0;
    int64_t y0 = 0;
    int64_t x1 = 0;
    int64_t y1 = 0;
};

struct Poly {
    std::vector<Pt> outer;                // closed or open ring in integer nm
    std::vector<std::vector<Pt>> holes;   // optional interior rings
    Box bbox{};
    double area_mm2 = 0.0;
};

struct Pose {
    int64_t x_nm = 0;
    int64_t y_nm = 0;
    double ang_deg = 0.0;
};

struct PadSpec {
    std::string num;
    int net_id = -1;
    std::string net_name;
    int64_t x0_nm = 0;
    int64_t y0_nm = 0;
    Poly poly0;
    int index = 0;
};

struct PartSpec {
    int id = 0;
    std::string ref;
    bool fixed = false;
    bool can_rotate = true;
    bool is_two_pin = false;
    int64_t x0_nm = 0;
    int64_t y0_nm = 0;
    double ang0_deg = 0.0;
    Poly court0;
    bool has_fab = false;
    Poly fab0;
    std::vector<PadSpec> pads;
    std::vector<double> allowed_angles;
    std::string role;
};

struct ObstacleSpec {
    std::string id;
    std::string kind; // generic, drill, service, ink, rule, art, antenna, cord, cut, flange
    Poly poly;
    int64_t gap_nm = 0;
};

struct MovingRuleSpec {
    std::string id;
    std::vector<int> owner_part_ids;
    Poly poly0;
    int64_t gap_nm = 0;
    bool keep_angle_fixed = true;
};

struct NetSpec {
    int id = 0;
    std::string name;
    int tier = 3; // 1=local loop, 2=power/analog/bus, 3=signal
    double weight = 1.0;
    double width_mm = 0.18;
    // (part_id, pad_idx_in_part.pads)
    std::vector<std::pair<int, int>> pins;
};

struct BranchSpec {
    std::string id;
    int net_id = -1;
    std::string net_name;
    int part_a = -1;
    int pad_a = -1;
    int part_b = -1;
    int pad_b = -1;
    double width_mm = 0.18;
    double weight = 1.0;
    bool front_only = false;
};

struct DecapHint {
    int cap_part = -1;
    int owner_part = -1;
    int owner_pad = -1; // -1 if unspecified
};

struct PinRoleHint {
    int part_id = -1;
    int pad_idx = -1;
    // 0=unknown, 1=gnd, 2=power_in, 3=power_out, 4=output, 5=input, 6=bidir, 7=passive
    uint8_t role = 0;
};

struct BoardData {
    std::string name;
    char face = 'F';
    std::vector<Poly> edge_polys;
    std::vector<Poly> allowed_polys;
    std::vector<PartSpec> parts;
    std::vector<ObstacleSpec> obstacles;
    std::vector<MovingRuleSpec> moving_rules;
    std::vector<Poly> ink_polys;
    std::vector<NetSpec> nets;
    std::vector<BranchSpec> explicit_branches;
    int64_t gap_nm = 250'000;
    int64_t copper_gap_nm = 150'000;
    int64_t ink_pad_gap_nm = 150'000;
    int64_t ink_fab_gap_nm = 50'000;
    std::vector<int64_t> datum_x_nm;
    std::vector<int64_t> datum_y_nm;
    bool has_circle_center = false;
    int64_t circle_cx_nm = 0;
    int64_t circle_cy_nm = 0;
    // Optional SL02 schematic pin-relation hints (empty for plain SL01 frames)
    std::vector<DecapHint> decap_hints;
    std::vector<PinRoleHint> pin_role_hints;
    std::vector<int> esd_part_ids;
};

struct SolverConfig {
    std::vector<uint32_t> seeds = {42, 7, 13, 29};
    int angle_mode = 0;              // 0=cardinal, 1=octilinear, 2=radial_rim
    int64_t sat_step_nm = 250'000;   // 0.25 mm Swiss grid
    double detour_grid_mm = 0.20;
    bool enable_cg_alns = true;
    double alns_budget_ms = 250.0;
    int pathfinder_iters = 4;
    int ot_max_iters = 12;
    double porosity_strength = 1.0;
    int num_threads = 0;             // 0 = OpenMP default
    std::vector<int> explicit_nuclei;
    std::vector<std::vector<int>> explicit_couples;
    // Incremental warm-start fields
    bool incremental = false;
    std::vector<Pose> warm_poses;    // empty or size == board.parts.size()
    std::vector<int> dirty_parts;    // part ids to rip-up & re-place
};

struct AutoConditioning {
    std::vector<std::vector<int>> rigid_couples;
    std::vector<BranchSpec> branches;
    double scale_diag_mm = 40.0;
    // Per part_id: [N, S, E, W] pin-edge demand
    std::vector<std::array<float, 4>> pin_edge_demand;
};

enum class RelKind : uint8_t {
    FixedAnchor = 0,
    IcCore = 1,
    FlyingCap = 2,
    HotLoop = 3,
    OscTank = 4,
    EsdGuard = 5,
    Decouples = 6,
    RcSnubber = 7,
    ResistorLadder = 8,
    PinShunt = 9,
    SeriesInline = 10,
    PullBias = 11,
    Misc = 12,
};

struct PinRef {
    int part = -1;
    int pad = -1; // -1 means part center
};

struct PartRelationMeta {
    RelKind kind = RelKind::Misc;
    int priority = 3;         // 0=IC/critical, 1=ESD/decap/motif/shunt, 2=inline/bias, 3=misc
    int sub_order = 6;        // 0=pin_loop, 1=esd, 2=decap, 3=motif, 4=inline, 5=bias, 6=misc
    int anchor_part = -1;     // primary owner IC or connector
    int decap_rail_pad = -1;  // cap's own rail pad index
    int decap_gnd_pad = -1;   // cap's own GND pad index
    PinRef decap_target{};    // exact (owner_part, owner_pad) for Decouples
    std::vector<PinRef> src_pins;
    std::vector<PinRef> dst_pins;
    double target_bias = 0.0; // 0.0=hug src, 0.15=ESD inward, 0.25=driver-biased, 0.50=midpoint
    bool porosity_exempt = false;
    int motif_partner = -1;   // predecessor in 2-3 part rc_snubber / resistor_ladder motif
};

struct ActiveEdge {
    int a = -1;
    int b = -1;
    double weight = 0.0;
};

struct IndirectLink {
    int my_pad = -1;
    int peer_part = -1;
    int peer_pad = -1;
    double weight = 0.0;
};

struct PinRelationPlan {
    std::vector<int> movable_actives;     // active movable ICs (shell 0)
    std::vector<int> fixed_anchors;       // fixed ports/ICs/OPP_
    std::vector<PartRelationMeta> parts;  // indexed by part_id
    std::vector<ActiveEdge> active_edges; // bus + diff + power + collapsed 1-hop inline
    std::vector<std::vector<IndirectLink>> indirect_links; // indexed by part_id
    std::vector<double> local_reserve_mm2; // indexed by part_id (replaces Voronoi area)
    std::vector<double> active_degree;     // indexed by part_id
    std::vector<uint8_t> is_power_net;     // indexed by net_id
    std::vector<std::vector<uint8_t>> pin_roles;            // [part_id][pad_idx]
    std::vector<std::vector<uint8_t>> exempt_porosity_pins; // [part_id][pad_idx]
    // Canonical SLR1 metadata
    std::vector<int> owner1;               // indexed by part_id, -1 if none
    std::vector<int> shell;                // indexed by part_id: 0=IC/anchor, 1=Tier0/1, 2=inline/bias, 3=misc
    std::vector<uint8_t> is_bridge;        // indexed by part_id (1 for SeriesInline)
};

struct ActiveHaloResult {
    std::vector<double> cx_nm;        // indexed by movable_actives k
    std::vector<double> cy_nm;
    std::vector<double> halo_r_mm;    // local breathing halo radius (mm)
    std::vector<double> reserve_mm2;  // local_reserve_mm2 (exported in SLR1 weight slot)
};

struct StaticEnv {
    int64_t sat_step = 250'000;
    int64_t sat_x0 = 0;
    int64_t sat_y0 = 0;
    int sat_nx = 0;
    int sat_ny = 0;
    // Flat row-major (sat_ny * sat_nx): 1 = blocked, 0 = free
    std::vector<uint8_t> static_grid;
    // Cached static obstacle geoms (obstacles + fixed part courtyards)
    std::vector<Poly> obs_polys;
    std::vector<int64_t> obs_gaps;
    // Cached fixed pads: (net_id, poly)
    std::vector<std::pair<int, Poly>> fixed_pads;
    int64_t max_obs_gap = 0;
};

struct BranchRouteResult {
    std::string branch_id;
    bool found = false;
    double length_mm = 1e9;
    double straight_mm = 0.0;
    bool straight_clear = false;
    double detour_ratio = 1e9;
    int via_count = 0;
    double congestion_cost = 0.0;
    std::vector<std::pair<double, double>> path_mm;
};

struct NegotiatedSummary {
    std::vector<BranchRouteResult> results;
    int unroutable_count = 0;
    int total_vias = 0;
    double worst_detour_ratio = 1.0;
    double mean_detour_ratio = 1.0;
    int overlap_cells = 0;
    double runtime_ms = 0.0;
};

struct StageTimings {
    double prep_ms = 0.0;
    double ot_ms = 0.0;
    double growth_ms = 0.0;
    double alns_ms = 0.0;
    double route_ms = 0.0;
};

struct SolveResult {
    std::vector<Pose> poses;
    std::vector<int> owner1;
    std::vector<int> shell;
    std::vector<uint8_t> is_bridge;
    // (part_id, cx_mm, cy_mm, weight_mm2) for movable nuclei
    std::vector<int> voronoi_nuclei;
    std::vector<double> voronoi_cx_mm;
    std::vector<double> voronoi_cy_mm;
    std::vector<double> voronoi_weight_mm2;
    NegotiatedSummary route_summary;
    double total_wl_mm = 0.0;
    double tier1_wl_mm = 0.0;
    int crossings = 0;
    bool hard_ok = false;
    std::string hard_error;
    uint32_t seed_used = 42;
    int alns_accepted = 0;
    double runtime_ms = 0.0;
    StageTimings timings;
};

// -------------------- slime_geom.cpp (Worker 1) --------------------
double norm_angle(double deg);
void compute_poly_meta(Poly& p);
Pt transform_pt(int64_t px, int64_t py, int64_t x0, int64_t y0, double a0,
                int64_t x1, int64_t y1, double a1);
Poly transform_poly(const Poly& src, int64_t x0, int64_t y0, double a0,
                    int64_t x1, int64_t y1, double a1);
Poly part_court_at(const PartSpec& part, const Pose& q);
Poly part_fab_at(const PartSpec& part, const Pose& q);
Pt part_pad_xy_at(const PartSpec& part, const PadSpec& pad, const Pose& q);
Poly part_pad_poly_at(const PartSpec& part, const PadSpec& pad, const Pose& q);

bool point_in_poly(const Poly& poly, int64_t px, int64_t py);
bool poly_covers_poly(const std::vector<Poly>& container_union, const Poly& inner);
double poly_distance_nm(const Poly& a, const Poly& b);
bool polys_intersect_interior(const Poly& a, const Poly& b);

StaticEnv build_static_env(const BoardData& board, int64_t sat_step_nm = 250'000);

// Summed-area table (SAT): builds (ny+1)*(nx+1) int32 integral image and queries free origins.
void build_integral_image(const uint8_t* grid, int nx, int ny, std::vector<int32_t>& I);
void query_free_sat(const std::vector<int32_t>& I, int nx, int ny,
                    int64_t x0, int64_t y0, int64_t step,
                    int64_t w_nm, int64_t h_nm,
                    std::vector<Pt>& out_origins);
void stamp_poly_grid(std::vector<uint8_t>& grid, int nx, int ny,
                     int64_t x0, int64_t y0, int64_t step,
                     const Poly& court, int64_t pad_nm, bool axis_aligned);

// Exact hard-geometry legality check for placing part `part_id` (plus optional rigid partners)
bool check_part_legal_exact(
    const BoardData& board,
    const StaticEnv& env,
    const std::vector<uint8_t>& is_placed,
    const std::vector<Poly>& placed_courts,
    const std::vector<std::vector<std::pair<int, Poly>>>& placed_pads,
    const std::vector<Pose>& placed_poses,
    int part_id,
    const Pose& pose,
    const std::vector<std::pair<int, Pose>>& rigid_extra);

// Full-board hard-geometry audit (returns empty string if 0 violations)
std::string verify_hard_geometry_cpp(const BoardData& board, const std::vector<Pose>& poses);

// -------------------- slime_router.cpp (Worker 1) --------------------
struct Seg4 {
    double x0, y0, x1, y1;
    int net_id = -1;
};

int count_segment_crossings(const std::vector<Seg4>& segs);
// Count how many existing segments `existing` each candidate segment in `cands` crosses
void count_incremental_crossings(const std::vector<Seg4>& cands,
                                 const std::vector<Seg4>& existing,
                                 std::vector<int>& out_counts);
// Build MST airwire segments for current placed parts (excluding GND and >20 pin nets)
std::vector<Seg4> build_ratsnest_segments(const BoardData& board,
                                          const std::vector<Pose>& poses,
                                          const std::vector<uint8_t>& is_placed);

class FastRouter {
public:
    FastRouter(const BoardData& board, double grid_mm = 0.20);

    // Hybrid Unilateral Monotonic (HUM) 1-detour fast probe (< 0.05 ms)
    // Returns (found, est_length_mm, straight_mm, straight_clear)
    BranchRouteResult hum_probe(const std::vector<Pose>& poses,
                                const std::vector<uint8_t>& is_placed,
                                const BranchSpec& br) const;

    // Single-branch 2-layer octilinear C++ binary-heap A* (< 0.3 ms)
    BranchRouteResult route_branch(const std::vector<Pose>& poses,
                                   const std::vector<uint8_t>& is_placed,
                                   const BranchSpec& br,
                                   double window_margin_mm = 7.0) const;

    // PathFinder-lite negotiated congestion routing across all branches
    NegotiatedSummary negotiate_branches(const std::vector<Pose>& poses,
                                         const std::vector<uint8_t>& is_placed,
                                         const std::vector<BranchSpec>& branches,
                                         int max_iters = 4,
                                         double window_margin_mm = 7.0) const;

private:
    const BoardData& board_;
    double grid_mm_;
    int64_t grid_nm_;
    int64_t x0_, y0_;
    int nx_, ny_;
    std::vector<uint8_t> static_blocked_;
};

// -------------------- slime_prep.cpp (Pin-Relation IR & Halos) --------------------
AutoConditioning auto_condition_board(const BoardData& board, const SolverConfig& cfg);

PinRelationPlan build_pin_relation_plan(const BoardData& board, const SolverConfig& cfg);

ActiveHaloResult compute_active_halo_targets(const BoardData& board,
                                             const StaticEnv& env,
                                             const PinRelationPlan& plan,
                                             uint32_t seed = 42);

// DPS cyclic boundary pin-order + indirect 1-hop + crossing score for an active IC pose (lower is better)
double score_active_dps_pose(const BoardData& board,
                             const PinRelationPlan& plan,
                             const std::vector<Pose>& poses,
                             const std::vector<uint8_t>& is_placed,
                             const std::vector<std::pair<double, double>>& macro_xy_nm,
                             int active_id,
                             const Pose& cand_pose);

// Signal-only pin-escape porosity field (protects fine-pitch QFN signal rows; exempts power/flying-cap pins)
std::vector<float> compute_signal_porosity_field(const BoardData& board,
                                                 const StaticEnv& env,
                                                 const PinRelationPlan& plan,
                                                 const std::vector<Pose>& poses,
                                                 const std::vector<uint8_t>& is_placed,
                                                 double strength = 1.0);

// Fine-pitch IC escape standoff in nm (> gap_nm for <=0.55 mm pitch QFNs, == gap_nm otherwise)
int64_t fine_pitch_standoff_nm(const PartSpec& part, int64_t gap_nm);

// -------------------- slime_solver.cpp (Worker 3) --------------------
SolveResult solve_single_seed(const BoardData& board,
                              const SolverConfig& cfg,
                              uint32_t seed,
                              const StaticEnv* shared_env = nullptr,
                              const FastRouter* shared_router = nullptr);

SolveResult solve_portfolio(const BoardData& board, const SolverConfig& cfg);

SolveResult solve_incremental(const BoardData& board, const SolverConfig& cfg);

// -------------------- Binary Wire Codec (Worker 3 / Worker 4 shared) --------------------
// Encodes/decodes BoardData + SolverConfig <-> compact binary buffer, and SolveResult <-> binary buffer
bool decode_solve_request(const uint8_t* data, size_t len, BoardData& out_board, SolverConfig& out_cfg, std::string& err);
std::vector<uint8_t> encode_solve_response(const SolveResult& res);

} // namespace slime
