#include "slime_capi.h"
#include "slime_wire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <tuple>

using namespace slime;

namespace {
#define CHECK(cond) do { if (!(cond)) throw std::runtime_error(#cond); } while (false)

Poly rect(int64_t x, int64_t y, int64_t w, int64_t h) {
    Poly p;
    p.outer = {{x-w/2, y-h/2}, {x+w/2, y-h/2}, {x+w/2, y+h/2}, {x-w/2, y+h/2}};
    compute_poly_meta(p);
    return p;
}

BoardData fixture() {
    BoardData b;
    b.name = "two onions";
    b.edge_polys = {rect(18*NM, 12*NM, 36*NM, 24*NM)};
    b.allowed_polys = {rect(18*NM, 12*NM, 35*NM, 23*NM)};
    auto part = [&](const char* ref, int x, int y, bool fixed, bool passive) {
        PartSpec p;
        p.id = int(b.parts.size()); p.ref = ref; p.fixed = fixed;
        p.can_rotate = !fixed; p.is_two_pin = passive;
        p.x0_nm = x*NM; p.y0_nm = y*NM;
        p.court0 = rect(x*NM, y*NM, passive ? 2*NM : 4*NM, passive ? NM : 4*NM);
        p.allowed_angles = {0, 90, 180, 270};
        b.parts.push_back(p);
    };
    part("J1", 3, 12, true, false);
    part("U1", 12, 12, false, false);
    part("U2", 26, 12, false, false);
    part("C1", 11, 5, false, true);
    part("R1", 16, 19, false, true);
    part("R2", 19, 19, false, true);
    part("R3", 22, 19, false, true);
    part("R4", 30, 6, false, true);
    b.parts[7].can_rotate = false;
    auto wire = [&](const char* name, int tier, int a, int c, int dx, int dy, int ex, int ey) {
        NetSpec n;
        n.id = int(b.nets.size()); n.name = name; n.tier = tier; n.weight = tier == 1 ? 15 : 6;
        auto pin = [&](int i, int u, int v) {
            auto& p = b.parts[i];
            int k = int(p.pads.size());
            int64_t x = p.x0_nm + u*NM/10, y = p.y0_nm + v*NM/10;
            p.pads.push_back({std::to_string(k+1), n.id, name, x, y, rect(x, y, NM/2, NM/2), k});
            n.pins.emplace_back(i, k);
        };
        pin(a, dx, dy); pin(c, ex, ey);
        b.nets.push_back(n);
    };
    wire("IN", 2, 0, 1, 15, 0, -15, 0);
    wire("LOCAL", 1, 1, 3, 0, -15, -6, 0);
    wire("OUT", 2, 1, 4, 15, 0, -6, 0);
    wire("A", 3, 4, 5, 6, 0, -6, 0);
    wire("B", 3, 5, 6, 6, 0, -6, 0);
    wire("ADC", 2, 6, 2, 6, 0, -15, 0);
    wire("LOAD", 3, 2, 7, 15, 0, -6, 0);
    wire("GND", 3, 3, 7, 6, 0, 6, 0);
    b.explicit_branches = {{"input", 0, "IN", 0, 0, 1, 0, .18, 6, false}};
    return b;
}

bool same(Pose a, Pose b) {
    return a.x_nm == b.x_nm && a.y_nm == b.y_nm && a.ang_deg == b.ang_deg;
}

auto rank_result(const SolveResult& r) {
    const auto& s = r.route_summary;
    int detour_band = s.worst_detour_ratio <= 1.15
        ? 0
        : int(std::ceil((std::min(s.worst_detour_ratio, 100.0) - 1.15) / 0.05));
    return std::tuple(!r.hard_ok, s.unroutable_count, s.overlap_cells, detour_band,
                      s.total_vias, r.crossings, r.total_wl_mm, s.worst_detour_ratio);
}

void check_result(const BoardData& b, const SolveResult& r) {
    if (!r.hard_ok) throw std::runtime_error(r.hard_error);
    CHECK(r.poses.size() == b.parts.size());
    CHECK(verify_hard_geometry_cpp(b, r.poses).empty());
    CHECK(same(r.poses[0], {3*NM, 12*NM, 0}));
    CHECK(r.poses[7].ang_deg == 0);
    CHECK(r.shell[1] == 0 && r.shell[2] == 0);
    CHECK(r.poses[5].x_nm - r.poses[4].x_nm == 3*NM);
    CHECK(r.poses[5].y_nm == r.poses[4].y_nm);
    CHECK(!r.route_summary.results.empty());
    CHECK(r.tier1_wl_mm > 0 && r.total_wl_mm > r.tier1_wl_mm);
    auto segs = build_ratsnest_segments(b, r.poses, std::vector<uint8_t>(b.parts.size(), 1));
    CHECK(r.crossings == count_segment_crossings(segs));
    double length = 0, local = 0;
    for (const auto& net : b.nets) {
        if (net.name == "GND") continue;
        CHECK(net.pins.size() == 2);
        auto [i,j] = net.pins.front();
        auto [k,l] = net.pins.back();
        Pt a = part_pad_xy_at(b.parts[i],b.parts[i].pads[j],r.poses[i]);
        Pt z = part_pad_xy_at(b.parts[k],b.parts[k].pads[l],r.poses[k]);
        double d = std::hypot(z.x-a.x,z.y-a.y)/NM;
        length += d;
        if (net.tier == 1) local += d;
    }
    CHECK(std::abs(length - r.total_wl_mm) < 1e-6);
    CHECK(std::abs(local - r.tier1_wl_mm) < 1e-6);
    CHECK(r.runtime_ms > 0 && r.timings.route_ms > 0);
}

// Encode the fixture independently of the decoder, including the warm-start tail.
std::vector<uint8_t> request(const BoardData& b, const SolverConfig& cfg, uint32_t mode) {
    wire::Writer w;
    auto ints = [&](const auto& xs) { w.u32(xs.size()); for (auto x : xs) w.i32(x); };
    auto poly = [&](const Poly& p) {
        w.u32(p.outer.size());
        for (Pt pt : p.outer) { w.i64(pt.x); w.i64(pt.y); }
        w.u32(p.holes.size());
        for (const auto& h : p.holes) {
            w.u32(h.size());
            for (Pt pt : h) { w.i64(pt.x); w.i64(pt.y); }
        }
    };
    w.raw("SL01", 4); w.u32(mode); w.str(b.name); w.u8(b.face);
    w.i64(b.gap_nm); w.i64(b.copper_gap_nm); w.i64(b.ink_pad_gap_nm); w.i64(b.ink_fab_gap_nm);
    w.u8(0); w.i64(0); w.i64(0); w.u32(0); w.u32(0);
    w.u32(1); poly(b.edge_polys[0]); w.u32(1); poly(b.allowed_polys[0]); w.u32(0);
    w.u32(b.parts.size());
    for (const auto& p : b.parts) {
        w.i32(p.id); w.str(p.ref); w.u8(p.fixed | (p.can_rotate << 1) | (p.is_two_pin << 2));
        w.i64(p.x0_nm); w.i64(p.y0_nm); w.f64(p.ang0_deg); w.str(p.role); poly(p.court0);
        w.u32(p.allowed_angles.size()); for (double a : p.allowed_angles) w.f64(a);
        w.u32(p.pads.size());
        for (const auto& d : p.pads) {
            w.str(d.num); w.i32(d.net_id); w.str(d.net_name); w.i64(d.x0_nm); w.i64(d.y0_nm);
            w.i32(d.index); poly(d.poly0);
        }
    }
    w.u32(0); w.u32(0); w.u32(b.nets.size());
    for (const auto& n : b.nets) {
        w.i32(n.id); w.str(n.name); w.i32(n.tier); w.f64(n.weight); w.f64(n.width_mm);
        w.u32(n.pins.size()); for (auto [i, j] : n.pins) { w.i32(i); w.i32(j); }
    }
    w.u32(b.explicit_branches.size());
    for (const auto& br : b.explicit_branches) {
        w.str(br.id); w.i32(br.net_id); w.str(br.net_name); w.i32(br.part_a); w.i32(br.pad_a);
        w.i32(br.part_b); w.i32(br.pad_b); w.f64(br.width_mm); w.f64(br.weight); w.u8(br.front_only);
    }
    ints(cfg.seeds); w.i32(cfg.angle_mode); w.i64(cfg.sat_step_nm); w.f64(cfg.detour_grid_mm);
    w.u8(cfg.enable_cg_alns); w.f64(cfg.alns_budget_ms); w.i32(cfg.pathfinder_iters);
    w.i32(cfg.ot_max_iters); w.f64(cfg.porosity_strength); w.i32(cfg.num_threads);
    ints(cfg.explicit_nuclei);
    w.u32(cfg.explicit_couples.size()); for (const auto& c : cfg.explicit_couples) ints(c);
    w.u8(mode == 2); w.u32(cfg.warm_poses.size());
    for (auto q : cfg.warm_poses) { w.i64(q.x_nm); w.i64(q.y_nm); w.f64(q.ang_deg); }
    ints(cfg.dirty_parts);
    return w.buf;
}

void roundtrip(const std::vector<uint8_t>& req, const SolveResult* expected) {
    uint8_t* buf = nullptr;
    size_t len = 0;
    int rc = slime_solve_binary(req.data(), req.size(), &buf, &len);
    CHECK(buf && len >= 8 && std::memcmp(buf, "SLR1", 4) == 0);
    wire::Reader r{buf, len, 4, true};
    uint32_t status = r.u32();
    if (!expected) {
        CHECK(rc != 0 && status != 0 && !r.str().empty());
    } else {
        CHECK(rc == 0 && status == 0 && r.u8() == 1 && r.str().empty());
        CHECK(r.u32() == expected->seed_used);
        r.i32(); for (int i = 0; i < 6; ++i) r.f64();
        CHECK(r.f64() == expected->total_wl_mm && r.f64() == expected->tier1_wl_mm);
        CHECK(r.i32() == expected->crossings && r.u32() == expected->poses.size());
        for (auto q : expected->poses) CHECK(same(q, {r.i64(), r.i64(), r.f64()}));
    }
    CHECK(r.ok);
    slime_free_buffer(buf);
}

void report(const char* label, const SolveResult& r) {
    const auto& t = r.timings;
    std::printf("%s seed=%u total=%.3f prep=%.3f ot=%.3f growth=%.3f alns=%.3f route=%.3f ms "
                "accepted=%d failed=%d worst=%.4f crossings=%d vias=%d wl=%.4f mm\n", label,
                r.seed_used, r.runtime_ms, t.prep_ms, t.ot_ms, t.growth_ms, t.alns_ms, t.route_ms,
                r.alns_accepted, r.route_summary.unroutable_count, r.route_summary.worst_detour_ratio,
                r.crossings, r.route_summary.total_vias, r.total_wl_mm);
}
// SAT sees empty courtyard sites on the left, but exact ink clearance fails
// there. The only valid origin is off the center grid in this narrow strip.
void test_full_scan() {
    BoardData b;
    b.edge_polys = {rect(6*NM, 3*NM, 12*NM, 6*NM)};
    b.allowed_polys = {rect(6*NM, 2625000, 12*NM, 1250000)};
    b.ink_polys = {rect(4*NM, 3*NM, 8*NM, 4*NM)};
    PartSpec p;
    p.ref = "R1"; p.can_rotate = false;
    p.x0_nm = NM; p.y0_nm = 1600000; // native is outside the strip
    p.court0 = rect(p.x0_nm, p.y0_nm, 1700000, 1200000);
    p.has_fab = true; p.fab0 = p.court0;
    b.parts.push_back(p);
    SolverConfig cfg;
    cfg.enable_cg_alns = false;
    auto r = solve_single_seed(b,cfg,15);
    CHECK(r.hard_ok && r.poses[0].x_nm > 8*NM);
    CHECK(r.poses[0].y_nm >= 2600000 && r.poses[0].y_nm <= 2650000);
}

void test_errors(BoardData b, SolverConfig cfg) {
    auto malformed = request(b,cfg,1);
    malformed[0] = 'X'; roundtrip(malformed,nullptr);
    malformed[0] = 'R'; malformed.push_back(1); roundtrip(malformed,nullptr);
    // Last count is dirty_parts; malformed lengths must be rejected before resize.
    auto short_req = request(b,cfg,1);
    std::fill(short_req.end()-4,short_req.end(),0xff);
    roundtrip(short_req,nullptr);
    // Trailing byte must be rejected directly by slime_wire.hpp decoder.
    {
        auto trailing = request(b,cfg,1);
        trailing.push_back(0x42);
        roundtrip(trailing,nullptr);
        BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
        CHECK(!decode_solve_request_with_mode(trailing.data(), trailing.size(), dmode, db, dc, derr));
    }
    // Reader::need must not wrap around when pos + k overflows size_t.
    {
        uint8_t dummy[8]{};
        wire::Reader r{dummy, sizeof(dummy), 4, true};
        CHECK(!r.need(std::numeric_limits<size_t>::max()));
        CHECK(!r.ok);
    }
    // Null out-pointer checks for both C ABI entrypoints (including non-CUDA Physarum stub).
    {
        size_t len = 42;
        uint8_t* ptr = reinterpret_cast<uint8_t*>(0x1);
        CHECK(slime_solve_binary(nullptr,0,nullptr,&len) == 1 && len == 0);
        CHECK(slime_physarum_solve_binary(nullptr,0,nullptr,&len) == 1 && len == 0);
        CHECK(slime_physarum_solve_binary(nullptr,0,&ptr,nullptr) == 1 && ptr == nullptr);
        CHECK(slime_physarum_solve_binary(nullptr,0,nullptr,nullptr) == 1);
    }
    // Invalid mode directly rejected by slime_wire.hpp.
    {
        auto bad_mode = request(b,cfg,3);
        BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
        CHECK(!decode_solve_request_with_mode(bad_mode.data(), bad_mode.size(), dmode, db, dc, derr));
    }
    // Adversarial early count inflation in a short SL01 frame must fail without bad_alloc.
    {
        std::vector<uint8_t> bomb(16, 0);
        std::memcpy(bomb.data(), SLIME_MAGIC_SL01, 4);
        // mode=0, name="" (len=0), then bogus datum count after header fields
        bomb.resize(8 + 4 + 1 + 32 + 1 + 16 + 4, 0);
        std::fill(bomb.end() - 4, bomb.end(), 0xff);
        BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
        CHECK(!decode_solve_request_with_mode(bomb.data(), bomb.size(), dmode, db, dc, derr));
    }
    // Negative gaps and extreme coordinates must be rejected.
    {
        auto bad = b; bad.gap_nm = -1; roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.copper_gap_nm = -5; roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.ink_pad_gap_nm = -1; roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.ink_fab_gap_nm = -1; roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.parts[0].x0_nm = proto::kMaxCoordNm + 1; roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.parts[0].y0_nm = -(proto::kMaxCoordNm + 1); roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.edge_polys[0].outer[0].x = proto::kMaxCoordNm + 100; roundtrip(request(bad,cfg,0),nullptr);
        bad = b; bad.obstacles.push_back({"neg", "drill", rect(5*NM,5*NM,NM,NM), -1});
        CHECK(!verify_hard_geometry_cpp(bad, {
            {3*NM,12*NM,0},{12*NM,12*NM,0},{26*NM,12*NM,0},{11*NM,5*NM,0},
            {16*NM,19*NM,0},{19*NM,19*NM,0},{22*NM,19*NM,0},{30*NM,6*NM,0}
        }).empty());
    }
    // Resource/DoS cap rejections in validate().
    {
        auto bad_cfg = cfg; bad_cfg.num_threads = proto::kMaxNumThreads + 1; roundtrip(request(b,bad_cfg,0),nullptr);
        bad_cfg = cfg; bad_cfg.num_threads = -1; roundtrip(request(b,bad_cfg,0),nullptr);
        bad_cfg = cfg; bad_cfg.seeds.assign(proto::kMaxSeeds + 1, 1); roundtrip(request(b,bad_cfg,0),nullptr);
        bad_cfg = cfg; bad_cfg.pathfinder_iters = proto::kMaxPathfinderIters + 1; roundtrip(request(b,bad_cfg,0),nullptr);
        bad_cfg = cfg; bad_cfg.ot_max_iters = proto::kMaxOtIters + 1; roundtrip(request(b,bad_cfg,0),nullptr);
        bad_cfg = cfg; bad_cfg.alns_budget_ms = proto::kMaxAlnsBudgetMs + 1.0; roundtrip(request(b,bad_cfg,0),nullptr);
        bad_cfg = cfg; bad_cfg.alns_budget_ms = -1.0; roundtrip(request(b,bad_cfg,0),nullptr);
    }
    // Centralized ground-net classification parity.
    {
        CHECK(is_ground_net("GND"));
        CHECK(is_ground_net("gnd"));
        CHECK(is_ground_net("/GND"));
        CHECK(is_ground_net("/pwr/sub/agnd"));
        CHECK(is_ground_net("DGND"));
        CHECK(is_ground_net("pgnd"));
        CHECK(is_ground_net("GNDA"));
        CHECK(is_ground_net("GNDD"));
        CHECK(is_ground_net("GNDP"));
        CHECK(is_ground_net("/analog/VSS"));
        CHECK(is_ground_net("AVSS"));
        CHECK(is_ground_net("DVSS"));
        CHECK(!is_ground_net("GND_SENSE"));
        CHECK(!is_ground_net("VCC"));
        CHECK(!is_ground_net("SWDIO"));
    }
    // Invalid board face, angle_mode, porosity_strength, and extreme warm_poses coords.
    {
        auto bad = b; bad.face = 'X'; roundtrip(request(bad,cfg,1),nullptr);
        auto bad_cfg = cfg; bad_cfg.angle_mode = 3; roundtrip(request(b,bad_cfg,1),nullptr);
        bad_cfg = cfg; bad_cfg.angle_mode = -1; roundtrip(request(b,bad_cfg,1),nullptr);
        bad_cfg = cfg; bad_cfg.porosity_strength = -0.1; roundtrip(request(b,bad_cfg,1),nullptr);
        bad_cfg = cfg;
        bad_cfg.warm_poses.clear();
        for (const auto& p : b.parts) bad_cfg.warm_poses.push_back({p.x0_nm, p.y0_nm, p.ang0_deg});
        bad_cfg.warm_poses[1].x_nm = proto::kMaxCoordNm + 1;
        roundtrip(request(b,bad_cfg,2),nullptr);
    }
    // B8: Extreme INT64_MIN / INT64_MAX ring coordinates (outer & hole) must be rejected
    // inside slime_wire.hpp BEFORE compute_poly_meta() arithmetic, while exact +/-kMaxCoordNm passes.
    {
        constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
        constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
        constexpr int64_t kLim = proto::kMaxCoordNm;
        const std::vector<Pt> extrema_ring = {
            {kMin, kMin}, {kMax, kMin}, {kMax, kMax}, {kMin, kMax}
        };

        // Direct Reader::poly() throws std::runtime_error("coordinate out of bounds") on outer & hole.
        auto encode_raw_poly = [](const std::vector<Pt>& outer, const std::vector<std::vector<Pt>>& holes) {
            wire::Writer w;
            w.u32(wire::Writer::checked_u32(outer.size()));
            for (Pt pt : outer) { w.i64(pt.x); w.i64(pt.y); }
            w.u32(wire::Writer::checked_u32(holes.size()));
            for (const auto& h : holes) {
                w.u32(wire::Writer::checked_u32(h.size()));
                for (Pt pt : h) { w.i64(pt.x); w.i64(pt.y); }
            }
            return w.buf;
        };
        for (const auto& raw : {
                encode_raw_poly(extrema_ring, {}),
                encode_raw_poly({{0, 0}, {10*NM, 0}, {10*NM, 10*NM}, {0, 10*NM}}, {extrema_ring}),
                encode_raw_poly({{kLim + 1, 0}, {0, 0}, {0, 10}}, {}),
                encode_raw_poly({{0, -(kLim + 1)}, {0, 0}, {10, 0}}, {}),
            }) {
            wire::Reader r{raw.data(), raw.size(), 0, true};
            bool threw = false;
            try {
                (void)r.poly();
            } catch (const std::runtime_error& e) {
                threw = std::string(e.what()).find("coordinate out of bounds") != std::string::npos;
            }
            CHECK(threw && !r.ok);
        }

        // SL01 decoder + C ABI roundtrip reject outer & hole extreme rings before compute_poly_meta.
        {
            auto bad = b;
            bad.edge_polys[0].outer = extrema_ring;
            auto req = request(bad, cfg, 1);
            BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
            CHECK(!decode_solve_request_with_mode(req.data(), req.size(), dmode, db, dc, derr));
            CHECK(derr.find("coordinate out of bounds") != std::string::npos);
            roundtrip(req, nullptr);
        }
        {
            auto bad = b;
            bad.edge_polys[0].holes = {extrema_ring};
            auto req = request(bad, cfg, 1);
            BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
            CHECK(!decode_solve_request_with_mode(req.data(), req.size(), dmode, db, dc, derr));
            CHECK(derr.find("coordinate out of bounds") != std::string::npos);
            roundtrip(req, nullptr);
        }
        // In-range boundary control: exact +/-kMaxCoordNm outer + hole decodes cleanly with finite area.
        {
            auto bound = b;
            bound.edge_polys[0].outer = {{-kLim, -kLim}, {kLim, -kLim}, {kLim, kLim}, {-kLim, kLim}};
            bound.edge_polys[0].holes = {{{-kLim / 2, -kLim / 2}, {kLim / 2, -kLim / 2},
                                          {kLim / 2, kLim / 2}, {-kLim / 2, kLim / 2}}};
            auto req = request(bound, cfg, 1);
            BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
            CHECK(decode_solve_request_with_mode(req.data(), req.size(), dmode, db, dc, derr));
            CHECK(db.edge_polys.size() == 1);
            CHECK(db.edge_polys[0].bbox.x0 == -kLim && db.edge_polys[0].bbox.x1 == kLim);
            CHECK(db.edge_polys[0].bbox.y0 == -kLim && db.edge_polys[0].bbox.y1 == kLim);
            CHECK(std::isfinite(db.edge_polys[0].area_mm2) && db.edge_polys[0].area_mm2 > 0.0);
        }
    }
    // B11: Excessive explicit_nuclei and dense affinity/diffusion matrix caps rejected cleanly.
    {
        auto bad_cfg = cfg;
        bad_cfg.explicit_nuclei.assign(proto::kMaxNuclei + 1, 1);
        auto req = request(b, bad_cfg, 1);
        BoardData db; SolverConfig dc; std::string derr; uint32_t dmode = 0;
        CHECK(!decode_solve_request_with_mode(req.data(), req.size(), dmode, db, dc, derr));
        roundtrip(req, nullptr);

        bool threw_solver = false;
        try {
            (void)solve_single_seed(b, bad_cfg, 42);
        } catch (const std::invalid_argument&) {
            threw_solver = true;
        }
        CHECK(threw_solver);

        bool threw_peel = false;
        try {
            (void)peel_circuit_web(b, bad_cfg.explicit_nuclei);
        } catch (const std::invalid_argument&) {
            threw_peel = true;
        }
        CHECK(threw_peel);

        // Oversized parts * nuclei (600 fixed 2-pad parts -> 600 * 600 = 360,000 > kMaxAffinityElements).
        BoardData dense_b;
        dense_b.edge_polys = {rect(50*NM, 50*NM, 100*NM, 100*NM)};
        dense_b.allowed_polys = dense_b.edge_polys;
        for (int i = 0; i < 600; ++i) {
            PartSpec p;
            p.id = i; p.ref = "J" + std::to_string(i + 1);
            p.fixed = true; p.can_rotate = false;
            p.x0_nm = (i % 30) * 3 * NM; p.y0_nm = (i / 30) * 3 * NM;
            p.court0 = rect(p.x0_nm, p.y0_nm, NM, NM);
            p.pads.push_back({"1", -1, "", p.x0_nm, p.y0_nm, rect(p.x0_nm, p.y0_nm, NM/4, NM/4), 0});
            p.pads.push_back({"2", -1, "", p.x0_nm + NM/2, p.y0_nm, rect(p.x0_nm + NM/2, p.y0_nm, NM/4, NM/4), 1});
            dense_b.parts.push_back(std::move(p));
        }
        bool threw_affinity = false;
        try {
            (void)peel_circuit_web(dense_b, {});
        } catch (const std::length_error&) {
            threw_affinity = true;
        }
        CHECK(threw_affinity);
        SolverConfig dense_cfg;
        dense_cfg.seeds = {42}; dense_cfg.enable_cg_alns = false;
        roundtrip(request(dense_b, dense_cfg, 1), nullptr);

        // Oversized harmonic diffusion system: 1 fixed nucleus + 2100 connected movable parts
        // -> nt = 2100, nt * (nt + 1) = 4,412,100 > kMaxDiffusionElements (rejected pre-alloc).
        BoardData diff_b;
        diff_b.edge_polys = {rect(50*NM, 50*NM, 100*NM, 100*NM)};
        diff_b.allowed_polys = diff_b.edge_polys;
        {
            PartSpec anchor;
            anchor.id = 0; anchor.ref = "J1"; anchor.fixed = true; anchor.can_rotate = false;
            anchor.court0 = rect(NM, NM, NM, NM);
            anchor.pads.push_back({"1", 0, "N0", NM, NM, rect(NM, NM, NM/4, NM/4), 0});
            anchor.pads.push_back({"2", -1, "", NM, NM, rect(NM, NM, NM/4, NM/4), 1});
            diff_b.parts.push_back(std::move(anchor));
            for (int i = 1; i <= 2100; ++i) {
                PartSpec p;
                p.id = i; p.ref = "R" + std::to_string(i); p.is_two_pin = true;
                p.court0 = rect(2*NM, 2*NM, NM, NM);
                p.pads.push_back({"1", i - 1, "N" + std::to_string(i - 1), 2*NM, 2*NM, rect(2*NM, 2*NM, NM/4, NM/4), 0});
                p.pads.push_back({"2", i, "N" + std::to_string(i), 2*NM, 2*NM, rect(2*NM, 2*NM, NM/4, NM/4), 1});
                diff_b.parts.push_back(std::move(p));
                diff_b.nets.push_back({i - 1, "N" + std::to_string(i - 1), 3, 1.0, 0.18, {{i - 1, (i == 1 ? 0 : 1)}, {i, 0}}});
            }
        }
        bool threw_diff = false;
        try {
            (void)peel_circuit_web(diff_b, {});
        } catch (const std::length_error&) {
            threw_diff = true;
        }
        CHECK(threw_diff);

        // Oversized parts count (> kMaxParts) rejected by peel_circuit_web, solver, and SL01 decode.
        BoardData many_b;
        many_b.edge_polys = {rect(50*NM, 50*NM, 100*NM, 100*NM)};
        many_b.allowed_polys = many_b.edge_polys;
        many_b.parts.resize(proto::kMaxParts + 1);
        for (size_t i = 0; i < many_b.parts.size(); ++i) {
            many_b.parts[i].id = int(i);
            many_b.parts[i].ref = "R" + std::to_string(i);
            many_b.parts[i].court0 = rect(NM, NM, NM/2, NM/2);
        }
        bool threw_parts_peel = false;
        try {
            (void)peel_circuit_web(many_b, {});
        } catch (const std::invalid_argument&) {
            threw_parts_peel = true;
        }
        CHECK(threw_parts_peel);
        bool threw_parts_solve = false;
        try {
            (void)solve_single_seed(many_b, dense_cfg, 42);
        } catch (const std::invalid_argument&) {
            threw_parts_solve = true;
        }
        CHECK(threw_parts_solve);
        auto many_req = request(many_b, dense_cfg, 1);
        CHECK(!decode_solve_request_with_mode(many_req.data(), many_req.size(), dmode, db, dc, derr));
    }
    cfg.sat_step_nm = 0; roundtrip(request(b,cfg,0),nullptr);
    cfg.sat_step_nm = 250000; b.nets[0].pins[0].second = -1;
    roundtrip(request(b,cfg,0),nullptr);
}

void test_new_invariants() {
    // 1. allowed_angles enforcement in verify_hard_geometry_cpp and angle_mode=1/2 solver.
    {
        auto b = fixture();
        b.parts[3].allowed_angles = {90.0, 270.0};
        std::vector<Pose> bad_poses;
        for (const auto& p : b.parts) bad_poses.push_back({p.x0_nm, p.y0_nm, p.ang0_deg});
        CHECK(verify_hard_geometry_cpp(b, bad_poses).starts_with("forbidden_angle:C1"));
        for (int am : {1, 2}) {
            SolverConfig cfg;
            cfg.angle_mode = am;
            cfg.enable_cg_alns = false;
            b.has_circle_center = (am == 2);
            b.circle_cx_nm = 18 * NM;
            b.circle_cy_nm = 12 * NM;
            auto r = solve_single_seed(b, cfg, 7);
            CHECK(r.hard_ok);
            const double ang = norm_angle(r.poses[3].ang_deg);
            CHECK(ang == 90.0 || ang == 270.0);
        }
    }

    // 2. Rotated moving_rule (keep_angle_fixed=false) rotates around owner origin & skips OPP_.
    {
        BoardData b;
        b.edge_polys = b.allowed_polys = {rect(10*NM, 10*NM, 20*NM, 20*NM)};
        PartSpec p0;
        p0.id = 0; p0.ref = "J_MOV"; p0.fixed = false; p0.can_rotate = true;
        p0.x0_nm = 10*NM; p0.y0_nm = 10*NM; p0.ang0_deg = 0.0;
        p0.court0 = rect(10*NM, 10*NM, 2*NM, 2*NM);
        PartSpec p1;
        p1.id = 1; p1.ref = "R1"; p1.fixed = true; p1.can_rotate = false;
        p1.x0_nm = 10*NM; p1.y0_nm = 7*NM; p1.ang0_deg = 0.0;
        p1.court0 = rect(10*NM, 7*NM, 2*NM, 2*NM);
        PartSpec opp;
        opp.id = 2; opp.ref = "OPP_U9"; opp.fixed = true; opp.can_rotate = false;
        opp.x0_nm = 13*NM; opp.y0_nm = 10*NM; opp.ang0_deg = 0.0;
        opp.court0 = rect(13*NM, 10*NM, 2*NM, 2*NM);
        b.parts = {p0, p1, opp};
        // Off-center drill at (13, 10): at ang=0 it overlaps OPP_U9 (ignored!),
        // at ang=90 KiCad CCW (Y-down: dx'=dy, dy'=-dx) it rotates to (10, 7) -> collides with R1!
        b.moving_rules = {{"drill:J_MOV:0", {0}, rect(13*NM, 10*NM, NM, NM), 250000, false}};
        std::vector<Pose> q = {{10*NM, 10*NM, 0.0}, {10*NM, 7*NM, 0.0}, {13*NM, 10*NM, 0.0}};
        CHECK(verify_hard_geometry_cpp(b, q).empty());
        q[0].ang_deg = 90.0;
        CHECK(verify_hard_geometry_cpp(b, q).starts_with("moving_rule_court:drill:J_MOV:0:R1"));
        q[0].ang_deg = 180.0; // rotates drill to (7, 10), clear of R1
        CHECK(verify_hard_geometry_cpp(b, q).empty());
    }

    // 3. FastRouter blocks "rule"/"service" obstacles and forbids diagonal corner-cutting.
    {
        BoardData b;
        b.edge_polys = b.allowed_polys = {rect(10*NM, 5*NM, 20*NM, 10*NM)};
        PartSpec a, z;
        a.id = 0; a.ref = "P0"; a.x0_nm = 3*NM; a.y0_nm = 5*NM; a.court0 = rect(3*NM, 5*NM, NM, NM);
        a.pads.push_back({"1", 0, "S", 3*NM, 5*NM, rect(3*NM, 5*NM, NM/4, NM/4), 0});
        z.id = 1; z.ref = "P1"; z.x0_nm = 17*NM; z.y0_nm = 5*NM; z.court0 = rect(17*NM, 5*NM, NM, NM);
        z.pads.push_back({"1", 0, "S", 17*NM, 5*NM, rect(17*NM, 5*NM, NM/4, NM/4), 0});
        b.parts = {a, z};
        std::vector<Pose> q = {{3*NM, 5*NM, 0}, {17*NM, 5*NM, 0}};
        std::vector<uint8_t> pl = {1, 1};
        BranchSpec br{"s", 0, "S", 0, 0, 1, 0, 0.18, 1.0, true};
        for (const char* kind : {"rule", "service"}) {
            b.obstacles = {{"wall", kind, rect(10*NM, 5*NM, 2*NM, 10*NM), 200000}};
            FastRouter rt(b, 0.20);
            CHECK(!rt.route_branch(q, pl, br).found);
        }
        // Tight 1-cell-wide L-corridor around an inner blocked corner must turn orthogonally
        // (exact 11.00 mm) rather than cutting diagonally through the corner (10.883 mm).
        b.edge_polys = b.allowed_polys = {rect(10*NM, 7*NM, 20*NM, 14*NM)};
        b.obstacles = {
            {"outer_top", "cut", rect(10*NM, 2350000, 20*NM, 4700000), 200000}, // blocks y<=4.8, y=5.0 free
            {"outer_right", "cut", rect(15150000, 7*NM, 9700000, 14*NM), 200000}, // blocks x>=10.2, x=10.0 free
            {"inner_corner", "cut", rect(4850000, 9650000, 9700000, 8700000), 200000}, // blocks x<=9.8, y>=5.2
        };
        b.parts[0].x0_nm = 3*NM; b.parts[0].y0_nm = 5*NM;
        b.parts[0].pads[0].x0_nm = 3*NM; b.parts[0].pads[0].y0_nm = 5*NM;
        b.parts[0].pads[0].poly0 = rect(3*NM, 5*NM, 100000, 100000);
        b.parts[1].x0_nm = 10*NM; b.parts[1].y0_nm = 9*NM;
        b.parts[1].pads[0].x0_nm = 10*NM; b.parts[1].pads[0].y0_nm = 9*NM;
        b.parts[1].pads[0].poly0 = rect(10*NM, 9*NM, 100000, 100000);
        q = {{3*NM, 5*NM, 0}, {10*NM, 9*NM, 0}};
        FastRouter rt_diag(b, 0.20);
        auto r_diag = rt_diag.route_branch(q, pl, br);
        CHECK(r_diag.found && std::abs(r_diag.length_mm - 11.0) < 1e-6);
    }

    // 4. Multi-letter ref prefixes (LDO1, DAC1, HP1) and indirect DPS through series passives.
    {
        BoardData b;
        b.edge_polys = b.allowed_polys = {rect(15*NM, 10*NM, 30*NM, 20*NM)};
        auto add_p = [&](const char* ref, int npads, int64_t x, int64_t y, int64_t sz, bool fixed) {
            PartSpec p;
            p.id = int(b.parts.size()); p.ref = ref; p.fixed = fixed; p.can_rotate = !fixed;
            p.is_two_pin = (npads == 2);
            p.x0_nm = x; p.y0_nm = y; p.court0 = rect(x, y, sz, sz);
            for (int j = 0; j < npads; ++j) {
                int64_t px = x + ((j % 2) ? sz/3 : -sz/3);
                int64_t py = y + (j - npads/2) * (NM / 4);
                p.pads.push_back({std::to_string(j+1), -1, "", px, py, rect(px, py, NM/5, NM/5), j});
            }
            b.parts.push_back(p);
        };
        add_p("LDO1", 6, 8*NM, 10*NM, 3*NM, false);
        add_p("DAC1", 6, 16*NM, 10*NM, 3*NM, false);
        add_p("HP1", 4, 25*NM, 10*NM, 3*NM, true);
        add_p("H1", 2, 2*NM, 2*NM, 2*NM, true);
        for (int k = 0; k < 4; ++k) add_p(("R" + std::to_string(k+1)).c_str(), 2, 20*NM, (8+k)*NM, NM, false);
        // Connect LDO1 -> DAC1 and DAC1 -> R1..R4 -> HP1 (series bus)
        auto add_n = [&](const char* name, std::vector<std::pair<int,int>> pins) {
            NetSpec n;
            n.id = int(b.nets.size()); n.name = name; n.tier = 2; n.weight = 4.0;
            for (auto [pi, pj] : pins) {
                b.parts[pi].pads[pj].net_id = n.id;
                b.parts[pi].pads[pj].net_name = name;
            }
            n.pins = std::move(pins);
            b.nets.push_back(n);
        };
        add_n("VREG", {{0, 0}, {1, 0}});
        for (int k = 0; k < 4; ++k) {
            // Put DAC1's pads on its RIGHT edge (+x) facing HP1, then test 0 vs 180!
            b.parts[1].pads[k + 1].x0_nm = 16*NM + 1400000;
            b.parts[1].pads[k + 1].y0_nm = 10*NM + (k - 1.5) * 400000;
            b.parts[2].pads[k].x0_nm = 25*NM - 1400000;
            b.parts[2].pads[k].y0_nm = 10*NM + (k - 1.5) * 400000;
            add_n(("A" + std::to_string(k)).c_str(), {{1, k + 1}, {4 + k, 0}});
            add_n(("B" + std::to_string(k)).c_str(), {{4 + k, 1}, {2, k}});
        }
        auto web = peel_circuit_web(b, {});
        CHECK(std::find(web.movable_nuclei.begin(), web.movable_nuclei.end(), 0) != web.movable_nuclei.end());
        CHECK(std::find(web.movable_nuclei.begin(), web.movable_nuclei.end(), 1) != web.movable_nuclei.end());
        CHECK(std::find(web.fixed_nuclei.begin(), web.fixed_nuclei.end(), 2) != web.fixed_nuclei.end());
        CHECK(std::find(web.fixed_nuclei.begin(), web.fixed_nuclei.end(), 3) == web.fixed_nuclei.end());
        // Indirect DPS: with R1..R4 unplaced (and owned by HP1/DAC1), DAC1 at 0 deg faces HP1
        // and must score strictly better than DAC1 flipped 180 deg!
        std::vector<Pose> q;
        for (const auto& p : b.parts) q.push_back({p.x0_nm, p.y0_nm, p.ang0_deg});
        std::vector<uint8_t> pl(b.parts.size(), 0);
        pl[2] = 1; // only fixed HP1 placed
        const double s0 = score_nucleus_dps_pose(b, web, q, pl, {}, 1, {16*NM, 10*NM, 0.0});
        const double s180 = score_nucleus_dps_pose(b, web, q, pl, {}, 1, {16*NM, 10*NM, 180.0});
        CHECK(s0 < s180);
    }

    // 5. CG-ALNS 180-degree nucleus flip escape (when +90 is blocked/forbidden).
    {
        BoardData b;
        b.edge_polys = b.allowed_polys = {rect(12*NM, 10*NM, 24*NM, 20*NM)};
        PartSpec j1, u1;
        j1.id = 0; j1.ref = "J1"; j1.fixed = true; j1.can_rotate = false;
        j1.x0_nm = 4*NM; j1.y0_nm = 10*NM; j1.court0 = rect(4*NM, 10*NM, 3*NM, 6*NM);
        u1.id = 1; u1.ref = "U1"; u1.fixed = false; u1.can_rotate = true;
        u1.x0_nm = 14*NM; u1.y0_nm = 10*NM; u1.court0 = rect(14*NM, 10*NM, 4*NM, 6*NM);
        u1.allowed_angles = {0.0, 90.0, 180.0, 270.0};
        for (int k = 0; k < 4; ++k) {
            int64_t jy = 10*NM + (k - 1.5) * NM;
            j1.pads.push_back({std::to_string(k+1), k, "D" + std::to_string(k),
                               5400000, jy, rect(5400000, jy, NM/4, NM/4), k});
            // Native U1 (ang=0) puts pads on RIGHT edge in reversed order -> ang=180 untwists all 4!
            int64_t uy = 10*NM - (k - 1.5) * NM;
            u1.pads.push_back({std::to_string(k+1), k, "D" + std::to_string(k),
                               15800000, uy, rect(15800000, uy, NM/4, NM/4), k});
        }
        b.parts = {j1, u1};
        for (int k = 0; k < 4; ++k) {
            b.nets.push_back({k, "D" + std::to_string(k), 2, 8.0, 0.18, {{0, k}, {1, k}}});
        }
        // Warm-start U1 at twisted ang=0; CG-ALNS must explore +180 and untwist all 4 bus lines.
        SolverConfig cfg;
        cfg.seeds = {7};
        cfg.enable_cg_alns = true;
        cfg.alns_budget_ms = 60.0;
        cfg.warm_poses = {{4*NM, 10*NM, 0.0}, {14*NM, 10*NM, 0.0}};
        cfg.dirty_parts = {1};
        auto res = solve_incremental(b, cfg);
        CHECK(res.hard_ok);
        CHECK(norm_angle(res.poses[1].ang_deg) == 180.0);
        CHECK(res.crossings == 0);
    }
}
} // namespace

int main() try {
    auto b = fixture();
    SolverConfig cfg;
    cfg.seeds = {19, 7, 42, 31}; cfg.num_threads = 2;
    cfg.explicit_nuclei = {1, 2}; cfg.explicit_couples = {{4, 5}};
    cfg.enable_cg_alns = false;
    test_errors(b,cfg);
    test_full_scan();
    test_new_invariants();
    // A rule with a mechanical owner pins the entire group. An OT plan
    // must not overwrite the already committed other owner's native pose.
    auto pinned = b;
    pinned.moving_rules = {{"hold", {0,1}, rect(12*NM,12*NM,NM,NM), 0, true}};
    auto fixed_group = solve_single_seed(pinned,cfg,19);
    CHECK(fixed_group.hard_ok && same(fixed_group.poses[1], {12*NM,12*NM,0}));
    auto single = solve_single_seed(b, cfg, cfg.seeds.front());
    check_result(b, single); report("single", single);
    CHECK(single.voronoi_nuclei.size() == 2 && single.timings.ot_ms > 0);
    CHECK(single.alns_accepted == 0 && single.timings.alns_ms == 0);
    auto best = single;
    for (auto seed : cfg.seeds) {
        auto r = solve_single_seed(b, cfg, seed);
        if (rank_result(r) < rank_result(best)) best = r;
    }
    // Reverse the input order as well: taking whichever worker finishes
    // first, or unconditionally choosing seeds[0], must not win by accident.
    SolverConfig reversed = cfg;
    std::reverse(reversed.seeds.begin(),reversed.seeds.end());
    auto reverse_best = solve_portfolio(b,reversed);
    CHECK(rank_result(reverse_best) == rank_result(best));
    auto portfolio = solve_portfolio(b, cfg);
    check_result(b, portfolio); report("portfolio", portfolio);
    CHECK(portfolio.seed_used == best.seed_used && rank_result(portfolio) == rank_result(best));
    cfg.warm_poses = single.poses;
    cfg.warm_poses[4].x_nm = -20*NM;
    cfg.warm_poses[5].x_nm = -17*NM;
    cfg.warm_poses[0].y_nm = -NM; // never move a fixed part, even if marked dirty
    cfg.dirty_parts = {0, 5};
    auto check_warm = [&](const SolveResult& warm) {
        check_result(b, warm);
        CHECK(warm.timings.ot_ms == 0 && warm.poses[4].x_nm > 0);
        for (const auto& p : b.parts) if (p.id != 4 && p.id != 5)
            CHECK(same(warm.poses[p.id], single.poses[p.id]));
    };
    auto warm = solve_incremental(b, cfg);
    check_warm(warm); report("incremental", warm);
    CHECK(slime_version_string() && *slime_version_string());
    roundtrip(request(b, cfg, 0), &portfolio);
    roundtrip(request(b, cfg, 1), &single);
    roundtrip(request(b, cfg, 2), &warm);
    roundtrip(request(b, cfg, 3), nullptr);
    auto cut = request(b, cfg, 2); cut.pop_back(); roundtrip(cut, nullptr);
    roundtrip({}, nullptr);
    slime_free_buffer(nullptr);
    cfg.enable_cg_alns = true; cfg.alns_budget_ms = 20;
    auto refined = solve_single_seed(b, cfg, cfg.seeds.front());
    check_result(b, refined); report("single+ALNS", refined);
    CHECK(refined.timings.alns_ms > 0 && rank_result(refined) <= rank_result(single));
    auto repaired = solve_incremental(b, cfg);
    check_warm(repaired); report("incremental+ALNS", repaired);
    // Automatic hot-loop couples and explicit couples must compose
    // transitively. Dirtying the outermost member must pull U1 and C1 in,
    // leaving both other movable parts and the fixed connector alone.
    auto hot = b;
    hot.nets[1].name = "BOOT";
    SolverConfig repair = cfg;
    repair.explicit_couples = {{3,4},{4,5}};
    repair.dirty_parts = {5};
    repair.warm_poses.clear();
    for (const auto& p : b.parts) repair.warm_poses.push_back({p.x0_nm,p.y0_nm,p.ang0_deg});
    for (int i : {1,3,4,5}) repair.warm_poses[i].x_nm -= 40*NM;
    auto loop = solve_incremental(hot,repair);
    CHECK(loop.hard_ok && loop.poses[1].x_nm > 0);
    for (int i : {1,3,4,5}) {
        CHECK(loop.poses[i].x_nm - hot.parts[i].x0_nm == loop.poses[1].x_nm - hot.parts[1].x0_nm);
        CHECK(loop.poses[i].y_nm - hot.parts[i].y0_nm == loop.poses[1].y_nm - hot.parts[1].y0_nm);
        CHECK(loop.poses[i].ang_deg == hot.parts[i].ang0_deg);
    }
    for (int i : {0,2,6,7}) CHECK(same(loop.poses[i],repair.warm_poses[i]));
    cfg.dirty_parts.clear(); cfg.warm_poses = single.poses;
    auto unchanged = solve_incremental(b, cfg);
    CHECK(std::equal(unchanged.poses.begin(), unchanged.poses.end(), single.poses.begin(), same));
    cfg.warm_poses.pop_back(); roundtrip(request(b, cfg, 2), nullptr);
    b.allowed_polys = {rect(10*NM, 10*NM, NM, NM)};
    auto invalid = solve_single_seed(b, cfg, 4);
    CHECK(!invalid.hard_ok && !invalid.hard_error.empty());
    std::puts("test_solver: PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "test_solver: FAIL: %s\n", e.what());
    return 1;
}
