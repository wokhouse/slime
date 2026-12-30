#pragma once

// Exact little-endian binary wire codec shared by slime_capi.cpp, slime_server.cpp, and Python slime.py.
// Request layout:
//   magic[4] = "SL01"
//   u32 mode (0=portfolio, 1=single, 2=incremental)
//   BoardData:
//     str name, u8 face
//     i64 gap_nm, i64 copper_gap_nm, i64 ink_pad_gap_nm, i64 ink_fab_gap_nm
//     u8 has_circle_center, i64 circle_cx_nm, i64 circle_cy_nm
//     vec<i64> datum_x_nm, vec<i64> datum_y_nm
//     vec<Poly> edge_polys, vec<Poly> allowed_polys, vec<Poly> ink_polys
//     vec<PartSpec> parts:
//       i32 id, str ref, u8 flags (bit0=fixed, bit1=can_rotate, bit2=is_two_pin, bit3=has_fab),
//       i64 x0_nm, i64 y0_nm, f64 ang0_deg, str role,
//       Poly court0, [Poly fab0 if has_fab],
//       vec<f64> allowed_angles,
//       vec<PadSpec> pads: (str num, i32 net_id, str net_name, i64 x0_nm, i64 y0_nm, i32 index, Poly poly0)
//     vec<ObstacleSpec> obstacles: (str id, str kind, i64 gap_nm, Poly poly)
//     vec<MovingRuleSpec> moving_rules: (str id, u8 keep_angle_fixed, i64 gap_nm, vec<i32> owner_part_ids, Poly poly0)
//     vec<NetSpec> nets: (i32 id, str name, i32 tier, f64 weight, f64 width_mm, vec<(i32 part_id, i32 pad_idx)> pins)
//     vec<BranchSpec> explicit_branches: (str id, i32 net_id, str net_name, i32 part_a, i32 pad_a, i32 part_b, i32 pad_b, f64 width_mm, f64 weight, u8 front_only)
//   SolverConfig:
//     vec<u32> seeds, i32 angle_mode, i64 sat_step_nm, f64 detour_grid_mm,
//     u8 enable_cg_alns, f64 alns_budget_ms, i32 pathfinder_iters, i32 ot_max_iters,
//     f64 porosity_strength, i32 num_threads,
//     vec<i32> explicit_nuclei,
//     vec<vec<i32>> explicit_couples,
//     u8 incremental,
//     vec<Pose> warm_poses (i64 x_nm, i64 y_nm, f64 ang_deg),
//     vec<i32> dirty_parts
//
// Poly layout:
//   vec<(i64 x, i64 y)> outer
//   vec<vec<(i64 x, i64 y)>> holes
//
// Response layout:
//   magic[4] = "SLR1"
//   u32 status (0=ok, 1=error)
//   if status != 0: str error_msg
//   if status == 0:
//     u8 hard_ok, str hard_error
//     u32 seed_used, i32 alns_accepted
//     f64 runtime_ms, f64 prep_ms, f64 ot_ms, f64 growth_ms, f64 alns_ms, f64 route_ms
//     f64 total_wl_mm, f64 tier1_wl_mm, i32 crossings
//     vec<Pose> poses (i64 x_nm, i64 y_nm, f64 ang_deg)
//     vec<i32> owner1, vec<i32> shell, vec<u8> is_bridge
//     vec<(i32 nuc_id, f64 cx_mm, f64 cy_mm, f64 weight_mm2)> voronoi
//     NegotiatedSummary:
//       i32 unroutable_count, i32 total_vias, f64 worst_detour_ratio, f64 mean_detour_ratio,
//       i32 overlap_cells, f64 route_runtime_ms,
//       vec<BranchRouteResult>:
//         str branch_id, u8 found, f64 length_mm, f64 straight_mm, u8 straight_clear,
//         f64 detour_ratio, i32 via_count, f64 congestion_cost,
//         vec<(f64 x_mm, f64 y_mm)> path_mm

#include "slime_proto.h"
#include "slime_types.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slime {

namespace wire {

static_assert(std::endian::native == std::endian::little, "slime_wire.hpp requires little-endian host");

struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t pos = 0;
    bool ok = true;

    bool need(size_t k) {
        if (!ok || k > n - pos) { ok = false; return false; }
        return true;
    }
    bool reserve_count(uint32_t count, size_t min_elem_bytes) {
        if (!ok) return false;
        if (min_elem_bytes > 0 && static_cast<size_t>(count) > (n - pos) / min_elem_bytes) {
            ok = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return p[pos++];
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v; std::memcpy(&v, p + pos, 4); pos += 4; return v;
    }
    int32_t i32() {
        if (!need(4)) return 0;
        int32_t v; std::memcpy(&v, p + pos, 4); pos += 4; return v;
    }
    int64_t i64() {
        if (!need(8)) return 0;
        int64_t v; std::memcpy(&v, p + pos, 8); pos += 8; return v;
    }
    double f64() {
        if (!need(8)) return 0.0;
        double v; std::memcpy(&v, p + pos, 8); pos += 8; return v;
    }
    std::string str() {
        uint32_t len = u32();
        if (!need(len)) return {};
        std::string s(reinterpret_cast<const char*>(p + pos), len);
        pos += len;
        return s;
    }
    static bool coord_in_bounds(int64_t v) noexcept {
        return v >= -proto::kMaxCoordNm && v <= proto::kMaxCoordNm;
    }
    std::vector<Pt> read_ring() {
        std::vector<Pt> ring;
        uint32_t np = u32();
        if (!ok || np > 1'000'000 || !reserve_count(np, 16)) { ok = false; return ring; }
        ring.resize(np);
        for (uint32_t i = 0; i < np; ++i) {
            const int64_t x = i64();
            const int64_t y = i64();
            if (!ok) return ring;
            if (!coord_in_bounds(x) || !coord_in_bounds(y)) {
                ok = false;
                throw std::runtime_error("coordinate out of bounds");
            }
            ring[i] = {x, y};
        }
        return ring;
    }
    Poly poly() {
        Poly g;
        g.outer = read_ring();
        if (!ok) return g;
        uint32_t nh = u32();
        if (!ok || nh > 100'000 || !reserve_count(nh, 4)) { ok = false; return g; }
        g.holes.resize(nh);
        for (uint32_t h = 0; h < nh; ++h) {
            g.holes[h] = read_ring();
            if (!ok) return g;
        }
        if (ok) compute_poly_meta(g);
        return g;
    }
};

struct Writer {
    std::vector<uint8_t> buf;
    static uint32_t checked_u32(size_t v) {
        if (v > std::numeric_limits<uint32_t>::max())
            throw std::length_error("SLR1 length exceeds uint32_t");
        return static_cast<uint32_t>(v);
    }
    void u8(uint8_t v) { buf.push_back(v); }
    void u32(uint32_t v) {
        size_t o = buf.size(); buf.resize(o + 4); std::memcpy(buf.data() + o, &v, 4);
    }
    void i32(int32_t v) {
        size_t o = buf.size(); buf.resize(o + 4); std::memcpy(buf.data() + o, &v, 4);
    }
    void i64(int64_t v) {
        size_t o = buf.size(); buf.resize(o + 8); std::memcpy(buf.data() + o, &v, 8);
    }
    void f64(double v) {
        size_t o = buf.size(); buf.resize(o + 8); std::memcpy(buf.data() + o, &v, 8);
    }
    void str(const std::string& s) {
        u32(checked_u32(s.size()));
        size_t o = buf.size(); buf.resize(o + s.size());
        if (!s.empty()) std::memcpy(buf.data() + o, s.data(), s.size());
    }
    void raw(const char* s, size_t len) {
        size_t o = buf.size(); buf.resize(o + len);
        std::memcpy(buf.data() + o, s, len);
    }
};

} // namespace wire

inline bool decode_solve_request_with_mode(
    const uint8_t* data, size_t len,
    uint32_t& out_mode, BoardData& b, SolverConfig& cfg, std::string& err
) {
    if (!data || len < 8) { err = "truncated header"; return false; }
    if (len > proto::kMaxFrameBytes) { err = "SL01 frame exceeds maximum size"; return false; }
    const bool is_sl01 = (std::memcmp(data, SLIME_MAGIC_SL01, 4) == 0);
    const bool is_sl02 = (std::memcmp(data, SLIME_MAGIC_SL02, 4) == 0);
    if (!is_sl01 && !is_sl02) { err = "bad magic (expected SL01 or SL02)"; return false; }
    wire::Reader r{data, len, 4, true};
    out_mode = r.u32();
    if (!r.ok || out_mode > 2) { err = "unknown solve mode"; return false; }

    auto fail = [&](const char* msg) { err = msg; return false; };

    try {
    b = BoardData{};
    b.name = r.str();
    b.face = static_cast<char>(r.u8());
    if (!r.ok || (b.face != 'F' && b.face != 'B')) return fail("invalid board face in SL01 request");
    b.gap_nm = r.i64();
    b.copper_gap_nm = r.i64();
    b.ink_pad_gap_nm = r.i64();
    b.ink_fab_gap_nm = r.i64();
    b.has_circle_center = (r.u8() != 0);
    b.circle_cx_nm = r.i64();
    b.circle_cy_nm = r.i64();

    uint32_t ndx = r.u32();
    if (!r.reserve_count(ndx, 8)) return fail("truncated or malformed SL01 request");
    b.datum_x_nm.resize(ndx);
    for (uint32_t i = 0; i < ndx; ++i) b.datum_x_nm[i] = r.i64();

    uint32_t ndy = r.u32();
    if (!r.reserve_count(ndy, 8)) return fail("truncated or malformed SL01 request");
    b.datum_y_nm.resize(ndy);
    for (uint32_t i = 0; i < ndy; ++i) b.datum_y_nm[i] = r.i64();

    uint32_t nep = r.u32();
    if (!r.reserve_count(nep, 8)) return fail("truncated or malformed SL01 request");
    b.edge_polys.resize(nep);
    for (uint32_t i = 0; i < nep && r.ok; ++i) b.edge_polys[i] = r.poly();

    uint32_t nap = r.u32();
    if (!r.reserve_count(nap, 8)) return fail("truncated or malformed SL01 request");
    b.allowed_polys.resize(nap);
    for (uint32_t i = 0; i < nap && r.ok; ++i) b.allowed_polys[i] = r.poly();

    uint32_t nip = r.u32();
    if (!r.reserve_count(nip, 8)) return fail("truncated or malformed SL01 request");
    b.ink_polys.resize(nip);
    for (uint32_t i = 0; i < nip && r.ok; ++i) b.ink_polys[i] = r.poly();

    uint32_t nparts = r.u32();
    // Minimum PartSpec size: id(4)+ref(4)+flags(1)+x0(8)+y0(8)+ang0(8)+role(4)+court0(8)+na(4)+npads(4) = 53
    if (nparts > proto::kMaxParts) return fail("too many parts in SL01 request");
    if (!r.reserve_count(nparts, 53)) return fail("truncated or malformed SL01 request");
    b.parts.resize(nparts);
    for (uint32_t i = 0; i < nparts && r.ok; ++i) {
        auto& p = b.parts[i];
        p.id = r.i32();
        p.ref = r.str();
        uint8_t fl = r.u8();
        p.fixed = (fl & 1) != 0;
        p.can_rotate = (fl & 2) != 0;
        p.is_two_pin = (fl & 4) != 0;
        p.has_fab = (fl & 8) != 0;
        p.x0_nm = r.i64();
        p.y0_nm = r.i64();
        p.ang0_deg = r.f64();
        p.role = r.str();
        p.court0 = r.poly();
        if (p.has_fab) p.fab0 = r.poly();
        uint32_t na = r.u32();
        if (!r.reserve_count(na, 8)) return fail("truncated or malformed SL01 request");
        p.allowed_angles.resize(na);
        for (uint32_t j = 0; j < na; ++j) p.allowed_angles[j] = r.f64();
        uint32_t npads = r.u32();
        // Minimum PadSpec size: num(4)+net_id(4)+net_name(4)+x0(8)+y0(8)+index(4)+poly0(8) = 40
        if (!r.reserve_count(npads, 40)) return fail("truncated or malformed SL01 request");
        p.pads.resize(npads);
        for (uint32_t j = 0; j < npads && r.ok; ++j) {
            auto& pd = p.pads[j];
            pd.num = r.str();
            pd.net_id = r.i32();
            pd.net_name = r.str();
            pd.x0_nm = r.i64();
            pd.y0_nm = r.i64();
            pd.index = r.i32();
            pd.poly0 = r.poly();
        }
    }

    uint32_t nobs = r.u32();
    // Minimum ObstacleSpec size: id(4)+kind(4)+gap(8)+poly(8) = 24
    if (!r.reserve_count(nobs, 24)) return fail("truncated or malformed SL01 request");
    b.obstacles.resize(nobs);
    for (uint32_t i = 0; i < nobs && r.ok; ++i) {
        b.obstacles[i].id = r.str();
        b.obstacles[i].kind = r.str();
        b.obstacles[i].gap_nm = r.i64();
        b.obstacles[i].poly = r.poly();
    }

    uint32_t nmr = r.u32();
    // Minimum MovingRuleSpec size: id(4)+keep(1)+gap(8)+no(4)+poly0(8) = 25
    if (!r.reserve_count(nmr, 25)) return fail("truncated or malformed SL01 request");
    b.moving_rules.resize(nmr);
    for (uint32_t i = 0; i < nmr && r.ok; ++i) {
        b.moving_rules[i].id = r.str();
        b.moving_rules[i].keep_angle_fixed = (r.u8() != 0);
        b.moving_rules[i].gap_nm = r.i64();
        uint32_t no = r.u32();
        if (!r.reserve_count(no, 4)) return fail("truncated or malformed SL01 request");
        b.moving_rules[i].owner_part_ids.resize(no);
        for (uint32_t j = 0; j < no; ++j) b.moving_rules[i].owner_part_ids[j] = r.i32();
        b.moving_rules[i].poly0 = r.poly();
    }

    uint32_t nnets = r.u32();
    // Minimum NetSpec size: id(4)+name(4)+tier(4)+weight(8)+width(8)+np(4) = 32
    if (!r.reserve_count(nnets, 32)) return fail("truncated or malformed SL01 request");
    b.nets.resize(nnets);
    for (uint32_t i = 0; i < nnets && r.ok; ++i) {
        auto& nt = b.nets[i];
        nt.id = r.i32();
        nt.name = r.str();
        nt.tier = r.i32();
        nt.weight = r.f64();
        nt.width_mm = r.f64();
        uint32_t np = r.u32();
        if (!r.reserve_count(np, 8)) return fail("truncated or malformed SL01 request");
        nt.pins.resize(np);
        for (uint32_t j = 0; j < np; ++j) {
            int32_t pid = r.i32();
            int32_t pdi = r.i32();
            nt.pins[j] = {pid, pdi};
        }
    }

    uint32_t nbr = r.u32();
    // Minimum BranchSpec size: id(4)+net_id(4)+net_name(4)+4*i32(16)+2*f64(16)+u8(1) = 45
    if (!r.reserve_count(nbr, 45)) return fail("truncated or malformed SL01 request");
    b.explicit_branches.resize(nbr);
    for (uint32_t i = 0; i < nbr && r.ok; ++i) {
        auto& br = b.explicit_branches[i];
        br.id = r.str();
        br.net_id = r.i32();
        br.net_name = r.str();
        br.part_a = r.i32();
        br.pad_a = r.i32();
        br.part_b = r.i32();
        br.pad_b = r.i32();
        br.width_mm = r.f64();
        br.weight = r.f64();
        br.front_only = (r.u8() != 0);
    }

    cfg = SolverConfig{};
    uint32_t nseeds = r.u32();
    if (!r.reserve_count(nseeds, 4)) return fail("truncated or malformed SL01 request");
    cfg.seeds.resize(nseeds);
    for (uint32_t i = 0; i < nseeds; ++i) cfg.seeds[i] = r.u32();
    cfg.angle_mode = r.i32();
    cfg.sat_step_nm = r.i64();
    cfg.detour_grid_mm = r.f64();
    cfg.enable_cg_alns = (r.u8() != 0);
    cfg.alns_budget_ms = r.f64();
    cfg.pathfinder_iters = r.i32();
    cfg.ot_max_iters = r.i32();
    cfg.porosity_strength = r.f64();
    cfg.num_threads = r.i32();

    uint32_t nen = r.u32();
    if (nen > proto::kMaxNuclei) return fail("too many explicit nuclei in SL01 request");
    if (!r.reserve_count(nen, 4)) return fail("truncated or malformed SL01 request");
    cfg.explicit_nuclei.resize(nen);
    for (uint32_t i = 0; i < nen; ++i) cfg.explicit_nuclei[i] = r.i32();

    uint32_t nec = r.u32();
    if (!r.reserve_count(nec, 4)) return fail("truncated or malformed SL01 request");
    cfg.explicit_couples.resize(nec);
    for (uint32_t i = 0; i < nec && r.ok; ++i) {
        uint32_t sz = r.u32();
        if (!r.reserve_count(sz, 4)) return fail("truncated or malformed SL01 request");
        cfg.explicit_couples[i].resize(sz);
        for (uint32_t j = 0; j < sz; ++j) cfg.explicit_couples[i][j] = r.i32();
    }

    cfg.incremental = (r.u8() != 0);
    uint32_t nwp = r.u32();
    if (!r.reserve_count(nwp, 24)) return fail("truncated or malformed SL01 request");
    cfg.warm_poses.resize(nwp);
    for (uint32_t i = 0; i < nwp; ++i) {
        cfg.warm_poses[i].x_nm = r.i64();
        cfg.warm_poses[i].y_nm = r.i64();
        cfg.warm_poses[i].ang_deg = r.f64();
    }
    uint32_t ndp = r.u32();
    if (!r.reserve_count(ndp, 4)) return fail("truncated or malformed SL01 request");
    cfg.dirty_parts.resize(ndp);
    for (uint32_t i = 0; i < ndp; ++i) cfg.dirty_parts[i] = r.i32();

    if (is_sl02) {
        uint32_t ndec = r.u32();
        if (ndec > proto::kMaxDecapHints) return fail("too many decap hints in SL02 request");
        if (!r.reserve_count(ndec, 12)) return fail("truncated or malformed SL02 request");
        b.decap_hints.resize(ndec);
        for (uint32_t i = 0; i < ndec; ++i) {
            b.decap_hints[i].cap_part = r.i32();
            b.decap_hints[i].owner_part = r.i32();
            b.decap_hints[i].owner_pad = r.i32();
        }
        uint32_t npr = r.u32();
        if (npr > proto::kMaxPinRoleHints) return fail("too many pin role hints in SL02 request");
        if (!r.reserve_count(npr, 9)) return fail("truncated or malformed SL02 request");
        b.pin_role_hints.resize(npr);
        for (uint32_t i = 0; i < npr; ++i) {
            b.pin_role_hints[i].part_id = r.i32();
            b.pin_role_hints[i].pad_idx = r.i32();
            b.pin_role_hints[i].role = r.u8();
        }
        uint32_t nesd = r.u32();
        if (nesd > proto::kMaxEsdHints) return fail("too many ESD hints in SL02 request");
        if (!r.reserve_count(nesd, 4)) return fail("truncated or malformed SL02 request");
        b.esd_part_ids.resize(nesd);
        for (uint32_t i = 0; i < nesd; ++i) b.esd_part_ids[i] = r.i32();
    }

    if (!r.ok) return fail("truncated or malformed SL01 request");
    if (r.pos != len) return fail("trailing bytes in SL01 request");
    return true;
    } catch (const std::runtime_error& e) {
        return fail(e.what());
    }
}

inline bool decode_solve_request(const uint8_t* data, size_t len, BoardData& out_board, SolverConfig& out_cfg, std::string& err) {
    uint32_t mode = 0;
    return decode_solve_request_with_mode(data, len, mode, out_board, out_cfg, err);
}

inline std::vector<uint8_t> encode_error_response(const std::string& err_msg) {
    wire::Writer w;
    w.raw(SLIME_MAGIC_SLR1, 4);
    w.u32(1);
    w.str(err_msg);
    return w.buf;
}

inline std::vector<uint8_t> encode_solve_response(const SolveResult& res) {
    wire::Writer w;
    w.buf.reserve(4096);
    w.raw(SLIME_MAGIC_SLR1, 4);
    w.u32(0);
    w.u8(res.hard_ok ? 1 : 0);
    w.str(res.hard_error);
    w.u32(res.seed_used);
    w.i32(res.alns_accepted);
    w.f64(res.runtime_ms);
    w.f64(res.timings.prep_ms);
    w.f64(res.timings.ot_ms);
    w.f64(res.timings.growth_ms);
    w.f64(res.timings.alns_ms);
    w.f64(res.timings.route_ms);
    w.f64(res.total_wl_mm);
    w.f64(res.tier1_wl_mm);
    w.i32(res.crossings);

    w.u32(wire::Writer::checked_u32(res.poses.size()));
    for (const auto& q : res.poses) {
        w.i64(q.x_nm);
        w.i64(q.y_nm);
        w.f64(q.ang_deg);
    }
    w.u32(wire::Writer::checked_u32(res.owner1.size()));
    for (int v : res.owner1) w.i32(v);
    w.u32(wire::Writer::checked_u32(res.shell.size()));
    for (int v : res.shell) w.i32(v);
    w.u32(wire::Writer::checked_u32(res.is_bridge.size()));
    for (uint8_t v : res.is_bridge) w.u8(v);

    size_t nv = std::min({res.voronoi_nuclei.size(), res.voronoi_cx_mm.size(),
                          res.voronoi_cy_mm.size(), res.voronoi_weight_mm2.size()});
    w.u32(wire::Writer::checked_u32(nv));
    for (size_t i = 0; i < nv; ++i) {
        w.i32(res.voronoi_nuclei[i]);
        w.f64(res.voronoi_cx_mm[i]);
        w.f64(res.voronoi_cy_mm[i]);
        w.f64(res.voronoi_weight_mm2[i]);
    }

    const auto& rs = res.route_summary;
    w.i32(rs.unroutable_count);
    w.i32(rs.total_vias);
    w.f64(rs.worst_detour_ratio);
    w.f64(rs.mean_detour_ratio);
    w.i32(rs.overlap_cells);
    w.f64(rs.runtime_ms);
    w.u32(wire::Writer::checked_u32(rs.results.size()));
    for (const auto& br : rs.results) {
        w.str(br.branch_id);
        w.u8(br.found ? 1 : 0);
        w.f64(br.length_mm);
        w.f64(br.straight_mm);
        w.u8(br.straight_clear ? 1 : 0);
        w.f64(br.detour_ratio);
        w.i32(br.via_count);
        w.f64(br.congestion_cost);
        w.u32(wire::Writer::checked_u32(br.path_mm.size()));
        for (const auto& pt : br.path_mm) {
            w.f64(pt.first);
            w.f64(pt.second);
        }
    }
    return w.buf;
}

} // namespace slime
