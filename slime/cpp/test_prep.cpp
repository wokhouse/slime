// Standalone: -DRF_PREP_TEST_STUBS slime_prep.cpp test_prep.cpp
// Integration: omit the define and link slime_geom.cpp instead.
#include "slime_types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>

#ifdef RF_PREP_TEST_STUBS
namespace slime {
Pt transform_pt(int64_t x, int64_t y, int64_t x0, int64_t y0, double a0,
                int64_t x1, int64_t y1, double a1) {
    const double a = (a0 - a1) * PI / 180;
    return {x1 + std::llround(std::cos(a)*(x-x0) - std::sin(a)*(y-y0)),
            y1 + std::llround(std::sin(a)*(x-x0) + std::cos(a)*(y-y0))};
}
Pt part_pad_xy_at(const PartSpec& p, const PadSpec& pad, const Pose& q) {
    return transform_pt(pad.x0_nm, pad.y0_nm, p.x0_nm, p.y0_nm, p.ang0_deg,
                        q.x_nm, q.y_nm, q.ang_deg);
}
} // namespace slime
#endif

namespace {
using namespace slime;
using Pin = std::pair<int, int>;

void check(bool ok, const char* label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

int64_t nm(double mm) { return std::llround(mm * NM); }

Poly rect(double x, double y, double w, double h) {
    Poly poly;
    Box b{nm(x-w/2), nm(y-h/2), nm(x+w/2), nm(y+h/2)};
    poly.outer = {{b.x0,b.y0}, {b.x1,b.y0}, {b.x1,b.y1}, {b.x0,b.y1}};
    poly.bbox = b;
    poly.area_mm2 = w*h;
    return poly;
}

PartSpec& add(BoardData& b, std::string ref, int pads, double x, double y,
              double side = 4, bool fixed = false) {
    const int id = b.parts.size();
    auto& p = b.parts.emplace_back();
    p.id = id;
    p.ref = std::move(ref);
    p.x0_nm = nm(x);
    p.y0_nm = nm(y);
    p.court0 = rect(x,y,side,side);
    p.fixed = fixed;
    p.is_two_pin = pads == 2;
    for (int j = 0; j < pads; ++j) {
        auto& pad = p.pads.emplace_back();
        pad.index = j;
        pad.num = std::to_string(j+1);
        pad.x0_nm = nm(x + ((j%4 == 2) - (j%4 == 3)) * 0.45 * side);
        pad.y0_nm = nm(y + ((j%4 == 1) - (j%4 == 0)) * 0.45 * side);
    }
    return p;
}

void net(BoardData& b, std::string name, int tier, double weight, std::vector<Pin> pins) {
    const int id = b.nets.size();
    for (auto [i,j] : pins) {
        auto& pad = b.parts.at(i).pads.at(j);
        pad.net_id = id;
        pad.net_name = name;
    }
    b.nets.push_back({id,std::move(name),tier,weight,0.21,std::move(pins)});
}

void conditioning() {
    BoardData b;
    b.edge_polys = {rect(8,22,30,40)};
    add(b,"U1",12,5,6); add(b,"L1",2,8,6); add(b,"Cboot",2,7,8);
    add(b,"J1",5,2,6,3,true); add(b,"R1",2,8,9); add(b,"C1",2,9,5);
    add(b,"U2",8,14,8); add(b,"C2",2,11,8); add(b,"D1",2,14,4);
    net(b,"/pmic/SW1",3,1,{{0,0},{1,0},{2,0}});
    net(b,"BOOT",1,10,{{0,1},{2,1}});
    net(b,"DP_P",3,1,{{0,2},{3,0}}); net(b,"DP_N",3,1,{{0,3},{3,1}});
    net(b,"VCC",1,8,{{0,4},{5,0}}); net(b,"SCLK",3,1,{{0,5},{6,0}});
    net(b,"GND",1,20,{{3,2},{5,1},{7,1}});
    net(b,"RF_OUT",3,1,{{6,1},{7,0},{3,3}});
    net(b,"Net-(D1-K)",1,5,{{6,2},{8,0}});
    net(b,"BIAS",2,6,{{1,1},{4,0}});
    SolverConfig cfg;
    cfg.explicit_couples = {{3,1,4,4},{4,-1,99}};
    auto a = auto_condition_board(b,cfg);
    check(std::abs(a.scale_diag_mm-50)<1e-10,"outline diagonal in mm");
    for (auto& g : a.rigid_couples) std::sort(g.begin(),g.end());
    std::sort(a.rigid_couples.begin(),a.rigid_couples.end());
    check(a.rigid_couples == std::vector<std::vector<int>>{{0,1,2,4},{6,7,8}},
          "hot-loop + explicit union, no fixed connector or ordinary bypass");
    check(a.pin_edge_demand.size()==b.parts.size(),"pin demand by part");
    for (float v : a.pin_edge_demand[0]) check(v > 0,"four occupied edges");
    std::vector<int> seen(b.nets.size());
    for (const auto& br : a.branches) {
        check(br.part_a != br.part_b && br.width_mm == 0.21,"branch metadata");
        check(b.parts.at(br.part_a).pads.at(br.pad_a).net_id == br.net_id &&
              b.parts.at(br.part_b).pads.at(br.pad_b).net_id == br.net_id,"indexed endpoints");
        ++seen.at(br.net_id);
    }
    for (const auto& n : b.nets) check((seen[n.id]>0) == (n.name!="GND"),"critical branch extraction");
    for (int i=0; i<40; ++i) {
        const int id = b.parts.size();
        add(b,"R"+std::to_string(i+2),2,1,1);
        add(b,"R"+std::to_string(i+52),2,1,2);
        net(b,"A"+std::to_string(i),2,2+i,{{id,0},{id+1,0}});
    }
    a = auto_condition_board(b,cfg);
    check(a.branches.size()==32,"automatic branch cap");
    check(std::any_of(a.branches.begin(),a.branches.end(),[](const auto& br){return br.net_name=="BOOT";}),
          "branch cap retains critical loops");
    b.explicit_branches = {a.branches[0]};
    b.explicit_branches[0].id="manual";
    check(auto_condition_board(b,cfg).branches[0].id=="manual","manual branch priority");
}

void passive_matching() {
    BoardData b;
    add(b,"L1",2,13,5,1); add(b,"C1",2,14,5,1); add(b,"J1",2,16,5,2,true);
    add(b,"U1",4,8,5); add(b,"R1",2,11,5,1);
    net(b,"/radio/ANT",3,1,{{2,0},{0,1},{1,0}});
    net(b,"SWDIO",3,1,{{3,0},{4,0}});
    net(b,"RF_IN",3,2,{{3,2},{0,0}});
    // Some in-memory boards carry connectivity only on NetSpec.
    b.parts[3].pads[2].net_id=-1;
    b.parts[3].pads[2].net_name.clear();
    const auto a=auto_condition_board(b,{});
    check(a.rigid_couples==std::vector<std::vector<int>>{{0,1,3}},
          "passive matching network reaches radio but excludes antenna jack and SWDIO");
    check(a.pin_edge_demand[3][2]>0,"NetSpec-only edge demand");
}

void pin_relations() {
    BoardData b;
    add(b, "J1", 4, 2, 12, 3, true);   // 0: fixed connector
    add(b, "U1", 8, 12, 12, 4, false); // 1: movable IC
    add(b, "U2", 8, 26, 12, 4, false); // 2: movable IC
    add(b, "C1", 2, 10, 6, 1);         // 3: flying cap across U1.0/U1.1
    add(b, "C2", 2, 10, 8, 1);         // 4: hot-loop cap U1.2 <-> GND
    add(b, "D1", 3, 5, 12, 2);         // 5: ESD clamp on J1.0 <-> GND
    add(b, "C3", 2, 25, 6, 1);         // 6: wide-rail V33 decoupling cap (SL02 hint -> U1.3!)
    add(b, "C4", 2, 18, 18, 1);        // 7: RC snubber cap
    add(b, "R1", 2, 19, 18, 1);        // 8: RC snubber resistor -> GND
    add(b, "R2", 2, 19, 12, 1);        // 9: series inline U1.4(output) --[R2]--> U2.0(input)
    add(b, "R3", 2, 28, 16, 1);        // 10: divider top
    add(b, "R4", 2, 28, 18, 1);        // 11: divider bottom -> GND

    net(b, "CPCA", 1, 14, {{1, 0}, {3, 0}});
    net(b, "CPCB", 1, 14, {{1, 1}, {3, 1}});
    net(b, "VMID", 1, 10, {{1, 2}, {4, 0}});
    net(b, "PORT_SIG", 2, 8, {{0, 0}, {5, 0}, {1, 5}});
    net(b, "V33", 2, 8, {{0, 1}, {1, 3}, {2, 3}, {6, 0}, {10, 0}});
    net(b, "SNUB_MID", 3, 4, {{7, 1}, {8, 0}});
    net(b, "OUT_A", 2, 8, {{1, 6}, {7, 0}, {2, 1}});
    net(b, "TX_DRV", 2, 8, {{1, 4}, {9, 0}});
    net(b, "RX_IN", 2, 8, {{9, 1}, {2, 0}});
    net(b, "FB_TAP", 1, 10, {{2, 2}, {10, 1}, {11, 0}});
    net(b, "GND", 1, 20, {{0, 3}, {1, 7}, {2, 7}, {4, 1}, {5, 2}, {6, 1}, {8, 1}, {11, 1}});

    // SL02 hints: bind Cdec (near U2 at native coords!) explicitly to U1.3, mark U1.4 output & U2.0 input
    b.decap_hints = {{6, 1, 3}};
    b.pin_role_hints = {{1, 4, 4}, {2, 0, 5}};
    b.esd_part_ids = {5};

    auto plan = build_pin_relation_plan(b, {});
    check(plan.movable_actives == std::vector<int>{1, 2}, "two movable active ICs");
    check(plan.parts[3].kind == RelKind::FlyingCap && plan.parts[3].anchor_part == 1 && plan.parts[3].porosity_exempt, "flying cap");
    check(plan.parts[4].kind == RelKind::HotLoop && plan.parts[4].anchor_part == 1, "hot loop cap");
    check(plan.parts[5].kind == RelKind::EsdGuard && plan.parts[5].anchor_part == 0 && !plan.parts[5].dst_pins.empty(), "ESD guard ordered behind J1");
    check(plan.parts[6].kind == RelKind::Decouples && plan.parts[6].decap_target.part == 1 && plan.parts[6].decap_target.pad == 3, "SL02 decap hint overrides native proximity");
    check(plan.parts[7].kind == RelKind::RcSnubber && plan.parts[8].kind == RelKind::RcSnubber && plan.parts[8].motif_partner == 7, "RC snubber motif");
    check(plan.parts[9].kind == RelKind::SeriesInline && std::abs(plan.parts[9].target_bias - 0.25) < 1e-9 && plan.is_bridge[9] == 1, "driver-biased series inline");
    check(!plan.indirect_links[1].empty() && plan.indirect_links[1][0].peer_part == 2, "collapsed 1-hop indirect link");
    check(plan.parts[10].kind == RelKind::ResistorLadder && plan.parts[11].kind == RelKind::ResistorLadder && plan.parts[11].motif_partner == 10, "resistor ladder motif");
    check(plan.local_reserve_mm2[1] > 2.0, "per-IC local reserve area populated");
    check(plan.exempt_porosity_pins[1][0] && plan.exempt_porosity_pins[1][3], "flying-cap & decap pins exempt from signal porosity");
    check(!plan.exempt_porosity_pins[1][4], "signal output pin keeps escape porosity");

    // Verify SL01 fallback (without decap_hints) still classifies Cdec cleanly
    b.decap_hints.clear();
    auto plan_sl01 = build_pin_relation_plan(b, {});
    check(plan_sl01.parts[6].kind == RelKind::Decouples && plan_sl01.parts[6].decap_target.part == 2, "SL01 netlist decap fallback");
}

StaticEnv grid(int nx = 160, int ny = 120) {
    StaticEnv e;
    e.sat_step = 250000;
    e.sat_nx = nx;
    e.sat_ny = ny;
    e.static_grid.resize(size_t(nx) * ny);
    return e;
}

void active_halos() {
    BoardData b;
    add(b, "J1", 4, 2, 15, 3, true);
    add(b, "J2", 4, 38, 15, 3, true);
    add(b, "U1", 8, 20, 15, 4);
    add(b, "U2", 8, 20, 15, 4);
    add(b, "C1", 2, 20, 15, 2);
    net(b, "IN", 2, 8, {{0, 0}, {2, 0}});
    net(b, "BUS", 2, 6, {{2, 1}, {3, 0}});
    net(b, "OUT", 2, 8, {{3, 1}, {1, 0}});
    net(b, "LOC", 1, 10, {{2, 2}, {4, 0}});
    net(b, "GND", 1, 10, {{4, 1}, {0, 3}});

    auto e = grid();
    // Place an obstacle right in the center so projection must dodge it
    for (int y = 52; y < 68; ++y)
        for (int x = 72; x < 88; ++x)
            e.static_grid[size_t(y) * e.sat_nx + x] = 1;

    auto plan = build_pin_relation_plan(b, {});
    auto r1 = compute_active_halo_targets(b, e, plan, 42);
    auto r2 = compute_active_halo_targets(b, e, plan, 42);
    check(r1.cx_nm.size() == 2 && r1.cx_nm == r2.cx_nm && r1.cy_nm == r2.cy_nm, "halo determinism");
    check(r1.cx_nm[0] < r1.cx_nm[1], "U1 pulled west toward J1, U2 pulled east toward J2");
    const double sep_mm = std::hypot(r1.cx_nm[1] - r1.cx_nm[0], r1.cy_nm[1] - r1.cy_nm[0]) / NM;
    check(sep_mm > 3.0, "coincident ICs spread apart by local-reserve halos");
    check(r1.reserve_mm2[0] > 0.0, "U1 carries local reserve for C1");
    check(compute_active_halo_targets({}, e, {}, 42).cx_nm.empty(), "empty board halo");
}

BoardData bus_board() {
    BoardData b;
    add(b, "U1", 8, 15, 12);
    add(b, "J1", 8, 4, 12, 4, true);
    for (int i = 0; i < 8; ++i) {
        auto& u = b.parts[0].pads[i];
        auto& j = b.parts[1].pads[i];
        u.x0_nm = nm(16.8);
        j.x0_nm = nm(5.8);
        u.y0_nm = nm(12 + (i - 3.5) * 0.40);
        j.y0_nm = nm(12 - (i - 3.5) * 0.40);
        net(b, "D" + std::to_string(i), 2, 2, {{0, i}, {1, i}});
    }
    return b;
}

void orientation() {
    auto b = bus_board();
    SolverConfig cfg;
    cfg.explicit_nuclei = {0};
    const auto plan = build_pin_relation_plan(b, cfg);
    std::vector<Pose> q = {{nm(15), nm(12), 0}, {nm(4), nm(12), 0}};
    std::array<double, 4> scores;
    for (int i = 0; i < 4; ++i) {
        q[0].ang_deg = i * 90;
        scores[i] = score_active_dps_pose(b, plan, q, {0, 1}, {}, 0, q[0]);
    }
    std::printf("DPS 0/90/180/270 scores %.6f %.6f %.6f %.6f\n",
                scores[0], scores[1], scores[2], scores[3]);
    check(scores[2] < scores[0] && scores[2] < scores[1] && scores[2] < scores[3],
          "untwisted orientation faces fixed connector");
    b.parts[1].fixed = false;
    cfg.explicit_nuclei = {0, 1};
    const auto planned = build_pin_relation_plan(b, cfg);
    // movable_actives is ordered by part_id: {0, 1}
    const std::vector<std::pair<double, double>> macro = {{nm(15), nm(12)}, {nm(24), nm(12)}};
    const auto score = [&](double ang, uint8_t placed) {
        return score_active_dps_pose(b, planned, q, {0, placed}, macro, 0, {nm(15), nm(12), ang});
    };
    check(score(0, 0) < score(180, 0) && score(0, 1) > score(180, 1), "placed pads override planned center");
    check(score_active_dps_pose(b, planned, q, {0, 0}, {}, 0, q[0]) == 0.0, "no known targets");
}

void porosity() {
    auto b = bus_board();
    auto e = grid();
    const auto plan = build_pin_relation_plan(b, {});
    std::vector<Pose> q = {{nm(15), nm(12), 0}, {nm(4), nm(12), 0}};
    auto a = compute_signal_porosity_field(b, e, plan, q, {1, 0});
    check(a.size() == e.static_grid.size() && *std::min_element(a.begin(), a.end()) >= 0 &&
          *std::max_element(a.begin(), a.end()) <= 1.21f, "flat bounded signal porosity field");
    const int east = 48 * e.sat_nx + 68, north = 39 * e.sat_nx + 60;
    check(a[east] > a[east + 1] && a[east + 1] > 0 && a[north] == 0 && a[east - 1] == 0,
          "falloff at populated signal edge only");
    q[0].ang_deg = 90;
    a = compute_signal_porosity_field(b, e, plan, q, {1, 0});
    check(a[north] > 0 && a[east] == 0, "rotated KiCad escape edge");
    const auto off = compute_signal_porosity_field(b, e, plan, q, {1, 1}, 0.0);
    check(std::all_of(off.begin(), off.end(), [](float x) { return x == 0.0f; }) &&
          compute_signal_porosity_field(b, e, plan, q, {0, 0}) == off, "disabled and unplaced");

    // Verify power pins are exempted from signal porosity!
    auto plan_pw = plan;
    for (size_t j = 0; j < b.parts[0].pads.size(); ++j) plan_pw.pin_roles[0][j] = 2; // power_in
    const auto pw_field = compute_signal_porosity_field(b, e, plan_pw, q, {1, 0});
    check(std::all_of(pw_field.begin(), pw_field.end(), [](float x) { return x == 0.0f; }),
          "power pins exempted from signal porosity");
}

template <class F>
void benchmark(const char* label, int repeats, F f) {
    using Clock = std::chrono::steady_clock;
    double sum = f();
    std::vector<double> ms;
    for (int batch = 0; batch < 9; ++batch) {
        auto t = Clock::now();
        for (int i = 0; i < repeats; ++i) sum += f();
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count() / repeats);
    }
    std::sort(ms.begin(), ms.end());
    check(std::isfinite(sum), "finite benchmark output");
    std::printf("%-24s median %.6f ms/call  (9 batches x %d)\n", label, ms[4], repeats);
}

void timings() {
    BoardData b;
    for (int i = 0; i < 10; ++i) add(b, "U" + std::to_string(i), 20, 5 + 3 * i, 10);
    for (int i = 10; i < 128; ++i) {
        add(b, "R" + std::to_string(i), 2, 1 + i % 28, 1 + i % 21, 1);
        std::vector<Pin> pins = {{i, 0}, {i % 10, i / 10}};
        if (i > 10) pins.emplace_back(i - 1, 1);
        net(b, "N" + std::to_string(i), 2, 2, std::move(pins));
    }
    const SolverConfig cfg;
    const auto e = grid();
    const auto plan = build_pin_relation_plan(b, cfg);
    const auto bus = bus_board();
    const auto bus_plan = build_pin_relation_plan(bus, cfg);
    const std::vector<Pose> poses = {{nm(15), nm(12), 180}, {nm(4), nm(12), 0}};
    const std::vector<uint8_t> placed = {1, 1};
    benchmark("condition 128 parts", 200, [&] { return auto_condition_board(b, cfg).branches.size(); });
    benchmark("relations 128 parts", 200, [&] { return build_pin_relation_plan(b, cfg).active_edges.size(); });
    benchmark("halos 10 ICs 160x120", 100, [&] { return compute_active_halo_targets(b, e, plan, 42).cx_nm[0]; });
    benchmark("DPS 8 wires 1 pose", 2000, [&] { return score_active_dps_pose(bus, bus_plan, poses, placed, {}, 0, poses[0]); });
    benchmark("porosity 160x120", 500, [&] { return compute_signal_porosity_field(bus, e, bus_plan, poses, placed)[48 * 160 + 51]; });
}
} // namespace

int main() {
    conditioning();
    passive_matching();
    pin_relations();
    active_halos();
    orientation();
    porosity();
    timings();
    std::puts("test_prep passed");
}