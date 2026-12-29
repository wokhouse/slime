#include "slime_types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace slime;
using Clock = std::chrono::steady_clock;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + ": " #expr); } while (false)

Poly polygon(std::initializer_list<Pt> pts) {
    Poly p;
    p.outer = pts;
    compute_poly_meta(p);
    return p;
}

Poly box(int64_t l, int64_t t, int64_t r, int64_t b) {
    return polygon({{l,t}, {r,t}, {r,b}, {l,b}});
}

void test_geometry() {
    // Integer offsets from slime.model.transformed_point, including both faces' sign convention.
    const double angles[] = {0, 90, 180, 270, 45, 22.257851, -133.5};
    const Pt expected[] = {{13234567,10654322}, {9654322,11765433}, {10765433,15345678},
        {14345678,14234567}, {11214326,10468384}, {12254092,10361478}, {12851675,15510181}};
    for (size_t i = 0; i < std::size(angles); ++i) {
        Pt p = transform_pt(51234567, -42345678, 50000000, -40000000, 0, 12000000, 13000000, angles[i]);
        CHECK(p.x == expected[i].x && p.y == expected[i].y);
    }
    CHECK(norm_angle(-720.0000001) == 0 && norm_angle(-90) == 270);
    // Binary64 values immediately either side of a decimal half-microdegree.
    CHECK(norm_angle(166.4605435) == 166.460543 && norm_angle(334.9773505) == 334.977351);
    CHECK(norm_angle(0.0078125) == 0.007812 && norm_angle(0.0234375) == 0.023438);
    auto frame = box(0, 0, 10*NM, 10*NM);
    frame.outer.push_back(frame.outer.front());
    auto hole = box(3*NM, 3*NM, 7*NM, 7*NM);
    frame.holes.push_back(hole.outer);
    compute_poly_meta(frame);
    CHECK(frame.area_mm2 == 84 && frame.bbox.x1 == 10*NM);
    CHECK(point_in_poly(frame, 3*NM, 4*NM) && !point_in_poly(frame, 5*NM, 5*NM));
    CHECK(point_in_poly(frame, 0, 0) && !point_in_poly(frame, 0, -1));
    auto spun = transform_poly(frame, 0, 0, 0, 5, 6, 90);
    CHECK(spun.area_mm2 == 84 && spun.bbox.y0 == 6-10*NM && spun.holes[0][0].x == 5+3*NM);
    auto island = box(4*NM, 4*NM, 6*NM, 6*NM);
    CHECK(poly_distance_nm(frame, island) == NM && !polys_intersect_interior(island, frame));
    CHECK(poly_distance_nm(frame, hole) == 0 && !polys_intersect_interior(frame, hole));
    CHECK(poly_distance_nm(island, hole) == 0 && polys_intersect_interior(hole, island));
    CHECK(poly_covers_poly({frame}, frame) && polys_intersect_interior(frame, frame));
    auto across = box(NM, NM, 9*NM, 9*NM);
    CHECK(!poly_covers_poly({frame}, across));  // hole wholly enclosed; not just edge tests
    CHECK(!poly_covers_poly({frame}, box(NM, 4*NM, 9*NM, 6*NM)));
    CHECK(poly_covers_poly({frame, hole}, across));
    CHECK(poly_covers_poly({box(0,0,5*NM,10*NM), box(5*NM,0,10*NM,10*NM)}, across));
    CHECK(!poly_covers_poly({box(0,0,5*NM,10*NM), box(5*NM+1,0,10*NM,10*NM)}, across));
    CHECK(!poly_covers_poly({box(0,0,10,3), box(0,7,10,10), box(0,0,3,10), box(7,0,10,10)}, box(1,1,9,9)));
    CHECK(polys_intersect_interior(box(0,0,5,5), box(3,0,7,5)));
    CHECK(!polys_intersect_interior(box(0,0,5,5), box(5,0,7,5)));
    auto tri = polygon({{0,0}, {10,0}, {0,10}});
    CHECK(std::abs(poly_distance_nm(tri, box(7,7,8,8)) - std::sqrt(8.0)) < 1e-12);
    CHECK(poly_distance_nm(tri, box(4,-1,5,11)) == 0);
    CHECK(poly_covers_poly({tri,polygon({{0,10},{10,0},{10,10}})}, box(0,0,10,10)));
    std::cout << "geometry: transforms, topology, union, holes and distance passed\n";
}

PartSpec part(int id, int64_t x, int64_t y, int net) {
    PartSpec p;
    p.id = id;
    p.ref = "R" + std::to_string(id);
    p.x0_nm = x;
    p.y0_nm = y;
    p.court0 = box(x-NM/2,y-NM/2,x+NM/2,y+NM/2);
    p.pads.push_back({"1",net,"",x,y,box(x-NM/8,y-NM/8,x+NM/8,y+NM/8),0});
    return p;
}

void test_placement() {
    BoardData board;
    board.allowed_polys = {box(-200000,-200000,2000000,2000000)};
    board.obstacles.push_back({"cut","cut",box(500000,500000,1000000,1000000),250000});
    auto env = build_static_env(board);
    CHECK(env.sat_x0 == -250000 && env.sat_y0 == -250000 && env.sat_nx == 11 && env.sat_ny == 11);
    CHECK(std::count(env.static_grid.begin(),env.static_grid.end(),1) == 56);
    CHECK(env.max_obs_gap == 250000 && env.static_grid[2*11+2] && !env.static_grid[1*11+2]);
    std::vector<int32_t> I;
    std::vector<Pt> free;
    build_integral_image(env.static_grid.data(),11,11,I);
    CHECK(I.size() == 144 && I.back() == 56);
    for (int w = 1; w < 12; ++w) for (int h = 1; h < 12; ++h) {
        query_free_sat(I,11,11,-250000,-250000,250000,w*250000-1,h*250000,free);
        size_t i = 0;
        for (int y = 0; y+h <= 11; ++y) for (int x = 0; x+w <= 11; ++x) {
            bool ok = true;
            for (int j = y; j < y+h; ++j) for (int k = x; k < x+w; ++k) ok &= !env.static_grid[j*11+k];
            if (ok) {
                CHECK(i < free.size() && free[i].x == (x-1)*250000 && free[i].y == (y-1)*250000);
                ++i;
            }
        }
        CHECK(i == free.size());
    }
    std::vector<uint8_t> grid(100);
    stamp_poly_grid(grid,10,10,0,0,10,box(-15,-15,20,20),0,true);
    CHECK(std::count(grid.begin(),grid.end(),1) == 4);
    stamp_poly_grid(grid,10,10,0,0,10,polygon({{50,20},{80,50},{50,80},{20,50}}),0,false);
    CHECK(!grid[22] && grid[55] && !grid[77]);
    board.edge_polys = board.allowed_polys = {box(0,0,20*NM,20*NM)};
    board.obstacles = {{"slot","drill",box(5*NM,0,6*NM,3*NM),0}};
    board.parts = {part(0,2*NM,2*NM,1),part(1,4*NM,2*NM,2),part(2,8*NM,2*NM,3)};
    board.parts[0].fixed = true;
    std::vector<Pose> q{{2*NM,2*NM,0},{4*NM,2*NM,0},{8*NM,2*NM,0}};
    auto error = [&] {return verify_hard_geometry_cpp(board,q);};
    auto legal = [&](const std::vector<std::pair<int,Pose>>& extras = {}) {
        auto e = build_static_env(board);
        CHECK(e.fixed_pads.size() == 1 && e.obs_polys.size() == 2);
        return check_part_legal_exact(board,e,{1,0,1},{{},{},part_court_at(board.parts[2],q[2])},
            {{},{},{{3,part_pad_poly_at(board.parts[2],board.parts[2].pads[0],q[2])}}},q,1,q[1],extras);
    };
    CHECK(error().empty() && legal());
    q[0].x_nm++;
    CHECK(error().starts_with("fixed_moved:"));
    q[0].x_nm--;
    q[1].x_nm = 3250000-1;
    CHECK(error().empty() && legal());
    q[1].x_nm--;
    CHECK(error().starts_with("court_gap:") && !legal());
    q[1].x_nm = 4500000;
    CHECK(error().empty() && legal());
    q[1].x_nm++;
    CHECK(error().starts_with("obstacle:") && !legal());
    q[1].x_nm = 0;
    CHECK(error().starts_with("outside_allowed:") && !legal());
    q[1].x_nm = 4*NM;
    CHECK(!legal({{2,q[1]}}));
    auto& p = board.parts[1];
    p.can_rotate = false;
    q[1].ang_deg = 90;
    CHECK(error().starts_with("forbidden_rotation:") && !legal());
    q[1].ang_deg = 0;
    p.can_rotate = true;
    auto old_pad = p.pads[0];
    p.pads[0].poly0 = board.parts[0].pads[0].poly0;
    CHECK(error().starts_with("copper_gap:") && !legal());
    p.pads[0].net_id = 1;
    CHECK(error().empty() && legal());
    p.pads[0].poly0 = board.parts[2].pads[0].poly0;
    CHECK(error().starts_with("copper_gap:") && !legal());
    p.pads[0] = old_pad;
    board.ink_polys = {p.pads[0].poly0};
    CHECK(error().empty() && legal()); // ink only constrains moved parts
    q[1].x_nm++;
    CHECK(error().starts_with("ink_pad:") && !legal());
    p.has_fab = true;
    p.fab0 = p.court0;
    board.ink_polys = {box(4400000,1900000,4600000,2100000)};
    CHECK(error().starts_with("ink_fab:") && !legal());
    board.ink_polys.clear();
    board.moving_rules = {{"LX",{1,2},box(4*NM,4*NM,8*NM,5*NM),250000,true}};
    CHECK(error().starts_with("moving_rule_shear:") && !legal());
    q[1].x_nm--;
    CHECK(error().empty() && legal());
    q[1].ang_deg = q[2].ang_deg = 90;
    CHECK(error().starts_with("moving_rule_rotated:") && !legal());
    q[1].ang_deg = q[2].ang_deg = 0;
    board.moving_rules[0].poly0 = box(5*NM,NM,6*NM,2*NM);
    CHECK(error().starts_with("moving_rule_obstacle:") && !legal());
    board.moving_rules[0].poly0 = box(0,0,21*NM,2*NM);
    CHECK(error().starts_with("moving_rule_outside_edge:") && !legal());
    board.moving_rules[0] = {"LX",{2},p.court0,250000,true};
    CHECK(error().starts_with("moving_rule_court:") && !legal());
    std::cout << "placement: SAT vs brute force, exact 1 nm tolerance, rigid, ink, copper and rule checks passed\n";
}

void test_crossings() {
    std::vector<Seg4> segs{{0,0,10,10,0},{0,10,10,0,1},{0,10,10,0,0},{5,5,5,10,2},
        {10,10,12,10,3},{5,5,5,5,4},{0,0,10,10,0},{5,0,5,10,5},{0,5,10,5,6}};
    auto scalar = [](Seg4 a, Seg4 b) {
        auto side = [](Seg4 e, double x, double y) {
            return (e.x1-e.x0)*(y-e.y0)-(e.y1-e.y0)*(x-e.x0);
        };
        return a.net_id != b.net_id && side(a,b.x0,b.y0)*side(a,b.x1,b.y1) < 0 &&
            side(b,a.x0,a.y0)*side(b,a.x1,a.y1) < 0;
    };
    std::vector<int> counts;
    count_incremental_crossings(segs,segs,counts);
    CHECK(counts.size() == segs.size());
    int sum = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
        int expected = 0;
        for (auto other : segs) expected += scalar(segs[i],other);
        CHECK(expected == counts[i]);
        sum += expected;
    }
    CHECK(sum > 0 && count_segment_crossings(segs)*2 == sum);
    BoardData b;
    b.parts = {part(0,NM,0,4),part(1,4*NM,0,4),part(2,2*NM,0,4)};
    NetSpec net;
    net.id = 4;
    net.name = "CLK";
    net.pins = {{0,0},{1,0},{2,0},{0,0}};
    b.nets.push_back(net);
    net.name = "GND";
    b.nets.push_back(net);
    net.name = "BUS";
    net.pins.resize(21,{0,0});
    b.nets.push_back(net);
    std::vector<Pose> q{{NM,0,0},{4*NM,0,0},{2*NM,0,0}};
    auto s = build_ratsnest_segments(b,q,{1,1,1});
    CHECK(s.size() == 2 && s[0].x1 == 2 && s[1].x0 == 2 && s[1].net_id == 4);
    CHECK(build_ratsnest_segments(b,q,{1,0,1}).size() == 1);
    std::cout << "crossings: incremental vs scalar, strict endpoints, Prim MST passed\n";
}

using Result = BranchRouteResult;

void check_path(const Result& r, double pitch) {
    CHECK(r.found && !r.path_mm.empty());
    int vias = 0;
    double length = 0;
    for (size_t i = 1; i < r.path_mm.size(); ++i) {
        auto [x,y] = r.path_mm[i-1];
        auto [u,v] = r.path_mm[i];
        CHECK(std::abs(x-u) <= pitch+1e-9 && std::abs(y-v) <= pitch+1e-9);
        if (x == u && y == v) { ++vias; length += 2.8; }
        else length += std::hypot(x-u,y-v);
    }
    CHECK(vias == r.via_count && vias%2 == 0);
    CHECK(std::abs(std::max(r.straight_mm,length)-r.length_mm) < 1e-8);
}

void test_router() {
    BoardData b;
    b.edge_polys = b.allowed_polys = {box(0,0,20*NM,14*NM)};
    b.parts = {part(0,3*NM,6*NM,0),part(1,17*NM,6*NM,0),part(2,3*NM,8*NM,1),part(3,17*NM,8*NM,1)};
    std::vector<Pose> q;
    for (const auto& p : b.parts) q.push_back({p.x0_nm,p.y0_nm,0});
    std::vector<uint8_t> placed(q.size(),1);
    BranchSpec top{"top",0,"A",0,0,1,0,.18,1,true}, bottom{"bottom",1,"B",2,0,3,0,.18,1,true};
    {
        FastRouter clear(b);
        auto r = clear.route_branch(q,placed,top);
        check_path(r,.20);
        CHECK(r.straight_clear && r.length_mm == 14 && r.via_count == 0);
        CHECK(clear.hum_probe(q,placed,top).straight_clear);
        CHECK(!clear.route_branch(q,{1,0,1,1},top).found);
        auto bad = top;
        bad.pad_b = 42;
        CHECK(!clear.hum_probe(q,placed,bad).found);
    }
    b.obstacles = {{"wall1","cut",box(9*NM,0,11*NM,6800000),200000},
                   {"wall2","cut",box(9*NM,7200000,11*NM,11*NM),200000}};
    const auto start = Clock::now();
    FastRouter router(b,.20);
    std::cout << "static grid ms=" << std::chrono::duration<double,std::milli>(Clock::now()-start).count() << '\n';
    for (auto& br : {top,bottom}) {
        auto r = router.route_branch(q,placed,br);
        check_path(r,.20);
        CHECK(!r.straight_clear && r.straight_mm == 14 && r.via_count == 0 && r.path_mm.size() == 71);
        // Python DetourRouter: both prefer the only 0.20 mm cell at y=7.
        CHECK(std::abs(r.length_mm-14.828427124746188) < 1e-9);
        auto hum = router.hum_probe(q,placed,br);
        CHECK(hum.found && !hum.straight_clear && std::abs(hum.length_mm-16) < 1e-9);
    }
    auto first = router.negotiate_branches(q,placed,{top,bottom},1);
    auto final = router.negotiate_branches(q,placed,{top,bottom},4);
    CHECK(first.overlap_cells > 0 && final.overlap_cells == 0 && final.unroutable_count == 0);
    CHECK(final.total_vias == 0 && final.results.size() == 2 && final.worst_detour_ratio > final.mean_detour_ratio);
    double y[2] = {};
    for (int i = 0; i < 2; ++i) {
        check_path(final.results[i],.2);
        for (auto [x,v] : final.results[i].path_mm) if (x == 10) y[i] = v;
    }
    CHECK(y[0] == 7 && y[1] >= 11.2);
    for (auto cell : final.results[0].path_mm)
        CHECK(std::find(final.results[1].path_mm.begin(),final.results[1].path_mm.end(),cell) == final.results[1].path_mm.end());
    CHECK(router.negotiate_branches(q,placed,{top,top},4).overlap_cells == 0);
    std::cout << "PathFinder: overlap " << first.overlap_cells << " -> " << final.overlap_cells
              << " at x=10 y=" << y[0] << ',' << y[1] << " mm, vias=" << final.total_vias
              << " worst=" << final.worst_detour_ratio << " mean=" << final.mean_detour_ratio
              << " runtime_ms=" << final.runtime_ms << '\n';
    BoardData closed = b;
    closed.obstacles = {{"slot","drill",box(9*NM,0,11*NM,14*NM),0}};
    FastRouter blocked(closed);
    auto both = top;
    both.front_only = false;
    CHECK(!blocked.route_branch(q,placed,both).found && !blocked.hum_probe(q,placed,both).found);
    CHECK(blocked.negotiate_branches(q,placed,{both}).unroutable_count == 1);
    BoardData pads = b;
    pads.obstacles.clear();
    pads.parts.push_back(part(4,10*NM,7*NM,2));
    pads.parts.back().pads[0].poly0 = box(9*NM,0,11*NM,14*NM);
    auto pq = q;
    pq.push_back({10*NM,7*NM,0});
    auto pp = placed;
    pp.push_back(1);
    FastRouter bridge(pads);
    CHECK(!bridge.route_branch(pq,pp,top).found);
    auto via = bridge.route_branch(pq,pp,both);
    check_path(via,.2);
    CHECK(via.via_count == 2 && !via.straight_clear && std::abs(via.length_mm-19.6) < 1e-9);
    CHECK(bridge.negotiate_branches(pq,pp,{both}).total_vias == 2);
    pp.back() = 0;
    CHECK(bridge.route_branch(pq,pp,both).straight_clear);
    pp.back() = 1;
    std::cout << "two-layer: " << via.via_count << " vias, " << via.length_mm << " mm; blocked, unplaced and front-only controls passed\n";
    if (std::getenv("RF_SKIP_BENCH")) return;
    auto bench = [](const char* label, auto fn, double budget) {
        constexpr int n = 1000;
        std::vector<double> times;
        times.reserve(n);
        double total = 0;
        for (int i = -10; i < n; ++i) {
            auto t = Clock::now();
            Result r = fn(i);
            double ms = std::chrono::duration<double,std::milli>(Clock::now()-t).count();
            CHECK(r.found && r.length_mm > 14);
            if (i >= 0) { times.push_back(ms); total += ms; }
        }
        std::sort(times.begin(),times.end());
        std::cout << label << " n=" << n << " ms/branch mean=" << total/n << " median=" << (times[n/2-1]+times[n/2])/2
                  << " p95=" << times[949] << " max=" << times.back() << '\n';
        CHECK(total/n < budget);
    };
    bench("HUM",[&](int i){return router.hum_probe(q,placed,i%2 ? top : bottom);},.05);
    bench("A* gap",[&](int i){return router.route_branch(q,placed,i%2 ? top : bottom);},.5);
    bench("A* two vias",[&](int){return bridge.route_branch(pq,pp,both);},.5);
}

// Optional stdin oracle mode for external differential tests; no GEOS dependency in the build.
Poly read_poly() {
    Poly p;
    auto read_ring = [](auto& ring) {
        size_t n;
        std::cin >> n;
        ring.resize(n);
        for (auto& q : ring) std::cin >> q.x >> q.y;
    };
    read_ring(p.outer);
    size_t n;
    std::cin >> n;
    p.holes.resize(n);
    for (auto& h : p.holes) read_ring(h);
    compute_poly_meta(p);
    return p;
}

void oracle() {
    std::cout << std::setprecision(17);
    char op;
    while (std::cin >> op) {
        if (op == 'T') {
            Pt p;
            Pose a, b;
            std::cin >> p.x >> p.y >> a.x_nm >> a.y_nm >> a.ang_deg >> b.x_nm >> b.y_nm >> b.ang_deg;
            Pt r = transform_pt(p.x, p.y, a.x_nm, a.y_nm, a.ang_deg, b.x_nm, b.y_nm, b.ang_deg);
            std::cout << r.x << ' ' << r.y << '\n';
        } else if (op == 'P') {
            size_t n;
            std::cin >> n;
            std::vector<Poly> u(n);
            for (auto& a : u) a = read_poly();
            Poly b = read_poly();
            std::cout << poly_covers_poly(u, b) << ' ' << polys_intersect_interior(u.at(0), b) << ' '
                      << poly_distance_nm(u[0], b) << ' ' << b.area_mm2 << '\n';
        } else if (op == 'R') {
            // Input: pitch, width, front_only, then x_nm/y_nm/angle for 4 parts.
            double pitch, width;
            bool front;
            std::cin >> pitch >> width >> front;
            BoardData board;
            board.edge_polys = {box(-3*NM,-2*NM,17*NM,12*NM)};
            board.allowed_polys = {box(-2500000,-1500000,16500000,11500000)};
            board.obstacles = {{"drill","drill",box(6*NM,2*NM,8*NM,7*NM),200000},
                               {"service","service",box(11*NM,0,13*NM,3*NM),0}};
            board.parts = {part(0,0,0,0),part(1,15*NM,0,0),part(2,10*NM,7*NM,1),part(3,3*NM,4*NM,-1)};
            board.parts[2].pads[0].poly0 = box(9500000,4500000,10500000,9500000);
            board.parts[3].fixed = true;
            board.ink_polys = {box(0,2*NM,2*NM,4*NM)};
            std::vector<Pose> q(4);
            for (auto& t : q) std::cin >> t.x_nm >> t.y_nm >> t.ang_deg;
            auto r = FastRouter(board,pitch).route_branch(q,{1,1,1,1},{"ab",0,"A",0,0,1,0,width,1,front});
            std::cout << verify_hard_geometry_cpp(board,q).empty() << ' ' << r.found << ' ' << r.straight_clear
                      << ' ' << r.straight_mm << ' ' << r.length_mm << ' ' << r.detour_ratio << '\n';
        } else throw std::runtime_error("unknown oracle operation");
        CHECK(std::cin);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--oracle") { oracle(); return 0; }
    test_geometry();
    test_placement();
    test_crossings();
    test_router();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
