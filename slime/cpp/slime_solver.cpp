#include "slime_proto.h"
#include "slime_types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace slime {
namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Mask = std::vector<uint8_t>;
using Ids = std::vector<int>;
using Extras = std::vector<std::pair<int, Pose>>;
constexpr double mm = 1.0 / NM;

double elapsed(Time t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

auto rank_of(const SolveResult& r) {
    const auto& s = r.route_summary;
    // Quantize detour ratio into 5% bands above 1.15 so sub-percent grid wiggles
    // never override crossing, via, or wirelength improvements.
    int detour_band = s.worst_detour_ratio <= 1.15
        ? 0
        : int(std::ceil((std::min(s.worst_detour_ratio, 100.0) - 1.15) / 0.05));
    return std::tuple(!r.hard_ok, s.unroutable_count, s.overlap_cells, detour_band,
                      s.total_vias, r.crossings, r.total_wl_mm, s.worst_detour_ratio);
}

Pose native(const PartSpec& p) { return {p.x0_nm, p.y0_nm, p.ang0_deg}; }
struct XY { double x, y; }; // nm except where explicitly converted for Seg4
XY center(Pose q) { return {double(q.x_nm), double(q.y_nm)}; }
double sq(double x) { return x*x; }
double distance(XY a, XY b) { return std::sqrt(sq(a.x-b.x) + sq(a.y-b.y)); }

double point_segment(double x, double y, const Seg4& s) {
    const double dx = s.x1-s.x0, dy = s.y1-s.y0;
    const double t = std::clamp(((x-s.x0)*dx+(y-s.y0)*dy) / std::max(1e-16, dx*dx+dy*dy), 0., 1.);
    return std::sqrt(sq(x-s.x0-t*dx) + sq(y-s.y0-t*dy));
}

// NS-Place-style soft margin between disjoint net hulls. Each MST edge is
// a two-pin hull. Proper intersections are charged separately by Tier A.
double separation_cost(const Seg4& a, const std::vector<Seg4>& existing, double margin) {
    double cost = 0;
    for (const auto& b : existing) {
        if (a.net_id == b.net_id ||
            std::max(a.x0,a.x1)+margin < std::min(b.x0,b.x1) ||
            std::max(b.x0,b.x1)+margin < std::min(a.x0,a.x1) ||
            std::max(a.y0,a.y1)+margin < std::min(b.y0,b.y1) ||
            std::max(b.y0,b.y1)+margin < std::min(a.y0,a.y1)) continue;
        double d = std::min({point_segment(a.x0,a.y0,b), point_segment(a.x1,a.y1,b),
                             point_segment(b.x0,b.y0,a), point_segment(b.x1,b.y1,a)});
        if (d < margin) cost += sq(1.-d/margin);
    }
    return cost;
}

void validate(const BoardData& b, const SolverConfig& cfg) {
    if (cfg.angle_mode < 0 || cfg.angle_mode > 2)
        throw std::invalid_argument("invalid angle_mode");
    if (cfg.sat_step_nm <= 0 || !std::isfinite(cfg.detour_grid_mm) || cfg.detour_grid_mm*NM < 1 ||
        !std::isfinite(cfg.alns_budget_ms) || !std::isfinite(cfg.porosity_strength) ||
        cfg.porosity_strength < 0.0)
        throw std::invalid_argument("invalid grid or solver parameters");
    if (cfg.num_threads < 0 || cfg.num_threads > proto::kMaxNumThreads)
        throw std::invalid_argument("num_threads out of range");
    if (cfg.seeds.size() > proto::kMaxSeeds)
        throw std::invalid_argument("too many seeds");
    if (cfg.pathfinder_iters < 0 || cfg.pathfinder_iters > proto::kMaxPathfinderIters)
        throw std::invalid_argument("pathfinder_iters out of range");
    if (cfg.ot_max_iters < 0 || cfg.ot_max_iters > proto::kMaxOtIters)
        throw std::invalid_argument("ot_max_iters out of range");
    if (cfg.alns_budget_ms < 0.0 || cfg.alns_budget_ms > proto::kMaxAlnsBudgetMs)
        throw std::invalid_argument("alns_budget_ms out of range");
    if (b.parts.size() > proto::kMaxParts)
        throw std::invalid_argument("too many parts");
    if (cfg.explicit_nuclei.size() > proto::kMaxNuclei)
        throw std::invalid_argument("too many explicit nuclei");
    if (!cfg.explicit_nuclei.empty() &&
        b.parts.size() > proto::kMaxAffinityElements / cfg.explicit_nuclei.size())
        throw std::invalid_argument("parts * explicit_nuclei exceeds limit");
    auto check_coord = [](int64_t v, const char* what) {
        if (v < -proto::kMaxCoordNm || v > proto::kMaxCoordNm)
            throw std::invalid_argument(what);
    };
    auto check_gap = [](int64_t v, const char* what) {
        if (v < 0 || v > proto::kMaxGapNm)
            throw std::invalid_argument(what);
    };
    auto check_poly = [&](const Poly& poly) {
        for (const auto& pt : poly.outer) {
            check_coord(pt.x, "coordinate out of range");
            check_coord(pt.y, "coordinate out of range");
        }
        for (const auto& hole : poly.holes) {
            for (const auto& pt : hole) {
                check_coord(pt.x, "coordinate out of range");
                check_coord(pt.y, "coordinate out of range");
            }
        }
    };
    check_gap(b.gap_nm, "invalid gap_nm");
    check_gap(b.copper_gap_nm, "invalid copper_gap_nm");
    check_gap(b.ink_pad_gap_nm, "invalid ink_pad_gap_nm");
    check_gap(b.ink_fab_gap_nm, "invalid ink_fab_gap_nm");
    if (b.has_circle_center) {
        check_coord(b.circle_cx_nm, "circle center out of range");
        check_coord(b.circle_cy_nm, "circle center out of range");
    }
    for (int64_t x : b.datum_x_nm) check_coord(x, "datum coordinate out of range");
    for (int64_t y : b.datum_y_nm) check_coord(y, "datum coordinate out of range");
    for (const auto& p : b.edge_polys) check_poly(p);
    for (const auto& p : b.allowed_polys) check_poly(p);
    for (const auto& p : b.ink_polys) check_poly(p);
    if (b.edge_polys.empty() && b.allowed_polys.empty()) throw std::invalid_argument("missing board outline");
    auto part = [&](int id) -> const PartSpec& {
        if (id < 0 || size_t(id) >= b.parts.size()) throw std::invalid_argument("invalid part id");
        return b.parts[id];
    };
    auto pin = [&](int i, int j) {
        if (j < 0 || size_t(j) >= part(i).pads.size()) throw std::invalid_argument("invalid pad index");
    };
    for (const auto& p : b.parts) {
        if (&part(p.id) != &p) throw std::invalid_argument("part ids must match vector indices");
        if (!std::isfinite(p.ang0_deg)) throw std::invalid_argument("invalid part angle");
        check_coord(p.x0_nm, "part coordinate out of range");
        check_coord(p.y0_nm, "part coordinate out of range");
        check_poly(p.court0);
        if (p.has_fab) check_poly(p.fab0);
        for (const auto& pad : p.pads) {
            check_coord(pad.x0_nm, "pad coordinate out of range");
            check_coord(pad.y0_nm, "pad coordinate out of range");
            check_poly(pad.poly0);
        }
        for (double a : p.allowed_angles) if (!std::isfinite(a)) throw std::invalid_argument("invalid angle");
    }
    for (const auto& ob : b.obstacles) {
        check_gap(ob.gap_nm, "invalid obstacle gap_nm");
        check_poly(ob.poly);
    }
    for (const auto& n : b.nets) {
        if (!std::isfinite(n.weight) || n.weight < 0.0 || !std::isfinite(n.width_mm) || n.width_mm < 0.0)
            throw std::invalid_argument("invalid net");
        for (auto [i,j] : n.pins) pin(i,j);
    }
    for (const auto& br : b.explicit_branches) {
        pin(br.part_a,br.pad_a); pin(br.part_b,br.pad_b);
        if (!std::isfinite(br.width_mm) || br.width_mm < 0.0 || !std::isfinite(br.weight) || br.weight < 0.0)
            throw std::invalid_argument("invalid branch");
    }
    for (const auto& rule : b.moving_rules) {
        if (rule.owner_part_ids.empty()) throw std::invalid_argument("empty rule owners");
        check_gap(rule.gap_nm, "invalid moving rule gap_nm");
        check_poly(rule.poly0);
        for (int i : rule.owner_part_ids) part(i);
    }
    for (int i : cfg.explicit_nuclei) part(i);
    for (const auto& group : cfg.explicit_couples) for (int i : group) part(i);
}

struct SlotBox {
    double x0, y0, x1, y1; // mm
    bool horizontal;
};

static bool seg_hits_slot(double x0, double y0, double x1, double y1, const SlotBox& s) {
    // Liang-Barsky segment-AABB intersection against slot interior
    double dx = x1 - x0, dy = y1 - y0;
    double t0 = 0.0, t1 = 1.0;
    auto clip = [&](double p, double q) {
        if (std::abs(p) < 1e-12) return q >= 0.0;
        double r = q / p;
        if (p < 0.0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
        return true;
    };
    return clip(-dx, x0 - s.x0) && clip(dx, s.x1 - x0) &&
           clip(-dy, y0 - s.y0) && clip(dy, s.y1 - y0) && t0 <= t1;
}

static double geodesic_mm(double x0, double y0, double x1, double y1, const std::vector<SlotBox>& slots) {
    double d = std::hypot(x1 - x0, y1 - y0);
    if (slots.empty()) return d;
    constexpr double pad_mm = 0.5;
    for (const auto& s : slots) {
        if (!seg_hits_slot(x0, y0, x1, y1, s)) continue;
        if (s.horizontal) {
            double yc = 0.5 * (s.y0 + s.y1);
            double lx = s.x0 - pad_mm, rx = s.x1 + pad_mm;
            double dl = std::hypot(x0 - lx, y0 - yc) + std::hypot(x1 - lx, y1 - yc);
            double dr = std::hypot(x0 - rx, y0 - yc) + std::hypot(x1 - rx, y1 - yc);
            d = std::max(d, std::min(dl, dr));
        } else {
            double xc = 0.5 * (s.x0 + s.x1);
            double ty = s.y0 - pad_mm, by = s.y1 + pad_mm;
            double dt = std::hypot(x0 - xc, y0 - ty) + std::hypot(x1 - xc, y1 - ty);
            double db = std::hypot(x0 - xc, y0 - by) + std::hypot(x1 - xc, y1 - by);
            d = std::max(d, std::min(dt, db));
        }
    }
    return d;
}

struct Link {
    int pad, peer, peer_pad;
    const NetSpec* net;
    double weight;
};
struct Candidate {
    double score;
    Pose pose;
    bool operator<(const Candidate& c) const {
        return std::tie(score,pose.x_nm,pose.y_nm,pose.ang_deg) <
               std::tie(c.score,c.pose.x_nm,c.pose.y_nm,c.pose.ang_deg);
    }
};

// One seed owns every mutable cache. The router and static environment are
// read-only, including while another OpenMP thread is running a different seed.
class Search {
    const BoardData& b;
    const SolverConfig& cfg;
    const StaticEnv& env;
    const FastRouter& router;
    const bool warm;
    const AutoConditioning* shared_ac_ = nullptr;
    const OnionWeb* shared_web_ = nullptr;
    const int n;
    std::mt19937 rng;
    AutoConditioning ac;
    OnionWeb web;
    std::vector<std::pair<double,double>> vor;
    std::vector<std::vector<Link>> links;
    std::unordered_set<int> tier1;
    std::vector<double> priority;
    Ids root, order;
    std::vector<Ids> groups;
    Mask locked, active, placed;
    std::vector<Pose> poses;
    std::vector<Poly> courts;
    std::vector<std::vector<std::pair<int,Poly>>> pads;
    Mask grid;
    std::vector<int32_t> integral;
    std::vector<float> porosity;
    std::vector<SlotBox> slots;
    Time deadline = Time::max();
    bool expired() const { return deadline != Time::max() && Clock::now() >= deadline; }

    Pt pad(int i, int j, Pose q) const { return part_pad_xy_at(b.parts[i], b.parts[i].pads[j], q); }
    Pose offset(int lead, int i, Pose q) const {
        if (lead == i) return q;
        const auto& p = b.parts[i];
        return {q.x_nm + p.x0_nm - b.parts[lead].x0_nm,
                q.y_nm + p.y0_nm - b.parts[lead].y0_nm, p.ang0_deg};
    }
    bool before(int i, int j) const {
        if (web.shell[i] != web.shell[j]) return web.shell[i] < web.shell[j];
        if (priority[i] != priority[j]) return priority[i] > priority[j];
        if (b.parts[i].court0.area_mm2 != b.parts[j].court0.area_mm2)
            return b.parts[i].court0.area_mm2 > b.parts[j].court0.area_mm2;
        return i < j;
    }
    void stamp(int i) {
        stamp_poly_grid(grid, env.sat_nx, env.sat_ny, env.sat_x0, env.sat_y0, env.sat_step,
                        courts[i], b.gap_nm, std::abs(std::remainder(poses[i].ang_deg,90.)) < 1e-6);
    }
    void commit(int i, Pose q) {
        poses[i] = q;
        placed[i] = 1;
        const auto& p = b.parts[i];
        if (p.fixed) return; // already rasterized by build_static_env
        courts[i] = part_court_at(p,q);
        pads[i].clear();
        for (const auto& d : p.pads) if (!d.poly0.outer.empty())
            pads[i].emplace_back(d.net_id, part_pad_poly_at(p,d,q));
        stamp(i);
    }
    void rebuild_grid() {
        grid = env.static_grid;
        for (int i = 0; i < n; ++i) if (placed[i] && !b.parts[i].fixed) stamp(i);
    }
    bool legal(int id, Pose q) const {
        Extras extras;
        for (int i : groups[id]) if (i != id) extras.emplace_back(i,offset(id,i,q));
        return check_part_legal_exact(b,env,placed,courts,pads,poses,id,q,extras);
    }

    void prepare() {
        // Extract internal Edge.Cuts slots/cutouts (>=3 mm span) for geodesic wirelength.
        slots.clear();
        for (const auto& ep : b.edge_polys) {
            for (const auto& hole : ep.holes) {
                if (hole.size() < 3) continue;
                int64_t hx0 = hole[0].x, hx1 = hole[0].x, hy0 = hole[0].y, hy1 = hole[0].y;
                for (const auto& pt : hole) {
                    hx0 = std::min(hx0, pt.x); hx1 = std::max(hx1, pt.x);
                    hy0 = std::min(hy0, pt.y); hy1 = std::max(hy1, pt.y);
                }
                double w = (hx1 - hx0) * mm, h = (hy1 - hy0) * mm;
                if (std::max(w, h) >= 3.0) {
                    slots.push_back({hx0 * mm, hy0 * mm, hx1 * mm, hy1 * mm, w >= h});
                }
            }
        }
        ac = shared_ac_ ? *shared_ac_ : auto_condition_board(b,cfg);
        web = shared_web_ ? *shared_web_ : peel_circuit_web(b,cfg.explicit_nuclei);
        for (const auto& net : b.nets) {
            if (net.tier == 1) tier1.insert(net.id);
            if (is_ground_net(net.name) ||
                net.pins.size() < 2 || net.pins.size() > 20 || net.weight <= 0) continue;
            const double weight = net.weight / (net.pins.size()-1);
            for (auto [i,j] : net.pins) for (auto [k,l] : net.pins) if (i != k) {
                links[i].push_back({j,k,l,&net,weight});
                priority[i] += weight;
            }
        }
        // Plant the largest islands first, not necessarily the largest ICs.
        for (int i : web.movable_nuclei) {
            priority[i] = 0;
            for (int j : web.onion_members[i]) priority[i] += b.parts[j].court0.area_mm2;
        }
        std::iota(root.begin(), root.end(), 0);
        auto join = [&](const Ids& ids) {
            if (ids.empty()) return;
            auto find = [&](int i) {
                while (i != root[i]) { root[i] = root[root[i]]; i = root[i]; }
                return i;
            };
            int lead = find(ids.front());
            for (int i : ids) {
                int j = find(i);
                if (before(j,lead)) std::swap(lead,j);
                root[j] = lead;
            }
        };
        for (const auto& g : ac.rigid_couples) join(g);
        for (const auto& r : b.moving_rules) {
            join(r.owner_part_ids); // rule owners must translate together, even without an explicit couple
            if (r.keep_angle_fixed) for (int i : r.owner_part_ids) locked[i] = 1;
        }
        Mask pinned(n);
        for (int i = 0; i < n; ++i) {
            while (root[i] != root[root[i]]) root[i] = root[root[i]];
            groups[root[i]].push_back(i);
            const auto& p = b.parts[i];
            if (p.fixed || p.ref.starts_with("OPP_")) pinned[root[i]] = 1;
            if (!p.can_rotate) locked[i] = 1;
            poses[i] = warm && !cfg.warm_poses.empty() && !p.fixed ? cfg.warm_poses[i] : native(p);
        }
        if (warm) for (int i : cfg.dirty_parts) active[root[i]] = 1;
        for (int i = 0; i < n; ++i) if (root[i] == i) {
            if (groups[i].size() > 1) locked[i] = 1;
            active[i] = !pinned[i] && (!warm || active[i]);
            if (active[i]) order.push_back(i);
            else for (int j : groups[i]) commit(j, poses[j]);
        }
        std::sort(order.begin(),order.end(),[&](int i,int j) { return before(i,j); });
    }

    void plan(SolveResult& out, uint32_t seed) {
        PowerDiagramResult ot;
        if (!warm) ot = equilibrate_power_diagram_ot(b,env,web,seed,cfg.ot_max_iters);
        out.voronoi_nuclei = web.movable_nuclei;
        for (size_t k = 0; k < web.movable_nuclei.size(); ++k) {
            const int i = web.movable_nuclei[k];
            const bool held = warm || placed[i];
            double x = held ? poses[i].x_nm : ot.cx_nm[k];
            double y = held ? poses[i].y_nm : ot.cy_nm[k];
            vor.emplace_back(x,y);
            out.voronoi_cx_mm.push_back(x*mm);
            out.voronoi_cy_mm.push_back(y*mm);
            out.voronoi_weight_mm2.push_back(held ? 0. : ot.weight_mm2[k]);
            if (!held) { poses[i].x_nm = std::llround(x); poses[i].y_nm = std::llround(y); }
        }
    }

    XY target(int id) const {
        const int owner = web.owner1[id], other = web.owner2[id];
        XY here = center(poses[id]);
        if (!web.shell[id]) return here;
        XY t{};
        double sum = 0;
        for (int i : groups[id]) for (const auto& e : links[i]) if (placed[e.peer]) {
            Pt q = pad(e.peer,e.peer_pad,poses[e.peer]);
            double mult = e.net->tier == 1 ? 2.0 : (b.parts[e.peer].fixed ? 1.5 : 1.0);
            double w = e.weight * mult;
            t.x += w*(q.x - b.parts[i].x0_nm + b.parts[id].x0_nm);
            t.y += w*(q.y - b.parts[i].y0_nm + b.parts[id].y0_nm);
            sum += w;
        }
        if (sum > 0) t = {t.x/sum,t.y/sum};
        else t = owner >= 0 ? center(poses[owner]) : here;
        if (web.is_bridge[id] && owner >= 0 && other >= 0) {
            t.x = .65*t.x + .175*(poses[owner].x_nm+poses[other].x_nm);
            t.y = .65*t.y + .175*(poses[owner].y_nm+poses[other].y_nm);
        }
        return t;
    }

    // Solve the local weighted graph Laplacian by Gauss-Seidel. Unknowns
    // are rigid-group origins. Include pin offsets on both ends; all external
    // pins are Dirichlet boundary values, never optimization variables.
    std::vector<XY> harmonic(const Ids& cluster) const {
        struct Term { int j; double weight; XY delta; };
        std::vector<std::vector<Term>> terms(n);
        std::vector<XY> x(n);
        Mask unknown(n);
        for (int id : cluster) { unknown[id] = 1; x[id] = center(poses[id]); }
        for (int id : cluster) for (int i : groups[id]) {
            Pose qi = offset(id,i,{0,0,poses[id].ang_deg});
            for (const auto& e : links[i]) {
                int j = root[e.peer];
                if (j == id) continue;
                Pt a = pad(i,e.pad,qi);
                Pose qj = unknown[j] ? offset(j,e.peer,{0,0,poses[j].ang_deg}) : poses[e.peer];
                Pt z = pad(e.peer,e.peer_pad,qj);
                terms[id].push_back({j,e.weight,{double(z.x-a.x),double(z.y-a.y)}});
            }
        }
        for (int iter = 0; iter < 80 && !expired(); ++iter) {
            double change = 0;
            for (int id : cluster) {
                // Weak tether fixes the translation of a disconnected component.
                double w = .01;
                XY t{w*poses[id].x_nm,w*poses[id].y_nm};
                for (const auto& term : terms[id]) {
                    t.x += term.weight*(x[term.j].x + term.delta.x);
                    t.y += term.weight*(x[term.j].y + term.delta.y);
                    w += term.weight;
                }
                t = {t.x/w,t.y/w};
                change = std::max(change,distance(t,x[id]));
                x[id] = t;
            }
            if (change < 1.) break;
        }
        return x;
    }

    std::vector<double> angles(int id, XY t) const {
        const auto& p = b.parts[id];
        if (locked[id]) return {norm_angle(p.ang0_deg)};
        std::vector<double> a;
        const bool restricted = !p.allowed_angles.empty();
        auto is_allowed = [&](double v) {
            if (!restricted) return true;
            return std::any_of(p.allowed_angles.begin(), p.allowed_angles.end(),
                               [&](double x) { return norm_angle(x) == v; });
        };
        auto add = [&](double v) {
            v = norm_angle(v);
            if (!is_allowed(v)) return;
            if (std::find(a.begin(),a.end(),v) == a.end()) a.push_back(v);
        };
        if (!restricted) for (int v = 0; v < 360; v += 90) add(v);
        else for (double v : p.allowed_angles) add(v);
        if (cfg.angle_mode >= 1 && (p.is_two_pin || (cfg.angle_mode == 2 && !web.shell[id])))
            for (int v = 45; v < 360; v += 90) add(v);
        if (cfg.angle_mode == 2 && p.is_two_pin) {
            int owner = web.owner1[id];
            for (int v = 0; v < 360; v += 90) {
                if (owner >= 0 && b.parts[owner].fixed) add(poses[owner].ang_deg + v);
                if (b.has_circle_center && std::hypot(t.y-b.circle_cy_nm,t.x-b.circle_cx_nm) > 12*NM)
                    add(v + 15*std::round(-std::atan2(t.y-b.circle_cy_nm,t.x-b.circle_cx_nm)*12/PI));
            }
        }
        if (a.empty()) a.push_back(norm_angle(p.ang0_deg));
        return a;
    }

    Box bounds(int id, double a) const {
        Pose q{0,0,a};
        Box box = part_court_at(b.parts[id],q).bbox;
        for (int i : groups[id]) if (i != id) {
            auto e = part_court_at(b.parts[i],offset(id,i,q)).bbox;
            box.x0 = std::min(box.x0,e.x0); box.x1 = std::max(box.x1,e.x1);
            box.y0 = std::min(box.y0,e.y0); box.y1 = std::max(box.y1,e.y1);
        }
        return box;
    }

    double layout_cost(int id, Pose q, XY t, Box box, const Ids& siblings) const {
        const auto& p = b.parts[id];
        const int level = web.shell[id], owner = web.owner1[id];
        double score = geodesic_mm(q.x_nm*mm, q.y_nm*mm, t.x*mm, t.y*mm, slots)*(level ? 1. : 12.);
        for (int64_t d : b.datum_x_nm) if (std::abs(d-q.x_nm) <= 125000) score -= level ? .4 : 3.;
        for (int64_t d : b.datum_y_nm) if (std::abs(d-q.y_nm) <= 125000) score -= level ? .4 : 3.;
        if (level == 0) return score;
        if (owner >= 0) {
            XY delta{double(q.x_nm-poses[owner].x_nm),double(q.y_nm-poses[owner].y_nm)};
            double radius = distance(delta,{});
            double geo_owner = geodesic_mm(q.x_nm*mm, q.y_nm*mm, poses[owner].x_nm*mm, poses[owner].y_nm*mm, slots);
            score += (level == 1 ? .45 : web.is_bridge[id] ? .12 : .25)*geo_owner;
            if (geo_owner > radius*mm + 1.0) score += (level == 1 ? 12.0 : 4.0);
            // Use the actual package axis (a native passive need not be horizontal).
            if (p.is_two_pin && p.pads.size() >= 2) {
                auto a = pad(id,0,q), z = pad(id,1,q);
                double ux = z.x-a.x, uy = z.y-a.y;
                double length = std::max(1.,std::sqrt(ux*ux+uy*uy));
                ux /= length; uy /= length;
                score -= .9*std::abs(delta.x*ux+delta.y*uy)/std::max(1.,radius);
                if (b.parts[owner].fixed) {
                    double theta = poses[owner].ang_deg*PI/180.;
                    score -= .35*std::max(std::abs(ux*std::cos(theta)-uy*std::sin(theta)),
                                           std::abs(ux*std::sin(theta)+uy*std::cos(theta)));
                }
                if (b.has_circle_center && cfg.angle_mode == 2) {
                    double x = q.x_nm-b.circle_cx_nm, y = q.y_nm-b.circle_cy_nm;
                    double r = std::sqrt(x*x+y*y);
                    if (r > 12*NM) score -= .6*std::max(std::abs(x*ux+y*uy),std::abs(x*uy-y*ux))/r;
                }
            }
        }
        for (int s : siblings) {
            int64_t dx = std::abs(q.x_nm-poses[s].x_nm), dy = std::abs(q.y_nm-poses[s].y_nm);
            if (dx+dy <= 4*NM && std::min(dx,dy) <= 100000) score -= 1.15;
        }
        // Sample the swept courtyard, not just its center: a long package
        // can choke a pin escape while its center is well outside the field.
        const bool is_cap_ref = p.ref.size() >= 2 && (p.ref[0] == 'C' || p.ref[0] == 'c') &&
            std::isdigit(static_cast<unsigned char>(p.ref[1]));
        const bool bypass_cap = p.is_two_pin &&
            (p.role == "bypass" || p.role == "decoupling" ||
             (is_cap_ref && std::any_of(links[id].begin(),links[id].end(),[](const Link& e){return e.net->tier == 1;})));
        if (level >= 2 && !porosity.empty() && !bypass_cap) {
            float peak = 0;
            auto floor_div_i64 = [](int64_t a, int64_t b) -> int64_t {
                return a / b - (a % b < 0);
            };
            for (int64_t y : {box.y0,(box.y0+box.y1)/2,box.y1-1})
                for (int64_t x : {box.x0,(box.x0+box.x1)/2,box.x1-1}) {
                    auto ix = floor_div_i64(q.x_nm+x-env.sat_x0, env.sat_step);
                    auto iy = floor_div_i64(q.y_nm+y-env.sat_y0, env.sat_step);
                    if (ix >= 0 && ix < env.sat_nx && iy >= 0 && iy < env.sat_ny)
                        peak = std::max(peak,porosity[iy*env.sat_nx+ix]);
                }
            score += 3.5*peak;
        }
        return score;
    }

    double electrical_cost(int id, Pose q, const std::vector<Seg4>& existing) const {
        double cost = 0;
        if (!web.shell[id])
            cost += score_nucleus_dps_pose(b,web,poses,placed,vor,id,q);
        std::vector<Seg4> added;
        for (int i : groups[id]) {
            Pose here = offset(id,i,q);
            // Incremental Prim attachment: one shortest connection per pad
            // instead of the full clique of every large shared supply net.
            for (size_t k = 0; k < links[i].size();) {
                const auto& link = links[i][k];
                Pt start = pad(i,link.pad,here);
                double best = std::numeric_limits<double>::infinity();
                Pt end{};
                do {
                    const auto& e = links[i][k++];
                    if (!placed[e.peer]) continue;
                    Pt dest = pad(e.peer,e.peer_pad,poses[e.peer]);
                    double d = slots.empty()
                        ? std::hypot(double(dest.x-start.x)*mm, double(dest.y-start.y)*mm)
                        : geodesic_mm(start.x*mm, start.y*mm, dest.x*mm, dest.y*mm, slots);
                    if (d < best) { best = d; end = dest; }
                } while (k < links[i].size() && links[i][k].pad == link.pad && links[i][k].net == link.net);
                if (!std::isfinite(best)) continue;
                const double wl_gain = link.net->tier == 1 ? .12 : .05;
                cost += wl_gain*link.net->weight*best;
                if (!slots.empty()) {
                    double straight = std::hypot(double(end.x-start.x)*mm, double(end.y-start.y)*mm);
                    if (best > straight + 1.0)
                        cost += (link.net->tier == 1 ? 1.5 : 0.6) * link.net->weight;
                }
                added.push_back({start.x*mm,start.y*mm,end.x*mm,end.y*mm,link.net->id});
                double margin = std::max(.25, b.copper_gap_nm*mm+link.net->width_mm+.12);
                cost += 1.25*separation_cost(added.back(),existing,margin);
            }
        }
        std::vector<int> counts;
        count_incremental_crossings(added,existing,counts);
        cost += 3.*(std::accumulate(counts.begin(),counts.end(),0) + count_segment_crossings(added));
        // Keep a trace-width channel out of unrelated packages, including
        // otherwise electrically isolated placements with no new edges.
        double radius = .45*std::sqrt(std::max(0.,b.parts[id].court0.area_mm2)) + b.copper_gap_nm*mm;
        for (const auto& s : existing) {
            if (point_segment(q.x_nm*mm,q.y_nm*mm,s) >= radius) continue;
            if (std::none_of(links[id].begin(),links[id].end(),[&](const Link& e){return e.net->id == s.net_id;}))
                cost += 1.8;
        }
        return cost;
    }

    std::vector<BranchSpec> probes(int id) const {
        std::vector<BranchSpec> out;
        for (const auto& br : ac.branches) {
            if ((root[br.part_a] == id && placed[br.part_b]) ||
                (root[br.part_b] == id && placed[br.part_a])) out.push_back(br);
        }
        // Bridges need a probe even when they missed the automatic branch cap.
        for (int i : groups[id]) for (const auto& e : links[i]) {
            if (!placed[e.peer] || (!web.is_bridge[i] && e.net->tier > 2)) continue;
            if (std::none_of(out.begin(),out.end(),[&](const auto& br){return br.net_id == e.net->id;}))
                out.push_back({"probe",e.net->id,e.net->name,i,e.pad,e.peer,e.peer_pad,e.net->width_mm,e.net->weight,false});
        }
        std::stable_sort(out.begin(),out.end(),[](const auto& a,const auto& b){return a.weight > b.weight;});
        if (out.size() > 3) out.resize(3);
        return out;
    }

    double hum_cost(int id, Pose q, const std::vector<BranchSpec>& branches) {
        Extras saved;
        for (int i : groups[id]) {
            saved.emplace_back(i,poses[i]);
            poses[i] = offset(id,i,q);
            placed[i] = 1;
        }
        double cost = 0;
        for (const auto& br : branches) {
            if (expired()) break;
            auto r = router.hum_probe(poses,placed,br);
            cost += r.found ? .8*std::max(0.,r.length_mm-r.straight_mm) + (r.straight_clear ? 0. : .6) : 9.;
        }
        for (auto [i,old] : saved) { poses[i] = old; placed[i] = 0; }
        return cost;
    }

    // Keep only K nearest origins per distinct oriented box. The expensive
    // candidate terms and polygon tests never run in the full-grid inner loop.
    std::vector<Candidate> shortlist(int id, XY t, const std::vector<double>& axes) {
        build_integral_image(grid.data(),env.sat_nx,env.sat_ny,integral);
        Ids siblings;
        for (int i = 0; i < n; ++i) if (placed[i] && !b.parts[i].fixed &&
            web.owner1[i] == web.owner1[id] && web.shell[i] == web.shell[id]) siblings.push_back(i);
        std::vector<Candidate> all;
        std::vector<Pt> origins;
        struct Near { double d; Pt pt; bool operator<(const Near& o) const { return d < o.d; } };
        std::vector<std::pair<Box,std::vector<Near>>> cache;
        const bool local = warm || deadline != Time::max();
        const size_t k = local ? 24 : 64;
        for (double a : axes) {
            if (expired()) break;
            const auto box = bounds(id,a);
            auto it = std::find_if(cache.begin(),cache.end(),[&](const auto& kv) {
                const Box& c = kv.first;
                return box.x0==c.x0 && box.x1==c.x1 && box.y0==c.y0 && box.y1==c.y1;
            });
            if (it == cache.end()) {
                query_free_sat(integral,env.sat_nx,env.sat_ny,env.sat_x0,env.sat_y0,env.sat_step,
                               box.x1-box.x0, box.y1-box.y0, origins);
                cache.push_back({box,{}});
                it = cache.end()-1;
                auto& near = it->second;
                near.reserve(k);
                const double tx = t.x+box.x0, ty = t.y+box.y0;
                const double tcx = t.x*mm, tcy = t.y*mm;
                for (Pt o : origins) {
                    double d = slots.empty()
                        ? (sq(o.x-tx)+sq(o.y-ty))
                        : sq(geodesic_mm((o.x-box.x0)*mm, (o.y-box.y0)*mm, tcx, tcy, slots));
                    if (near.size() == k) {
                        if (d >= near.front().d) continue;
                        std::pop_heap(near.begin(),near.end()); near.pop_back();
                    }
                    near.push_back({d,o}); std::push_heap(near.begin(),near.end());
                }
            }
            std::vector<Candidate> axis;
            for (const auto& v : it->second) {
                Pose q{v.pt.x-box.x0,v.pt.y-box.y0,a};
                axis.push_back({layout_cost(id,q,t,box,siblings),q});
            }
            const size_t keep = std::min<size_t>(axis.size(),web.shell[id] ? (local ? 6 : 12) : 4);
            std::partial_sort(axis.begin(),axis.begin()+keep,axis.end());
            all.insert(all.end(),axis.begin(),axis.begin()+keep);
        }
        auto existing = build_ratsnest_segments(b,poses,placed);
        for (auto& c : all) {
            if (expired()) return {};
            c.score += electrical_cost(id,c.pose,existing);
        }
        std::sort(all.begin(),all.end());
        return all;
    }

    std::optional<Pose> fallback(int id, XY t, const std::vector<double>& axes) const {
        // SAT is deliberately conservative: e.g. the notch in a rigid L can
        // straddle a fixed pad, or a narrow strip can sit off the 0.25 mm grid.
        // Pre-prune by the allowed-outline bbox and try free-grid sites first
        // before sweeping the remaining in-bounds sites for full completeness.
        const Time fb_deadline = (deadline != Time::max())
            ? deadline
            : (Clock::now() + std::chrono::seconds(30));
        int tick = 0;
        auto fb_expired = [&] { return (++tick & 63) == 0 && Clock::now() >= fb_deadline; };
        auto ang_ok = [&](double deg) {
            return std::find(axes.begin(), axes.end(), norm_angle(deg)) != axes.end();
        };
        for (Pose q : {poses[id], native(b.parts[id])})
            if (ang_ok(q.ang_deg) && legal(id, q)) return q;
        if (Clock::now() >= fb_deadline) return {};

        const auto& allowed = b.allowed_polys.empty() ? b.edge_polys : b.allowed_polys;
        Box abb = allowed.front().bbox;
        for (const auto& p : allowed) {
            abb.x0 = std::min(abb.x0, p.bbox.x0); abb.x1 = std::max(abb.x1, p.bbox.x1);
            abb.y0 = std::min(abb.y0, p.bbox.y0); abb.y1 = std::max(abb.y1, p.bbox.y1);
        }
        std::vector<Box> boxes, pboxes;
        boxes.reserve(axes.size());
        pboxes.reserve(axes.size());
        for (double a : axes) {
            boxes.push_back(bounds(id, a));
            pboxes.push_back(part_court_at(b.parts[id], {0, 0, a}).bbox);
        }
        auto fits_abb = [&](Pose q, const Box& pb) {
            return q.x_nm + pb.x0 >= abb.x0 && q.x_nm + pb.x1 <= abb.x1 &&
                   q.y_nm + pb.y0 >= abb.y0 && q.y_nm + pb.y1 <= abb.y1;
        };

        std::vector<std::pair<double, Pt>> free_sites, blocked_sites;
        const size_t total = size_t(env.sat_nx) * env.sat_ny;
        free_sites.reserve(total / 2 + 1);
        for (int y = 0; y < env.sat_ny; ++y) {
            if (fb_expired()) return {};
            for (int x = 0; x < env.sat_nx; ++x) {
                Pt p{env.sat_x0 + x * env.sat_step, env.sat_y0 + y * env.sat_step};
                const double d2 = sq(p.x - t.x) + sq(p.y - t.y);
                if (!grid[size_t(y) * env.sat_nx + x]) free_sites.push_back({d2, p});
                else blocked_sites.push_back({d2, p});
            }
        }
        auto try_sites = [&](std::vector<std::pair<double, Pt>>& sites) -> std::optional<Pose> {
            std::sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& s : sites) {
                if (fb_expired()) return {};
                for (size_t k = 0; k < axes.size(); ++k) {
                    // Try both the footprint anchor and the oriented box origin. A
                    // narrow slot may fit only the latter when the anchor is off-grid.
                    Pose q{s.second.x, s.second.y, axes[k]};
                    if (fits_abb(q, pboxes[k]) && legal(id, q)) return q;
                    if (boxes[k].x0 % env.sat_step || boxes[k].y0 % env.sat_step) {
                        q.x_nm -= boxes[k].x0;
                        q.y_nm -= boxes[k].y0;
                        if (fits_abb(q, pboxes[k]) && legal(id, q)) return q;
                    }
                }
            }
            return {};
        };
        if (auto found = try_sites(free_sites)) return found;
        return try_sites(blocked_sites);
    }

    bool place(int id, XY t, double rotate_delta = 0.0) {
        if (expired()) return false;
        auto axes = angles(id,t);
        std::optional<Pose> best;
        if (rotate_delta != 0.0) {
            Pose q = poses[id];
            q.ang_deg = norm_angle(q.ang_deg + rotate_delta);
            if (locked[id] || std::find(axes.begin(),axes.end(),q.ang_deg) == axes.end()) return false;
            axes = {q.ang_deg};
            if (legal(id,q)) best = q;
        }
        if (!best) {
            auto candidates = shortlist(id,t,axes);
            auto branches = probes(id);
            int remaining = warm || deadline != Time::max() ? 3 : 6;
            double score = std::numeric_limits<double>::infinity();
            for (const auto& c : candidates) {
                if (expired()) return false;
                if (c.score >= score) break;
                if (!legal(id,c.pose)) continue;
                double s = c.score;
                if (!branches.empty()) s += hum_cost(id,c.pose,branches);
                if (s < score) { score = s; best = c.pose; }
                if (--remaining == 0) break;
            }
        }
        if (!best && deadline == Time::max()) best = fallback(id,t,axes);
        if (!best || expired()) return false;
        for (int i : groups[id]) commit(i,offset(id,i,*best));
        return true;
    }

    void polish(const Ids& ids) {
        for (int i : ids) {
            if (expired()) break;
            if (locked[i] || !b.parts[i].is_two_pin || links[i].empty()) continue;
            Pose flip = poses[i];
            flip.ang_deg = norm_angle(flip.ang_deg+180.);
            auto axes = angles(i,target(i));
            if (std::find(axes.begin(),axes.end(),flip.ang_deg) == axes.end()) continue;
            // Euclidean distance strictly penalizes X-crossings that tie under L1 Manhattan.
            auto length = [&](Pose q) {
                double cost = 0;
                for (const auto& e : links[i]) {
                    if (!placed[e.peer]) continue;
                    auto a = pad(i,e.pad,q), z = pad(e.peer,e.peer_pad,poses[e.peer]);
                    cost += e.weight*geodesic_mm(a.x*mm, a.y*mm, z.x*mm, z.y*mm, slots);
                }
                return cost;
            };
            if (length(flip)+.05 >= length(poses[i])) continue;
            placed[i] = 0;
            if (legal(i,flip)) commit(i,flip);
            placed[i] = 1;
        }
    }

    bool grow(const Ids& ids, const std::vector<XY>& goals, int rotate = -1, double rotate_delta = 0.0) {
        bool refresh = true;
        for (int id : ids) {
            if (expired()) return false;
            if (refresh && web.shell[id] > 0 && cfg.porosity_strength > 0) {
                porosity = compute_porosity_field(b,env,poses,placed,cfg.porosity_strength);
                refresh = false;
            }
            XY t = target(id);
            if (!goals.empty()) {
                // After a nucleus turns, always target its newly exposed pins.
                double mix = web.shell[id] == 0 ? 1. : rotate >= 0 ? .15 : .65;
                t.x += mix*(goals[id].x-t.x); t.y += mix*(goals[id].y-t.y);
            }
            if (!place(id,t,id == rotate ? rotate_delta : 0.0)) return false;
        }
        polish(ids);
        return !expired();
    }

    // One objective for the incumbent, every complete repair and the portfolio.
    // Wirelength is the unweighted length of the non-plane MST ratsnest, in mm.
    void audit(SolveResult& r) const {
        r.hard_error = verify_hard_geometry_cpp(b,poses);
        r.hard_ok = r.hard_error.empty();
        auto edges = build_ratsnest_segments(b,poses,placed);
        r.crossings = count_segment_crossings(edges);
        r.total_wl_mm = r.tier1_wl_mm = 0;
        for (const auto& s : edges) {
            double d = geodesic_mm(s.x0, s.y0, s.x1, s.y1, slots);
            r.total_wl_mm += d;
            if (tier1.contains(s.net_id)) r.tier1_wl_mm += d;
        }
        r.route_summary = router.negotiate_branches(poses,placed,ac.branches,std::max(1,cfg.pathfinder_iters));
    }

    // Attribute failed paths and congestion to both endpoints and obstructing
    // packages. A fixed-to-fixed connection can still have a movable blocker.
    std::vector<double> blame(const SolveResult& r) const {
        std::vector<double> heat(n);
        auto edges = build_ratsnest_segments(b,poses,placed);
        std::vector<int> nc;
        count_incremental_crossings(edges,edges,nc);
        for (size_t k = 0; k < edges.size(); ++k) {
            const auto& s = edges[k];
            double slot_pen = 0.0;
            if (!slots.empty()) {
                double straight = std::hypot(s.x1 - s.x0, s.y1 - s.y0);
                double geo = geodesic_mm(s.x0, s.y0, s.x1, s.y1, slots);
                if (geo > straight + 1.0) slot_pen = 1.5 * (geo - straight);
            }
            if (!nc[k] && slot_pen <= 0.0) continue;
            for (int i = 0; i < n; ++i) {
                for (const auto& link : links[i]) if (link.net->id == s.net_id) {
                    heat[root[i]] += 2.*nc[k] + slot_pen;
                    break;
                }
            }
        }
        for (size_t k = 0; k < ac.branches.size() && k < r.route_summary.results.size(); ++k) {
            const auto& br = ac.branches[k];
            const auto& route = r.route_summary.results[k];
            const auto a = pad(br.part_a,br.pad_a,poses[br.part_a]);
            const auto z = pad(br.part_b,br.pad_b,poses[br.part_b]);
            Seg4 chord{a.x*mm,a.y*mm,z.x*mm,z.y*mm,br.net_id};
            count_incremental_crossings({chord},edges,nc);
            double score = !route.found ? 1000. : 1.+20.*std::clamp(route.detour_ratio-1.,0.,20.) +
                                 3.*route.via_count + std::min(10.,route.congestion_cost);
            score += 4.*nc.front();
            heat[root[br.part_a]] += score;
            heat[root[br.part_b]] += score;
            for (int id : order) for (int i : groups[id]) {
                if (i == br.part_a || i == br.part_b) continue;
                double d = point_segment(poses[i].x_nm*mm,poses[i].y_nm*mm,chord);
                double radius = .6*std::sqrt(std::max(0.,b.parts[i].court0.area_mm2)) + .5;
                if (d < radius) heat[id] += score*.75*(1.-d/radius);
            }
        }
        // Charge the nucleus for pressure in its first ring as well.
        for (int i : order) if (web.shell[i] == 1 && web.owner1[i] >= 0 && root[web.owner1[i]] != i)
            heat[root[web.owner1[i]]] += .5*heat[i];
        return heat;
    }

    Ids neighborhood(const std::vector<double>& heat, int attempt, int stale,
                     int& rotate, double& rotate_delta, bool& swap_pair) {
        Ids ranked = order;
        std::stable_sort(ranked.begin(),ranked.end(),[&](int i,int j){return heat[i] > heat[j];});
        // Cycle through +90, +180, +270 rotations across rotatable nuclei so CG-ALNS
        // can reach opposite orientations even when an intermediate 90-degree turn fails.
        rotate = -1;
        rotate_delta = 0.0;
        swap_pair = false;
        if (attempt % 5 == 0) {
            Ids rot_nuclei;
            for (int i : ranked) if (!web.shell[i] && !locked[i]) rot_nuclei.push_back(i);
            if (!rot_nuclei.empty()) {
                static constexpr double kDeltas[3] = {90.0, 180.0, 270.0};
                const int rot_slot = attempt / 5;
                const int nuc = rot_nuclei[(rot_slot / 3) % rot_nuclei.size()];
                const auto a = angles(nuc, center(poses[nuc]));
                for (int d = 0; d < 3; ++d) {
                    const double delta = kDeltas[(rot_slot + d) % 3];
                    if (std::find(a.begin(), a.end(), norm_angle(poses[nuc].ang_deg + delta)) != a.end()) {
                        rotate = nuc;
                        rotate_delta = delta;
                        break;
                    }
                }
            }
        }
        const int pivot = rotate >= 0 ? rotate : ranked[(attempt ? attempt-1 : 0) % ranked.size()];
        Ids result{pivot};
        size_t used = groups[pivot].size();
        const size_t limit = rotate >= 0 ? 6 : size_t(3 + rng() % 4 + (stale >= 3 ? 2 : 0));
        std::vector<double> affinity(n);
        for (int i : groups[pivot]) for (const auto& e : links[i]) affinity[root[e.peer]] += e.weight;
        for (int i : ranked) {
            double d = distance(center(poses[i]),center(poses[pivot]))*mm;
            affinity[i] += 5./(1.+d) + std::min(4.,heat[i]*.1) + std::generate_canonical<double,32>(rng);
            if (web.owner1[i] == web.owner1[pivot]) affinity[i] += 2.;
        }
        std::stable_sort(ranked.begin(),ranked.end(),[&](int i,int j){return affinity[i] > affinity[j];});
        for (int i : ranked) {
            if (i == pivot || used+groups[i].size() > limit) continue;
            if (rotate >= 0 && (web.owner1[i] != pivot || web.shell[i] != 1)) continue;
            result.push_back(i);
            used += groups[i].size();
        }
        std::stable_sort(result.begin(),result.end(),[&](int i,int j){return web.shell[i] < web.shell[j];});
        if (rotate < 0 && attempt % 4 == 2 && result.size() >= 2) {
            swap_pair = true;
        } else if (rotate < 0 && stale >= 2 && result.size() >= 2) {
            // Shuffle same-shell placement order on stalls to break greedy packing deadlocks.
            for (size_t s = 0; s < result.size();) {
                size_t e = s + 1;
                while (e < result.size() && web.shell[result[e]] == web.shell[result[s]]) ++e;
                if (e - s > 1) std::shuffle(result.begin() + std::ptrdiff_t(s), result.begin() + std::ptrdiff_t(e), rng);
                s = e;
            }
        }
        return result;
    }

    int refine(SolveResult& current, double budget, double audit_ms) {
        const Time start = Clock::now();
        // Leave headroom for completing an in-flight SAT query and restoring
        // the transaction when the cooperative deadline fires.
        budget -= std::min(.5, .10*budget);
        deadline = start + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double,std::milli>(std::min(budget,1e9)));
        int accepted = 0, stale = 0;
        auto heat = blame(current);
        // Router calls are not interruptible; reserve measured audit time
        // before launching another one. Check the deadline inside growth too.
        auto can_audit = [&] { return elapsed(start)+1.35*audit_ms < budget && !expired(); };
        for (int attempt = 0; stale < (warm ? 5 : 14) && can_audit(); ++attempt) {
            int rotate = -1;
            double rotate_delta = 0.0;
            bool swap_pair = false;
            auto cluster = neighborhood(heat,attempt,stale,rotate,rotate_delta,swap_pair);
            auto goals = harmonic(cluster);
            if (swap_pair) {
                // Swap goals and placement order of two same-shell cluster peers to uncross swaps.
                for (size_t a = 0; a + 1 < cluster.size(); ++a) {
                    if (web.shell[cluster[a]] == web.shell[cluster[a + 1]]) {
                        const int u = cluster[a], v = cluster[a + 1];
                        goals[u] = center(poses[v]);
                        goals[v] = center(poses[u]);
                        std::swap(cluster[a], cluster[a + 1]);
                        break;
                    }
                }
            }
            Extras snapshot;
            for (int id : cluster) {
                if (attempt > 1 && rotate < 0 && !swap_pair) {
                    // Vary the repair radius after stalls, then contract on success.
                    double span = env.sat_step*std::min(8,stale+1);
                    std::uniform_real_distribution<double> jitter(-span,span);
                    goals[id].x += jitter(rng); goals[id].y += jitter(rng);
                }
                for (int i : groups[id]) {
                    snapshot.emplace_back(i,poses[i]);
                    placed[i] = 0;
                }
            }
            rebuild_grid(); // restamp to preserve overlaps between clearance halos
            if (grow(cluster,goals,rotate,rotate_delta) && can_audit()) {
                SolveResult trial;
                auto t = Clock::now();
                audit(trial);
                audit_ms = std::max(audit_ms,elapsed(t));
                if (!expired() && rank_of(trial) < rank_of(current)) {
                    current = std::move(trial);
                    ++accepted; stale = 0;
                    heat = blame(current);
                    continue;
                }
            }
            // Atomic rollback, including poses for groups not yet re-placed.
            for (const auto& [i,q] : snapshot) commit(i,q);
            ++stale;
        }
        deadline = Time::max();
        return accepted;
    }

public:
    Search(const BoardData& board, const SolverConfig& config, const StaticEnv& e,
           const FastRouter& r, uint32_t seed, bool incremental,
           const AutoConditioning* shared_ac = nullptr,
           const OnionWeb* shared_web = nullptr)
        : b(board), cfg(config), env(e), router(r), warm(incremental),
          shared_ac_(shared_ac), shared_web_(shared_web), n(int(b.parts.size())),
          rng(seed), links(n), priority(n), root(n), groups(n), locked(n), active(n), placed(n),
          poses(n), courts(n), pads(n), grid(env.static_grid) {}

    SolveResult solve(Time start, uint32_t seed) {
        SolveResult out;
        out.seed_used = seed;
        prepare();
        auto& times = out.timings;
        times.prep_ms = elapsed(start);
        auto t = Clock::now();
        plan(out,seed);
        if (!warm) times.ot_ms = elapsed(t);
        t = Clock::now();
        const bool complete = grow(order,warm ? harmonic(order) : std::vector<XY>{});
        if (!complete) {
            // Do not return a half-built board. Audit the complete input as
            // a last resort; leave every non-dirty warm pose exactly intact.
            for (int id : order) for (int i : groups[id])
                commit(i,warm && !cfg.warm_poses.empty() ? cfg.warm_poses[i] : native(b.parts[i]));
        }
        times.growth_ms = elapsed(t);
        bool have_audit = false;
        if (complete && !order.empty() && cfg.enable_cg_alns && cfg.alns_budget_ms > 0) {
            SolveResult incumbent;
            t = Clock::now();
            audit(incumbent);
            times.route_ms = elapsed(t);
            have_audit = true;
            double budget = cfg.alns_budget_ms;
            if (warm) budget = std::min(budget,45.-elapsed(start)-times.route_ms);
            if (budget > 1.35*times.route_ms) {
                t = Clock::now();
                out.alns_accepted = refine(incumbent,budget,times.route_ms);
                times.alns_ms = elapsed(t);
            }
            if (have_audit) {
                out.hard_ok = incumbent.hard_ok;
                out.hard_error = std::move(incumbent.hard_error);
                out.crossings = incumbent.crossings;
                out.total_wl_mm = incumbent.total_wl_mm;
                out.tier1_wl_mm = incumbent.tier1_wl_mm;
                out.route_summary = std::move(incumbent.route_summary);
            }
        }
        if (!have_audit) {
            t = Clock::now();
            audit(out);
            times.route_ms += elapsed(t);
        }
        out.poses = std::move(poses);
        out.shell = std::move(web.shell);
        out.owner1 = std::move(web.owner1);
        out.is_bridge = std::move(web.is_bridge);
        out.runtime_ms = elapsed(start);
        return out;
    }
};
} // namespace

SolveResult solve_single_seed(const BoardData& board, const SolverConfig& cfg, uint32_t seed,
                              const StaticEnv* shared_env, const FastRouter* shared_router) {
    auto start = Clock::now();
    validate(board,cfg);
    StaticEnv local_env;
    std::optional<FastRouter> local_router;
    if (!shared_env) { local_env = build_static_env(board,cfg.sat_step_nm); shared_env = &local_env; }
    if (!shared_router) shared_router = &local_router.emplace(board,cfg.detour_grid_mm);
    return Search(board,cfg,*shared_env,*shared_router,seed,false).solve(start,seed);
}

SolveResult solve_portfolio(const BoardData& board, const SolverConfig& cfg) {
    auto start = Clock::now();
    validate(board,cfg);
    const auto env = build_static_env(board,cfg.sat_step_nm);
    const FastRouter router(board,cfg.detour_grid_mm);
    const auto shared_ac = auto_condition_board(board,cfg);
    auto shared_web = peel_circuit_web(board,cfg.explicit_nuclei);
    // Drop dense affinity matrix before fanning out across concurrent seed threads.
    shared_web.affinity.clear();
    shared_web.affinity.shrink_to_fit();
    const int count = std::max(1,int(cfg.seeds.size()));
    std::vector<SolveResult> results(count);
    std::vector<std::exception_ptr> errors(count);
#ifdef _OPENMP
    const int threads = std::min(count,cfg.num_threads > 0 ? cfg.num_threads : omp_get_max_threads());
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
    for (int i = 0; i < count; ++i) {
        // An exception must not cross the OpenMP structured block.
        try {
            auto seed = cfg.seeds.empty() ? 42u : cfg.seeds[i];
            results[i] = Search(board,cfg,env,router,seed,false,&shared_ac,&shared_web)
                             .solve(Clock::now(),seed);
        } catch (...) { errors[i] = std::current_exception(); }
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    // Input order breaks exact ties, regardless of worker completion order.
    auto best = std::min_element(results.begin(),results.end(),[](const auto& a,const auto& b) {
        return rank_of(a) < rank_of(b);
    });
    best->runtime_ms = elapsed(start);
    return std::move(*best);
}

SolveResult solve_incremental(const BoardData& board, const SolverConfig& cfg) {
    auto start = Clock::now();
    validate(board,cfg);
    if (!cfg.warm_poses.empty() && cfg.warm_poses.size() != board.parts.size())
        throw std::invalid_argument("warm_poses must cover every part");
    for (const auto& q : cfg.warm_poses) {
        if (!std::isfinite(q.ang_deg)) throw std::invalid_argument("invalid warm angle");
        if (q.x_nm < -proto::kMaxCoordNm || q.x_nm > proto::kMaxCoordNm ||
            q.y_nm < -proto::kMaxCoordNm || q.y_nm > proto::kMaxCoordNm)
            throw std::invalid_argument("warm pose coordinate out of range");
    }
    for (int id : cfg.dirty_parts) if (id < 0 || size_t(id) >= board.parts.size())
        throw std::invalid_argument("invalid dirty part id");
    const auto env = build_static_env(board,cfg.sat_step_nm);
    const FastRouter router(board,cfg.detour_grid_mm);
    const auto seed = cfg.seeds.empty() ? 42u : cfg.seeds.front();
    return Search(board,cfg,env,router,seed,true).solve(start,seed);
}
} // namespace slime

