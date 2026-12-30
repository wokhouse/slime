#include "slime_types.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace slime {
namespace detail {
void static_mask(const BoardData&, int64_t, bool, int64_t&, int64_t&, int&, int&, std::vector<uint8_t>&);
}
namespace {
bool valid_pin(const BoardData& b, const std::vector<Pose>& poses, const std::vector<uint8_t>& placed,
               int i, int j) {
    return i >= 0 && size_t(i) < b.parts.size() && size_t(i) < poses.size() &&
        (placed.empty() || (size_t(i) < placed.size() && placed[i])) && j >= 0 && size_t(j) < b.parts[i].pads.size();
}
bool crosses(const Seg4& a, const Seg4& b) {
    auto side = [](const Seg4& s, long double x, long double y) {
        const long double dx = static_cast<long double>(s.x1)-s.x0, dy = static_cast<long double>(s.y1)-s.y0;
        const auto det = dx*(y-s.y0)-dy*(x-s.x0);
        return (det>0)-(det<0);
    };
    return a.net_id != b.net_id && side(a,b.x0,b.y0)*side(a,b.x1,b.y1) < 0 &&
        side(b,a.x0,a.y0)*side(b,a.x1,a.y1) < 0;
}
int count_against(const Seg4& a, const std::vector<Seg4>& segs, size_t i) {
    int count = 0;
#ifdef __AVX2__
    // Four strict orientation tests in parallel. Near cancellation, resolve the
    // lane in extended precision (including collinear and shared endpoints).
    const auto ax = _mm256_set1_pd(a.x0), ay = _mm256_set1_pd(a.y0);
    const auto bx = _mm256_set1_pd(a.x1), by = _mm256_set1_pd(a.y1);
    for (; i+4 <= segs.size(); i += 4) {
        const auto* s = segs.data()+i;
        const auto ids = _mm_setr_epi32(s[0].net_id,s[1].net_id,s[2].net_id,s[3].net_id);
        const auto same = _mm_cmpeq_epi32(ids,_mm_set1_epi32(a.net_id));
        const int active = 15 ^ _mm_movemask_ps(_mm_castsi128_ps(same));
        if (!active) continue;
        const auto cx = _mm256_setr_pd(s[0].x0,s[1].x0,s[2].x0,s[3].x0);
        const auto cy = _mm256_setr_pd(s[0].y0,s[1].y0,s[2].y0,s[3].y0);
        const auto dx = _mm256_setr_pd(s[0].x1,s[1].x1,s[2].x1,s[3].x1);
        const auto dy = _mm256_setr_pd(s[0].y1,s[1].y1,s[2].y1,s[3].y1);
        auto uncertain = _mm256_setzero_pd();
        auto side = [&](__m256d ux, __m256d uy, __m256d vx, __m256d vy) {
            auto mag = [](__m256d x){return _mm256_andnot_pd(_mm256_set1_pd(-0.0),x);};
            const auto l = ux*vy, r = uy*vx, v = l-r;
            const auto eps = (mag(l)+mag(r))*_mm256_set1_pd(1e-15);
            uncertain = _mm256_or_pd(uncertain,_mm256_cmp_pd(mag(v),eps,_CMP_LE_OQ));
            return _mm256_movemask_pd(v);
        };
        const int c = side(bx-ax,by-ay,cx-ax,cy-ay), d = side(bx-ax,by-ay,dx-ax,dy-ay);
        const int u = side(dx-cx,dy-cy,ax-cx,ay-cy), v = side(dx-cx,dy-cy,bx-cx,by-cy);
        unsigned retry = active & _mm256_movemask_pd(uncertain);
        count += std::popcount((c^d) & (u^v) & active & ~retry);
        for (; retry; retry &= retry-1) count += crosses(a,s[std::countr_zero(retry)]);
    }
#endif
    for (; i < segs.size(); ++i) count += crosses(a,segs[i]);
    return count;
}
} // namespace

int count_segment_crossings(const std::vector<Seg4>& segs) {
    int count = 0;
    for (size_t i = 0; i < segs.size(); ++i) count += count_against(segs[i],segs,i+1);
    return count;
}
void count_incremental_crossings(const std::vector<Seg4>& cands, const std::vector<Seg4>& existing,
                                 std::vector<int>& out) {
    out.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) out[i] = count_against(cands[i],existing,0);
}
std::vector<Seg4> build_ratsnest_segments(const BoardData& b, const std::vector<Pose>& poses,
                                          const std::vector<uint8_t>& placed) {
    std::vector<Seg4> out;
    for (const auto& net : b.nets) {
        if (is_ground_net(net.name) || net.pins.size() < 2 || net.pins.size() > 20) continue;
        Pt pts[20];
        int n = 0;
        for (auto [i,j] : net.pins) {
            if (!valid_pin(b,poses,placed,i,j)) continue;
            Pt p = part_pad_xy_at(b.parts[i],b.parts[i].pads[j],poses[i]);
            if (std::none_of(pts,pts+n,[&](Pt q){return p.x == q.x && p.y == q.y;})) pts[n++] = p;
        }
        if (n < 2) continue;
        double best[20];
        std::fill_n(best,n,std::numeric_limits<double>::infinity());
        int parent[20]{};
        int last = 0;
        for (int k = 1; k < n; ++k) {
            best[last] = -1;
            int pick = -1;
            for (int j = 0; j < n; ++j) if (best[j] >= 0) {
                double dx = pts[last].x-pts[j].x, dy = pts[last].y-pts[j].y;
                double d2 = dx*dx+dy*dy;
                if (d2 < best[j]) { best[j] = d2; parent[j] = last; }
                if (pick < 0 || best[j] < best[pick]) pick = j;
            }
            Pt a = pts[parent[pick]], z = pts[pick];
            // Seg4 is in mm: the solver compares these segments with trace-width margins.
            constexpr double mm = 1.0/NM;
            out.push_back({a.x*mm,a.y*mm,z.x*mm,z.y*mm,net.id});
            last = pick;
        }
    }
    return out;
}

namespace {
using Result = BranchRouteResult;
constexpr double diag = 1.4142135623730951;
constexpr double via_mm = 2.8;
struct PadBox {
    int part, pad, net;
    Box box;
};
struct Node {
    double f, g;
    int id, x, y;
    bool operator<(const Node& b) const {
        // Prefer a longer prefix on a flat octile plateau.
        return f != b.f ? f > b.f : g < b.g;
    }
};
struct Workspace {
    std::vector<PadBox> pads;
    std::vector<uint8_t> blocked;
    std::vector<double> score;
    std::vector<int> parent;
    std::vector<Node> heap;
    std::vector<int> usage;
    std::vector<float> history;
};
// A single immutable FastRouter is shared across OpenMP seeds. Only scratch
// storage persists per thread, never the contents of a previous board or pose.
thread_local Workspace scratch;

struct Congestion {
    std::vector<int>& usage;
    std::vector<float>& history;
    double present = 0;
};
struct Grid {
    int nx, ny;
    int64_t x0, y0, step;
    double mm;
    const std::vector<uint8_t>& blocked;
    int col(int64_t x) const { return int(std::clamp<long long>(std::llrint(double(x-x0)/step),0,nx-1)); }
    int row(int64_t y) const { return int(std::clamp<long long>(std::llrint(double(y-y0)/step),0,ny-1)); }
    std::pair<double,double> xy(int x, int y) const {
        return {double(x0+x*step)/NM,double(y0+y*step)/NM};
    }
};

void cache_pads(const BoardData& b, const std::vector<Pose>& poses, const std::vector<uint8_t>& placed,
                std::vector<PadBox>& pads) {
    pads.clear();
    for (int i = 0; i < int(b.parts.size()); ++i) {
        if (!valid_pin(b,poses,placed,i,0)) continue;
        const auto& p = b.parts[i];
        const auto& q = poses[i];
        const double da = norm_angle(p.ang0_deg-q.ang_deg);
        const int64_t tx = q.x_nm-p.x0_nm, ty = q.y_nm-p.y0_nm;
        for (int j = 0; j < int(p.pads.size()); ++j) {
            const auto& pad = p.pads[j];
            if (pad.poly0.outer.empty()) continue;
            const Box r = pad.poly0.bbox;
            Box z;
            if (da == 0) z = {r.x0+tx,r.y0+ty,r.x1+tx,r.y1+ty};
            else if (da == 90 || da == 180 || da == 270) {
                auto turn = [&](int64_t x, int64_t y){
                    return transform_pt(x,y,p.x0_nm,p.y0_nm,da,q.x_nm,q.y_nm,0);
                };
                Pt a = turn(r.x0,r.y0), d = turn(r.x1,r.y1);
                z = {std::min(a.x,d.x),std::min(a.y,d.y),std::max(a.x,d.x),std::max(a.y,d.y)};
            } else z = part_pad_poly_at(p,pad,q).bbox;
            pads.push_back({i,j,pad.net_id,z});
        }
    }
}

struct Window {
    const Grid& grid;
    Workspace& work;
    int left, top, stride, height, plane, sx, sy, gx, gy;
    int cell(int x, int y) const { return y*stride+x; }
    int global(int x, int y, bool back) const {
        return (top+y+(back ? grid.ny : 0))*grid.nx+left+x;
    }
    std::pair<double,double> xy(int x, int y) const { return grid.xy(left+x,top+y); }
    void rect(int x, int y, int r, int b, uint8_t value) {
        x = std::max(1,x-left); y = std::max(1,y-top);
        r = std::min(stride-2,r-left); b = std::min(height-2,b-top);
        if (r >= x) for (int j = y; j <= b; ++j)
            std::fill_n(work.blocked.data()+cell(x,j),r-x+1,value);
    }
    Window(const Grid& g, Workspace& w, const BranchSpec& br, Pt a, Pt b, int64_t copper,
           double margin, bool two_layers, Result& result) : grid(g), work(w) {
        // Padded one-cell blocked rim makes every neighbour lookup branch-free.
        const double safe_margin = std::clamp(std::isfinite(margin) ? margin : 0.0, 0.0, 1e5);
        const auto m = std::llrint(safe_margin*NM);
        left = g.col(std::min(a.x,b.x)-m)-1;
        top = g.row(std::min(a.y,b.y)-m)-1;
        stride = g.col(std::max(a.x,b.x)+m)-left+2;
        height = g.row(std::max(a.y,b.y)+m)-top+2;
        if (int64_t(stride)*height > std::numeric_limits<int>::max()/2) throw std::length_error("route window too large");
        plane = stride*height;
        sx = g.col(a.x)-left; sy = g.row(a.y)-top;
        gx = g.col(b.x)-left; gy = g.row(b.y)-top;
        w.blocked.resize(two_layers ? 2*plane : plane);
        auto* front = w.blocked.data();
        std::fill_n(front,stride,1);
        std::fill_n(front+plane-stride,stride,1);
        for (int j = 1; j < height-1; ++j) {
            auto* row = front+j*stride;
            row[0] = row[stride-1] = 1;
            std::copy_n(g.blocked.data()+global(1,j,false),stride-2,row+1);
        }
        if (two_layers) std::copy_n(front,plane,front+plane);
        const int64_t inflate = std::max<int64_t>(0,std::llrint(br.width_mm*.5*NM)+copper-g.step/2);
        const int64_t xmin = g.x0+(left+1)*g.step-inflate, ymin = g.y0+(top+1)*g.step-inflate;
        const int64_t xmax = g.x0+(left+stride-2)*g.step+inflate, ymax = g.y0+(top+height-2)*g.step+inflate;
        const Box* ends[2]{};
        auto clamp_int = [](double v) -> int {
            if (!std::isfinite(v)) return 0;
            constexpr double lo = static_cast<double>(std::numeric_limits<int>::min() / 2);
            constexpr double hi = static_cast<double>(std::numeric_limits<int>::max() / 2);
            return static_cast<int>(std::clamp(v, lo, hi));
        };
        for (const auto& pad : w.pads) {
            const Box& z = pad.box;
            if (pad.part == br.part_a && pad.pad == br.pad_a) { ends[0] = &z; continue; }
            if (pad.part == br.part_b && pad.pad == br.pad_b) { ends[1] = &z; continue; }
            if (pad.net >= 0 && pad.net == br.net_id) continue;
            if (z.x1 < xmin || z.y1 < ymin || z.x0 > xmax || z.y0 > ymax) continue;
            rect(clamp_int(std::floor((double(z.x0)-inflate-g.x0)/g.step)),
                 clamp_int(std::floor((double(z.y0)-inflate-g.y0)/g.step)),
                 clamp_int(std::ceil((double(z.x1)+inflate-g.x0)/g.step)),
                 clamp_int(std::ceil((double(z.y1)+inflate-g.y0)/g.step)),1);
        }
        for (const auto* z : ends) if (z) rect(g.col(z->x0),g.row(z->y0),g.col(z->x1),g.row(z->y1),0);
        const int radius = std::max(1,int(std::lrint(220000./g.step)));
        for (auto [x,y] : {std::pair{sx+left,sy+top},std::pair{gx+left,gy+top}})
            rect(x-radius,y-radius,x+radius,y+radius,0);
        result.straight_mm = std::hypot(double(b.x-a.x),double(b.y-a.y))/NM;
        result.straight_clear = true;
        const int steps = std::max(2,int(std::ceil(result.straight_mm/(g.mm*.5))));
        for (int i = 1; i < steps; ++i) {
            double t = double(i)/steps;
            int x = g.col(std::llrint(a.x+t*(b.x-a.x)))-left;
            int y = g.row(std::llrint(a.y+t*(b.y-a.y)))-top;
            if (front[cell(x,y)]) {result.straight_clear = false; break;}
        }
    }
};

void finish(Result& r, double length) {
    r.found = true;
    r.length_mm = std::max(r.straight_mm,length);
    r.detour_ratio = r.length_mm/std::max(r.straight_mm,.25);
}
void probe(const Window& w, Result& r) {
    if (r.straight_clear) {
        finish(r,r.straight_mm);
        r.path_mm = {w.xy(w.sx,w.sy),w.xy(w.gx,w.gy)};
        return;
    }
    // Sweep possible bend rows then columns. Each endpoint's reachable interval
    // is contiguous. Their intersection bounds all L, Z and single U detours.
    const auto* blocked = w.work.blocked.data();
    int best = std::numeric_limits<int>::max();
    auto sweep = [&](bool transpose) {
        int ax = transpose ? w.sy : w.sx, ay = transpose ? w.sx : w.sy;
        int bx = transpose ? w.gy : w.gx, by = transpose ? w.gx : w.gy;
        const int dx = transpose ? w.stride : 1, dy = transpose ? 1 : w.stride;
        auto limit = [&](int x, int y, int dir) {
            while (!blocked[x*dx+(y+dir)*dy]) y += dir;
            return y;
        };
        const int lo = std::max(limit(ax,ay,-1),limit(bx,by,-1));
        const int hi = std::min(limit(ax,ay,1),limit(bx,by,1));
        for (int y = lo; y <= hi; ++y) {
            int cost = std::abs(ay-y)+std::abs(by-y)+std::abs(ax-bx);
            if (cost >= best) continue;
            int x = std::min(ax,bx), end = std::max(ax,bx);
            while (x < end && !blocked[y*dy+x*dx]) ++x;
            if (x != end) continue;
            best = cost;
            auto bend = [&](int u){return transpose ? w.xy(y,u) : w.xy(u,y);};
            r.path_mm = {w.xy(w.sx,w.sy),bend(ax),bend(bx),w.xy(w.gx,w.gy)};
            if (cost == std::abs(ay-by)+std::abs(ax-bx)) break;
        }
    };
    sweep(false); sweep(true);
    if (best != std::numeric_limits<int>::max()) finish(r,best*w.grid.mm);
}

// A* on compact [layer][row][column] planes. Congestion affects search score
// only; reported detour length is the physical path plus the 2.8 mm via cost.
void astar(const Window& w, Result& r, const Congestion* costs, std::vector<int>* path) {
    auto& s = w.work;
    const bool two = int(s.blocked.size()) > w.plane;
    const double via = via_mm/w.grid.mm;
    s.score.assign(s.blocked.size(),std::numeric_limits<double>::infinity());
    s.parent.resize(s.blocked.size());
    auto& heap = s.heap;
    heap.clear();
    if (heap.capacity() < 1024) heap.reserve(1024);
    const int start = w.cell(w.sx,w.sy), goal = w.cell(w.gx,w.gy);
    s.score[start] = 0;
    s.parent[start] = -1;
    heap.push_back({0,0,start,w.sx,w.sy});
    const int dx[] = {1,-1,0,0,1,1,-1,-1};
    const int dy[] = {0,0,1,-1,1,-1,1,-1};
    int expanded = 0;
    while (!heap.empty() && expanded < 14000) {
        std::pop_heap(heap.begin(),heap.end());
        const Node cur = heap.back();
        heap.pop_back();
        if (cur.g > s.score[cur.id]) continue;
        ++expanded;
        if (cur.id == goal) {
            double length = 0;
            for (int id = goal; id >= 0; id = s.parent[id]) {
                int local = id >= w.plane ? id-w.plane : id;
                int x = local%w.stride, y = local/w.stride;
                r.path_mm.push_back(w.xy(x,y));
                if (path) path->push_back(w.global(x,y,id >= w.plane));
                if (id == start) break;
                int d = std::abs(id-s.parent[id]);
                if (d == w.plane) { ++r.via_count; length += via; }
                else length += d == 1 || d == w.stride ? 1 : diag;
            }
            std::reverse(r.path_mm.begin(),r.path_mm.end());
            r.congestion_cost = costs ? std::max(0.,cur.g-length)*w.grid.mm : 0.;
            finish(r,length*w.grid.mm);
            return;
        }
        auto relax = [&](int id, int x, int y, double step) {
            double ng = cur.g+step;
            if (ng+1e-9 >= s.score[id]) return;
            bool back = id >= w.plane;
            if (costs) {
                int k = w.global(x,y,back);
                ng += costs->present*costs->usage[k]+costs->history[k];
                if (ng+1e-9 >= s.score[id]) return;
            }
            s.score[id] = ng;
            s.parent[id] = cur.id;
            const int u = std::abs(x-w.gx), v = std::abs(y-w.gy);
            double h = std::max(u,v)+(diag-1)*std::min(u,v)+(back ? via : 0);
            // Round only the heap key: avoid floating point noise breaking ties
            // between permutations of exactly the same octilinear moves.
            heap.push_back({std::nearbyint((ng+h)*1e9),ng,id,x,y});
            std::push_heap(heap.begin(),heap.end());
        };
        for (int i = 0; i < 8; ++i) {
            const int v = dy[i]*w.stride, id = cur.id+dx[i]+v;
            if (s.blocked[id]) continue;
            if (i >= 4 && (s.blocked[cur.id+dx[i]] || s.blocked[cur.id+v])) continue;
            relax(id,cur.x+dx[i],cur.y+dy[i],i >= 4 ? diag : 1);
        }
        if (two) {
            const int id = cur.id < w.plane ? cur.id+w.plane : cur.id-w.plane;
            if (!s.blocked[id]) relax(id,cur.x,cur.y,via);
        }
    }
}

struct Search {
    const BoardData& b;
    const std::vector<Pose>& poses;
    const std::vector<uint8_t>& placed;
    Grid grid;
    Result route(const BranchSpec& br, double margin, bool hum = false,
                 const Congestion* costs = nullptr, std::vector<int>* path = nullptr) const {
        Result r;
        r.branch_id = br.id;
        if (path) path->clear();
        if (!valid_pin(b,poses,placed,br.part_a,br.pad_a) || !valid_pin(b,poses,placed,br.part_b,br.pad_b)) return r;
        auto pin = [&](int i, int j){return part_pad_xy_at(b.parts[i],b.parts[i].pads[j],poses[i]);};
        Window w(grid,scratch,br,pin(br.part_a,br.pad_a),pin(br.part_b,br.pad_b),b.copper_gap_nm,
                 margin,!hum && !br.front_only,r);
        if (hum) probe(w,r);
        else astar(w,r,costs,path);
        return r;
    }
};
} // namespace

FastRouter::FastRouter(const BoardData& b, double mm) : board_(b), grid_mm_(mm), grid_nm_(std::llrint(mm*NM)) {
    if (!std::isfinite(mm) || mm <= 0) throw std::invalid_argument("invalid route pitch");
    detail::static_mask(b,grid_nm_,true,x0_,y0_,nx_,ny_,static_blocked_);
}
BranchRouteResult FastRouter::hum_probe(const std::vector<Pose>& q, const std::vector<uint8_t>& placed,
                                         const BranchSpec& br) const {
    cache_pads(board_,q,placed,scratch.pads);
    Search s{board_,q,placed,{nx_,ny_,x0_,y0_,grid_nm_,grid_mm_,static_blocked_}};
    return s.route(br,7.,true);
}
BranchRouteResult FastRouter::route_branch(const std::vector<Pose>& q, const std::vector<uint8_t>& placed,
                                            const BranchSpec& br, double margin) const {
    cache_pads(board_,q,placed,scratch.pads);
    Search s{board_,q,placed,{nx_,ny_,x0_,y0_,grid_nm_,grid_mm_,static_blocked_}};
    return s.route(br,margin);
}

NegotiatedSummary FastRouter::negotiate_branches(const std::vector<Pose>& q, const std::vector<uint8_t>& placed,
                                                  const std::vector<BranchSpec>& branches, int max_iters,
                                                  double margin) const {
    const auto start = std::chrono::steady_clock::now();
    NegotiatedSummary best;
    if (branches.empty()) return best;
    cache_pads(board_,q,placed,scratch.pads);
    Search search{board_,q,placed,{nx_,ny_,x0_,y0_,grid_nm_,grid_mm_,static_blocked_}};
    // Reserve each cell at most once per net, even at a common trunk or via.
    struct NetRoutes { int net; std::vector<size_t> indices; std::vector<int> cells; };
    std::vector<NetRoutes> groups;
    for (size_t i = 0; i < branches.size(); ++i) {
        int net = branches[i].net_id;
        auto it = std::find_if(groups.begin(),groups.end(),[&](const auto& g){return net >= 0 && g.net == net;});
        if (it == groups.end()) groups.push_back({net,{i},{}});
        else it->indices.push_back(i);
    }
    const size_t ncells = size_t(2)*nx_*ny_;
    scratch.usage.assign(ncells, 0);
    scratch.history.assign(ncells, 0.0f);
    Congestion cost{scratch.usage, scratch.history, 0.0};
    std::vector<Result> results(branches.size());
    std::vector<int> path;
    auto rank = [](const NegotiatedSummary& r) {
        return std::tuple{r.unroutable_count,r.overlap_cells,r.worst_detour_ratio,r.mean_detour_ratio,r.total_vias};
    };
    for (int pass = 0; pass < std::max(1,max_iters); ++pass) {
        // Pass zero is the independent shortest-path baseline. Subsequent passes
        // rip up an entire conflicting net before charging for foreign usage.
        cost.present = 4.*pass;
        for (size_t j = 0; j < groups.size(); ++j) {
            auto& g = groups[pass%2 ? groups.size()-1-j : j];
            if (pass && std::none_of(g.cells.begin(),g.cells.end(),[&](int k){return cost.usage[k] > 1;})) continue;
            for (int k : g.cells) --cost.usage[k];
            g.cells.clear();
            for (size_t i : g.indices) {
                results[i] = search.route(branches[i],margin,false,pass ? &cost : nullptr,&path);
                g.cells.insert(g.cells.end(),path.begin(),path.end());
            }
            if (g.indices.size() > 1) {
                std::sort(g.cells.begin(),g.cells.end());
                g.cells.erase(std::unique(g.cells.begin(),g.cells.end()),g.cells.end());
            }
            for (int k : g.cells) ++cost.usage[k];
        }
        NegotiatedSummary now;
        double sum = 0;
        for (const auto& r : results) {
            if (!r.found) { ++now.unroutable_count; continue; }
            now.total_vias += r.via_count;
            now.worst_detour_ratio = std::max(now.worst_detour_ratio,r.detour_ratio);
            sum += r.detour_ratio;
        }
        const size_t found = results.size()-now.unroutable_count;
        if (found) now.mean_detour_ratio = sum/found;
        for (size_t k = 0; k < cost.usage.size(); ++k) if (cost.usage[k] > 1) {
            ++now.overlap_cells;
            cost.history[k] += 2.f*(cost.usage[k]-1);
        }
        if (!pass || rank(now) < rank(best)) {
            best = now;
            best.results = results;
        }
        if (!now.overlap_cells) break;
    }
    best.runtime_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return best;
}
} // namespace slime
