#include "slime_proto.h"
#include "slime_types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slime {
namespace {
using Ring = std::vector<Pt>;
using Wide = __int128_t;
using UWide = unsigned __int128;

bool equal(Pt a, Pt b) { return a.x == b.x && a.y == b.y; }
Pt diff(Pt a, Pt b) { return {a.x - b.x, a.y - b.y}; }
Wide cross(Pt a, Pt b) { return Wide(a.x)*b.y - Wide(a.y)*b.x; }
Wide dot(Pt a, Pt b) { return Wide(a.x)*b.x + Wide(a.y)*b.y; }
Wide orient(Pt a, Pt b, Pt c) { return cross(diff(b,a), diff(c,a)); }
int sign(Wide a) { return (a > 0) - (a < 0); }
UWide magnitude(Wide a) { return a < 0 ? UWide(-(a + 1)) + 1 : UWide(a); }
Box bounds(Pt a, Pt b) {
    return {std::min(a.x,b.x), std::min(a.y,b.y), std::max(a.x,b.x), std::max(a.y,b.y)};
}
bool apart(Box a, Box b, int64_t gap = 0) {
    return Wide(a.x1) + gap < b.x0 || Wide(b.x1) + gap < a.x0 ||
           Wide(a.y1) + gap < b.y0 || Wide(b.y1) + gap < a.y0;
}
bool contains(Box a, Box b) {
    return a.x0 <= b.x0 && a.y0 <= b.y0 && b.x1 <= a.x1 && b.y1 <= a.y1;
}
bool rectangle(const Poly& p) {
    const Ring& r = p.outer;
    if (!p.holes.empty() || !(r.size() == 4 || (r.size() == 5 && equal(r.front(),r.back())))) return false;
    for (int i = 0; i < 4; ++i) {
        Pt a = r[i], b = r[(i+1)%4];
        if (a.x != b.x && a.y != b.y) return false;
    }
    return true;
}

template<class F> bool any_edge(const Ring& r, F f) {
    if (r.empty()) return false;
    Pt a = r.back();
    for (Pt b : r) {
        if (!equal(a,b) && f(a,b)) return true;
        a = b;
    }
    return false;
}
template<class F> bool any_edge(const Poly& p, F f) {
    if (any_edge(p.outer, f)) return true;
    for (const auto& h : p.holes) if (any_edge(h, f)) return true;
    return false;
}
Wide area2(const Ring& r) {
    Wide sum = 0;
    any_edge(r, [&](Pt a, Pt b) { sum += cross(a,b); return false; });
    return sum;
}

struct Transform {
    int64_t x0, y0, x1, y1;
    double angle, c = 0, s = 0;
    Transform(int64_t x, int64_t y, double a, int64_t tx, int64_t ty, double ta)
        : x0(x), y0(y), x1(tx), y1(ty), angle(norm_angle(a-ta)) {
        if (angle != 0 && angle != 90 && angle != 180 && angle != 270) {
            const double rad = angle * (PI / 180.0);
            c = std::cos(rad);
            s = std::sin(rad);
        }
    }
    Pt operator()(Pt p) const {
        const int64_t dx = p.x-x0, dy = p.y-y0;
        if (angle == 0) return {x1+dx,y1+dy};
        if (angle == 90) return {x1-dy,y1+dx};
        if (angle == 180) return {x1-dx,y1-dy};
        if (angle == 270) return {x1+dy,y1-dx};
        // Match Python's separate multiplications (no fused multiply-add) and ties to even.
        const volatile double cx = c*dx, sx = s*dx, cy = c*dy, sy = s*dy;
        return {x1+std::llrint(cx-sy), y1+std::llrint(sx+cy)};
    }
};

// Ring location: 0 outside, 1 inside, 2 boundary. Half-open y intervals count vertices once.
int locate(const Ring& r, Pt p) {
    bool in = false;
    if (any_edge(r, [&](Pt a, Pt b) {
        if (p.y < std::min(a.y,b.y) || p.y > std::max(a.y,b.y)) return false;
        const Wide side = orient(a,b,p);
        if (!side && p.x >= std::min(a.x,b.x) && p.x <= std::max(a.x,b.x)) return true;
        if ((a.y > p.y) != (b.y > p.y) && (side > 0) == (b.y > a.y)) in = !in;
        return false;
    })) return 2;
    return in;
}

double box_distance2(Box a, Box b) {
    double dx = std::max<int64_t>({0,a.x0-b.x1,b.x0-a.x1});
    double dy = std::max<int64_t>({0,a.y0-b.y1,b.y0-a.y1});
    return dx*dx + dy*dy;
}
double point_edge2(Pt p, Pt a, Pt b) {
    Pt d = diff(b,a), u = diff(p,a);
    const Wide proj = dot(u,d), len = dot(d,d);
    if (proj <= 0) return double(dot(u,u));
    if (proj >= len) { u = diff(p,b); return double(dot(u,u)); }
    const double det = double(cross(d,u));
    return det*det/double(len);
}
bool intersects(Pt a, Pt b, Pt c, Pt d) {
    return !apart(bounds(a,b),bounds(c,d)) && sign(orient(a,b,c))*sign(orient(a,b,d)) <= 0
        && sign(orient(c,d,a))*sign(orient(c,d,b)) <= 0;
}

// Exact coverage and interior overlap: split each boundary at all intersections.
// On the open subedges the occupancy on either side is constant. This also detects
// fully enclosed voids and seams where two allowed polygons meet or overlap.
struct Fraction { UWide n, d; }; // nonnegative, denominator positive
int compare(Fraction a, Fraction b) {
    UWide l, r;
    if (!__builtin_mul_overflow(a.n,b.d,&l) && !__builtin_mul_overflow(b.n,a.d,&r)) return (l > r) - (l < r);
    // Long segments can overflow even a 128-bit cross product of two fractions.
    int s = 1;
    for (;;) {
        const UWide q = a.n/a.d, t = b.n/b.d;
        if (q != t) return s*((q > t) - (q < t));
        a.n %= a.d;
        b.n %= b.d;
        if (!a.n || !b.n) return s*((a.n > b.n) - (a.n < b.n));
        std::swap(a.n,a.d);
        std::swap(b.n,b.d);
        s = -s;
    }
}
void cut_edge(Pt a, Pt b, Pt c, Pt d, std::vector<Fraction>& cuts) {
    if (apart(bounds(a,b),bounds(c,d))) return;
    const Pt u = diff(b,a), v = diff(d,c);
    Wide den = cross(u,v);
    if (!den) {
        if (orient(a,b,c)) return;
        den = dot(u,u);
        for (Pt p : {c,d}) {
            Wide n = dot(diff(p,a),u);
            if (n > 0 && n < den) cuts.push_back({UWide(n),UWide(den)});
        }
    } else {
        Wide n = cross(diff(c,a),v), m = cross(diff(c,a),u);
        if (den < 0) { den = -den; n = -n; m = -m; }
        if (n > 0 && n < den && m >= 0 && m <= den) cuts.push_back({UWide(n),UWide(den)});
    }
}
// Sign of an affine function at the rational interior sample, without rounding to nm.
int sample_sign(Wide a, Wide b, Fraction t) {
    if (a == 0 || b == 0 || sign(a) == sign(b)) return a ? sign(a) : sign(b);
    const UWide ma = magnitude(a), mb = magnitude(b);
    return sign(b)*compare(t, {ma, ma+mb});
}
// Mask 1/2 = positive/negative cross-product side of directed edge a->b.
int ring_mask(const Ring& r, Pt a, Pt b, Fraction t) {
    bool in = false;
    int boundary = 0;
    const bool pos_area = area2(r) > 0;
    any_edge(r, [&](Pt c, Pt d) {
        const int cy = sample_sign(c.y-a.y,c.y-b.y,t);
        const int dy = sample_sign(d.y-a.y,d.y-b.y,t);
        if (cy && cy == dy) return false;
        int side = sample_sign(orient(c,d,a), orient(c,d,b), t);
        if (!side) {
            const int cx = sample_sign(c.x-a.x,c.x-b.x,t);
            const int dx = sample_sign(d.x-a.x,d.x-b.x,t);
            if (cx*dx <= 0) {
                boundary = pos_area == (dot(diff(b,a),diff(d,c))>0) ? 1 : 2;
                return true;
            }
        }
        if ((cy > 0) != (dy > 0) && (side > 0) == (d.y > c.y)) in = !in;
        return false;
    });
    return boundary ? boundary : (in ? 3 : 0);
}
int mask(const Poly& p, Pt a, Pt b, Fraction t) {
    int m = ring_mask(p.outer,a,b,t);
    for (const auto& h : p.holes) {
        if (!m) break;
        m &= ~ring_mask(h,a,b,t);
    }
    return m;
}
// Find any positive-area cell inside inner and either inside or outside the union.
bool has_region(const Poly& inner, const std::vector<const Poly*>& others, bool inside) {
    std::vector<Fraction> cuts;
    auto inspect = [&](const Poly& src) {
        return any_edge(src, [&](Pt a, Pt b) {
            Box bb = bounds(a,b);
            if (apart(bb,inner.bbox)) return false;
            cuts.clear();
            cuts.push_back({0,1});
            cuts.push_back({1,1});
            auto split = [&](const Poly& p) {
                if (&p == &src || apart(bb,p.bbox)) return;
                any_edge(p, [&](Pt c, Pt d) { cut_edge(a,b,c,d,cuts); return false; });
            };
            split(inner);
            for (const auto* p : others) split(*p);
            if (cuts.size() > 2) std::sort(cuts.begin(), cuts.end(), [](auto x, auto y){return compare(x,y)<0;});
            for (size_t i = 1; i < cuts.size(); ++i) {
                const auto lo = cuts[i-1], hi = cuts[i];
                if (!compare(lo,hi)) continue;
                Fraction t{lo.n+hi.n, lo.d+hi.d}; // mediant strictly between the cuts
                int m = mask(inner,a,b,t);
                if (!m) continue;
                int u = 0;
                for (const auto* p : others) {
                    if (!apart(bb,p->bbox)) u |= mask(*p,a,b,t);
                    if (u == 3) break;
                }
                if (m & (inside ? u : ~u)) return true;
            }
            return false;
        });
    };
    if (inspect(inner)) return true;
    for (const auto* p : others) if (inspect(*p)) return true;
    return false;
}
} // namespace

double norm_angle(double deg) {
    if (deg == 0 || deg == 90 || deg == 180 || deg == 270) return deg;
    double a = std::fmod(deg,360.0);
    if (a < 0) a += 360.0;
    // Python rounds the original binary64 value, not its rounded product by
    // 1e6. Recover the product's low bits at apparent ties before rounding.
    const double scaled = a*1'000'000.0;
    double rounded = std::nearbyint(scaled);
    if (std::abs(scaled-rounded) == .5) {
        const double tail = std::fma(a,1'000'000.0,-scaled);
        if (tail > 0) rounded = std::ceil(scaled);
        if (tail < 0) rounded = std::floor(scaled);
    }
    a = rounded/1'000'000.0;
    return std::abs(a-360.0) < 1e-6 || std::abs(a) < 1e-6 ? 0.0 : a;
}
void compute_poly_meta(Poly& p) {
    p.bbox = {};
    p.area_mm2 = 0;
    if (p.outer.empty()) return;
    Box b = bounds(p.outer.front(),p.outer.front());
    for (Pt q : p.outer) {
        b.x0 = std::min(b.x0,q.x); b.x1 = std::max(b.x1,q.x);
        b.y0 = std::min(b.y0,q.y); b.y1 = std::max(b.y1,q.y);
    }
    p.bbox = b;
    Wide a = magnitude(area2(p.outer));
    for (const auto& h : p.holes) a -= magnitude(area2(h));
    if (a < 0) a = 0;
    p.area_mm2 = double(a)/(2.0*NM*NM);
}
Pt transform_pt(int64_t px, int64_t py, int64_t x0, int64_t y0, double a0,
                int64_t x1, int64_t y1, double a1) {
    return Transform(x0,y0,a0,x1,y1,a1)({px,py});
}
Poly transform_poly(const Poly& src, int64_t x0, int64_t y0, double a0,
                    int64_t x1, int64_t y1, double a1) {
    const Transform tr(x0,y0,a0,x1,y1,a1);
    Poly p = src;
    for (auto& v : p.outer) v = tr(v);
    for (auto& h : p.holes) for (auto& v : h) v = tr(v);
    compute_poly_meta(p);
    return p;
}
Poly part_court_at(const PartSpec& p, const Pose& q) {
    return transform_poly(p.court0,p.x0_nm,p.y0_nm,p.ang0_deg,q.x_nm,q.y_nm,q.ang_deg);
}
Poly part_fab_at(const PartSpec& p, const Pose& q) {
    if (!p.has_fab) return {};
    return transform_poly(p.fab0,p.x0_nm,p.y0_nm,p.ang0_deg,q.x_nm,q.y_nm,q.ang_deg);
}
Pt part_pad_xy_at(const PartSpec& p, const PadSpec& pad, const Pose& q) {
    return transform_pt(pad.x0_nm,pad.y0_nm,p.x0_nm,p.y0_nm,p.ang0_deg,q.x_nm,q.y_nm,q.ang_deg);
}
Poly part_pad_poly_at(const PartSpec& p, const PadSpec& pad, const Pose& q) {
    return transform_poly(pad.poly0,p.x0_nm,p.y0_nm,p.ang0_deg,q.x_nm,q.y_nm,q.ang_deg);
}
bool point_in_poly(const Poly& p, int64_t x, int64_t y) {
    if (!contains(p.bbox,{x,y,x,y}) || !locate(p.outer,{x,y})) return false;
    for (const auto& h : p.holes) if (locate(h,{x,y}) == 1) return false;
    return true;
}
bool poly_covers_poly(const std::vector<Poly>& containers, const Poly& inner) {
    if (inner.outer.size() < 3) return false;
    std::vector<const Poly*> candidates;
    for (const auto& p : containers) {
        if (p.outer.empty() || apart(p.bbox,inner.bbox)) continue;
        if (contains(p.bbox,inner.bbox) && rectangle(p)) return true;
        candidates.push_back(&p);
    }
    if (candidates.empty()) return false;
    if (candidates.size() == 1) {
        const Poly& p = *candidates.front();
        if (!contains(p.bbox,inner.bbox) || !point_in_poly(p,inner.outer[0].x,inner.outer[0].y)) return false;
        if (!any_edge(p,[&](Pt a, Pt b){return !apart(bounds(a,b),inner.bbox);})) return true;
    }
    return !has_region(inner,candidates,false);
}
bool polys_intersect_interior(const Poly& a, const Poly& b) {
    const Box x = a.bbox, y = b.bbox;
    if (x.x1 <= y.x0 || y.x1 <= x.x0 || x.y1 <= y.y0 || y.y1 <= x.y0) return false;
    if (rectangle(a) && rectangle(b)) return true;
    return has_region(a,{&b},true);
}
double poly_distance_nm(const Poly& a, const Poly& b) {
    if (a.outer.empty() || b.outer.empty()) return std::numeric_limits<double>::infinity();
    double lower = box_distance2(a.bbox,b.bbox);
    if (rectangle(a) && rectangle(b)) return std::sqrt(lower);
    if (!lower && (point_in_poly(a,b.outer[0].x,b.outer[0].y) || point_in_poly(b,a.outer[0].x,a.outer[0].y))) return 0;
    double best = std::numeric_limits<double>::infinity();
    any_edge(a,[&](Pt u, Pt v) {
        if (box_distance2(bounds(u,v),b.bbox) >= best) return false;
        return any_edge(b,[&](Pt s, Pt t) {
            if (box_distance2(bounds(u,v),bounds(s,t)) >= best) return false;
            if (intersects(u,v,s,t)) best = 0;
            else best = std::min({best, point_edge2(u,s,t),point_edge2(v,s,t),point_edge2(s,u,v),point_edge2(t,u,v)});
            return best <= lower;
        });
    });
    return std::sqrt(best);
}

namespace {
int64_t floor_div(int64_t a, int64_t b) { return a/b - (a%b < 0); }
int64_t ceil_div(int64_t a, int64_t b) { return a/b + (a%b > 0); }
int clip(int64_t i, int n) { return int(std::clamp<int64_t>(i,0,n)); }

// Scan-convert all contours with even/odd fill. Only an edge's local band needs
// distance tests. Negative padding erodes the outline; positive padding grows it.
void raster(std::vector<uint8_t>& grid, int nx, int ny, int64_t x0, int64_t y0,
            int64_t step, const Poly& p, int64_t pad, bool inclusive = false) {
    if (p.outer.empty()) return;
    const int ymin = clip(ceil_div(p.bbox.y0-y0,step),ny);
    const int ymax = clip(ceil_div(p.bbox.y1-y0,step),ny);
    std::vector<int> xs;
    for (int j = ymin; j < ymax; ++j) {
        int64_t y = y0+j*step;
        xs.clear();
        any_edge(p,[&](Pt a, Pt b) {
            if ((a.y > y) != (b.y > y)) {
                const Wide d = b.y-a.y;
                const Wide n = Wide(a.x-x0)*d + Wide(y-a.y)*(b.x-a.x);
                const Wide den = d*step;
                xs.push_back(clip(int64_t(n/den + (n%den && (n>0)==(den>0))),nx));
            }
            return false;
        });
        std::sort(xs.begin(),xs.end());
        for (size_t k = 1; k < xs.size(); k += 2)
            std::fill(grid.begin()+j*nx+xs[k-1],grid.begin()+j*nx+xs[k],1);
    }
    const uint64_t r_u = pad < 0 ? uint64_t(-(pad + 1)) + 1u : uint64_t(pad);
    const Wide r = Wide(r_u);
    const double rr = double(r_u)*double(r_u);
    auto floor_div_w = [](Wide a, int64_t b) -> int64_t {
        return int64_t(a/b - (a%b < 0));
    };
    auto ceil_div_w = [](Wide a, int64_t b) -> int64_t {
        return int64_t(a/b + (a%b > 0));
    };
    any_edge(p,[&](Pt a, Pt b) {
        const Box bb = bounds(a,b);
        const int l = clip(ceil_div_w(Wide(bb.x0)-r-x0,step),nx), h = clip(floor_div_w(Wide(bb.x1)+r-x0,step)+1,nx);
        const int t = clip(ceil_div_w(Wide(bb.y0)-r-y0,step),ny), bot = clip(floor_div_w(Wide(bb.y1)+r-y0,step)+1,ny);
        for (int j = t; j < bot; ++j) for (int i = l; i < h; ++i) {
            auto& cell = grid[j*nx+i];
            if (cell == (pad >= 0)) continue;
            const double d = point_edge2({x0+i*step,y0+j*step},a,b);
            if (d < rr || ((pad < 0 || inclusive) && d == rr)) cell = pad >= 0;
        }
        return false;
    });
}
void cache_static(const BoardData& b, StaticEnv& e) {
    auto obstacle = [&](const Poly& p, int64_t gap) {
        e.obs_polys.push_back(p);
        e.obs_gaps.push_back(gap);
        e.max_obs_gap = std::max(e.max_obs_gap,gap);
    };
    for (const auto& ob : b.obstacles) obstacle(ob.poly,ob.gap_nm);
    for (const auto& p : b.parts) if (p.fixed) {
        obstacle(p.court0,b.gap_nm);
        for (const auto& pad : p.pads) if (!pad.poly0.outer.empty()) e.fixed_pads.emplace_back(pad.net_id,pad.poly0);
    }
}
} // namespace

namespace detail {
// Private to slime_geom/slime_router. Placement samples cell centers; routing samples grid nodes.
void static_mask(const BoardData& b, int64_t step, bool routing, int64_t& x0, int64_t& y0,
                 int& nx, int& ny, std::vector<uint8_t>& grid) {
    if (step <= 0) throw std::invalid_argument("invalid grid step");
    const auto& outlines = routing || b.allowed_polys.empty() ? b.edge_polys : b.allowed_polys;
    if (outlines.empty()) throw std::invalid_argument("missing board outline");
    Box bb = outlines.front().bbox;
    for (const auto& p : outlines) {
        bb.x0 = std::min(bb.x0,p.bbox.x0); bb.x1 = std::max(bb.x1,p.bbox.x1);
        bb.y0 = std::min(bb.y0,p.bbox.y0); bb.y1 = std::max(bb.y1,p.bbox.y1);
    }
    x0 = floor_div(bb.x0,step)*step;
    y0 = floor_div(bb.y0,step)*step;
    const Wide dx_w = Wide(bb.x1) - x0;
    const Wide dy_w = Wide(bb.y1) - y0;
    const Wide width = dx_w/step + (dx_w%step > 0) + (routing ? 1 : 2);
    const Wide height = dy_w/step + (dy_w%step > 0) + (routing ? 1 : 2);
    if (width < 1 || height < 1 || (width+1)*(height+1) > std::numeric_limits<int>::max()/2)
        throw std::length_error("grid too large");
    nx = int(width); ny = int(height);
    grid.assign(size_t(nx)*ny,1);
    const int64_t sx = x0+(routing ? 0 : step/2), sy = y0+(routing ? 0 : step/2);
    std::vector<uint8_t> inside(size_t(nx)*ny);
    for (const auto& p : outlines) {
        std::fill(inside.begin(),inside.end(),0);
        raster(inside,nx,ny,sx,sy,step,p,routing ? -300000 : -10000);
        for (size_t i = 0; i < size_t(nx)*ny; ++i) grid[i] &= !inside[i];
    }
    for (const auto& o : b.obstacles) {
        if (routing && o.kind != "drill" && o.kind != "rule" && o.kind != "service" &&
            o.kind != "antenna" && o.kind != "cord" && o.kind != "cut" && o.kind != "flange") continue;
        if (o.gap_nm < 0 || o.gap_nm > proto::kMaxGapNm)
            throw std::invalid_argument("invalid obstacle gap_nm");
        raster(grid,nx,ny,sx,sy,step,o.poly,routing ? std::max<int64_t>(o.gap_nm,200000) : o.gap_nm+10000);
    }
    if (!routing) for (const auto& p : b.parts) if (p.fixed) {
        if (b.gap_nm < 0 || b.gap_nm > proto::kMaxGapNm)
            throw std::invalid_argument("invalid gap_nm");
        raster(grid,nx,ny,sx,sy,step,p.court0,b.gap_nm+10000);
    }
}
} // namespace detail

StaticEnv build_static_env(const BoardData& b, int64_t step) {
    StaticEnv e;
    e.sat_step = step;
    cache_static(b,e);
    detail::static_mask(b,step,false,e.sat_x0,e.sat_y0,e.sat_nx,e.sat_ny,e.static_grid);
    return e;
}
void build_integral_image(const uint8_t* grid, int nx, int ny, std::vector<int32_t>& I) {
    if (nx < 0 || ny < 0) throw std::invalid_argument("negative SAT dimensions");
    const size_t stride = size_t(nx)+1;
    const size_t rows = size_t(ny)+1;
    if (rows > std::numeric_limits<size_t>::max() / stride)
        throw std::length_error("SAT dimensions overflow");
    I.resize(stride*rows);
    std::fill_n(I.data(),stride,0);
    for (int y = 0; y < ny; ++y) {
        int sum = 0;
        auto* top = I.data()+y*stride;
        auto* row = top+stride;
        row[0] = 0;
        for (int x = 0; x < nx; ++x) {
            sum += *grid++;
            row[x+1] = top[x+1]+sum;
        }
    }
}
void query_free_sat(const std::vector<int32_t>& I, int nx, int ny, int64_t x0, int64_t y0,
                    int64_t step, int64_t w_nm, int64_t h_nm, std::vector<Pt>& out) {
    out.clear();
    if (step <= 0 || nx <= 0 || ny <= 0 || I.size() < (size_t(nx)+1)*(ny+1)) return;
    const auto w = std::max<int64_t>(1,ceil_div(w_nm,step));
    const auto h = std::max<int64_t>(1,ceil_div(h_nm,step));
    if (w > nx || h > ny) return;
    for (int y = 0; y <= ny-h; ++y) {
        const int32_t* top = I.data()+y*(nx+1);
        const int32_t* bot = top+h*(nx+1);
        for (int x = 0; x <= nx-w; ++x)
            if (bot[x+w]-bot[x] == top[x+w]-top[x]) out.push_back({x0+x*step,y0+y*step});
    }
}
void stamp_poly_grid(std::vector<uint8_t>& grid, int nx, int ny, int64_t x0, int64_t y0,
                     int64_t step, const Poly& p, int64_t pad, bool axis_aligned) {
    if (p.outer.empty() || nx <= 0 || ny <= 0 || step <= 0 || grid.size() < size_t(nx)*ny) return;
    if (!axis_aligned) {
        raster(grid,nx,ny,x0+step/2,y0+step/2,step,p,std::max<int64_t>(pad,0),true);
        return;
    }
    const Box b = p.bbox;
    const int x = clip(floor_div(b.x0-pad-x0,step),nx), x1 = clip(ceil_div(b.x1+pad-x0,step),nx);
    const int y = clip(floor_div(b.y0-pad-y0,step),ny), y1 = clip(ceil_div(b.y1+pad-y0,step),ny);
    if (x < x1) for (int j = y; j < y1; ++j) std::fill(grid.begin()+j*nx+x,grid.begin()+j*nx+x1,1);
}

namespace {
using Pads = std::vector<std::pair<int,Poly>>;
struct Candidate {
    int id;
    Pose pose;
    Poly court;
    Pads pads;
};

// The Python audit allows one nanometer of tolerance. A zero-clearance obstacle
// is special: boundary contact is legal, positive-area overlap is not.
bool too_close(const Poly& a, const Poly& b, int64_t gap) {
    if (gap <= 1 || apart(a.bbox,b.bbox,gap)) return false;
    return poly_distance_nm(a,b) < gap-1;
}
bool bad_copper(const Pads& a, const Pads& b, int64_t gap) {
    for (const auto& [net,p] : a) for (const auto& [other,q] : b) {
        if (net >= 0 && net == other) continue;
        if (too_close(p,q,gap)) return true;
    }
    return false;
}
bool moved(const PartSpec& p, const Pose& q) {
    return p.x0_nm != q.x_nm || p.y0_nm != q.y_nm || norm_angle(p.ang0_deg) != norm_angle(q.ang_deg);
}

// One overlay for both the incremental check and the full audit. Group members
// replace (rather than collide with) their old poses, but must clear each other.
std::string validate(const BoardData& b, const StaticEnv& env, const std::vector<uint8_t>& placed,
                     const std::vector<Poly>& courts, const std::vector<Pads>& pads,
                     const std::vector<Pose>& poses, std::vector<Candidate>& group) {
    const int n = int(b.parts.size());
    if (b.gap_nm < 0 || b.gap_nm > proto::kMaxGapNm ||
        b.copper_gap_nm < 0 || b.copper_gap_nm > proto::kMaxGapNm ||
        b.ink_pad_gap_nm < 0 || b.ink_pad_gap_nm > proto::kMaxGapNm ||
        b.ink_fab_gap_nm < 0 || b.ink_fab_gap_nm > proto::kMaxGapNm)
        return "invalid_gap";
    for (const auto& ob : b.obstacles)
        if (ob.gap_nm < 0 || ob.gap_nm > proto::kMaxGapNm) return "invalid_gap:obstacle:" + ob.id;
    for (const auto& r : b.moving_rules)
        if (r.gap_nm < 0 || r.gap_nm > proto::kMaxGapNm) return "invalid_gap:rule:" + r.id;
    std::vector<int> index(n,-1);
    const auto& allowed = b.allowed_polys.empty() ? b.edge_polys : b.allowed_polys;
    for (int k = 0; k < int(group.size()); ++k) {
        auto& c = group[k];
        const int id = c.id;
        if (id < 0 || id >= n || index[id] >= 0) return "reference set mismatch";
        index[id] = k;
        const auto& p = b.parts[id];
        if (!std::isfinite(c.pose.ang_deg)) return "invalid_angle:"+p.ref;
        if (c.pose.x_nm < -proto::kMaxCoordNm || c.pose.x_nm > proto::kMaxCoordNm ||
            c.pose.y_nm < -proto::kMaxCoordNm || c.pose.y_nm > proto::kMaxCoordNm)
            return "coord_out_of_range:"+p.ref;
        if (p.fixed) {
            if (moved(p,c.pose)) return "fixed_moved:"+p.ref;
            continue;
        }
        const double ang_norm = norm_angle(c.pose.ang_deg);
        if (!p.can_rotate && ang_norm != norm_angle(p.ang0_deg)) return "forbidden_rotation:"+p.ref;
        if (!p.allowed_angles.empty() &&
            std::none_of(p.allowed_angles.begin(), p.allowed_angles.end(),
                         [&](double a) { return norm_angle(a) == ang_norm; }))
            return "forbidden_angle:"+p.ref;
        c.court = part_court_at(p,c.pose);
        if (!poly_covers_poly(allowed,c.court)) return "outside_allowed:"+p.ref;
        for (size_t i = 0; i < env.obs_polys.size(); ++i) {
            const auto& ob = env.obs_polys[i];
            int64_t gap = env.obs_gaps[i];
            if (apart(c.court.bbox,ob.bbox,gap)) continue;
            if (i < b.obstacles.size()) {
                if (too_close(c.court,ob,gap) || (gap == 0 && polys_intersect_interior(c.court,ob)))
                    return "obstacle:"+p.ref+":"+b.obstacles[i].id;
            } else if (too_close(c.court,ob,gap)) return "court_gap:"+p.ref+":fixed";
        }
        const bool ink = !b.ink_polys.empty() && moved(p,c.pose);
        c.pads.reserve(p.pads.size());
        for (const auto& pad : p.pads) {
            if (pad.poly0.outer.empty()) continue;
            auto& pg = c.pads.emplace_back(pad.net_id,part_pad_poly_at(p,pad,c.pose)).second;
            if (ink) for (const auto& g : b.ink_polys)
                if (too_close(pg,g,b.ink_pad_gap_nm)) return "ink_pad:"+p.ref+"."+pad.num;
        }
        if (bad_copper(c.pads,env.fixed_pads,b.copper_gap_nm)) return "copper_gap:"+p.ref+":fixed";
        if (ink && p.has_fab) {
            auto fab = part_fab_at(p,c.pose);
            for (const auto& g : b.ink_polys) if (too_close(fab,g,b.ink_fab_gap_nm)) return "ink_fab:"+p.ref;
        }
    }
    auto active = [&](int i) {return b.parts[i].fixed || index[i] >= 0 || (size_t(i) < placed.size() && placed[i]);};
    auto court = [&](int i) -> const Poly& {
        if (b.parts[i].fixed) return b.parts[i].court0;
        return index[i] >= 0 ? group[index[i]].court : courts[i];
    };
    for (int i = 0; i < n; ++i) {
        if (!active(i) || b.parts[i].fixed || index[i] >= 0) continue;
        if (size_t(i) >= courts.size() || size_t(i) >= pads.size() || (!b.moving_rules.empty() && size_t(i) >= poses.size()))
            return "missing placed geometry:"+b.parts[i].ref;
    }
    for (const auto& c : group) {
        if (b.parts[c.id].fixed) continue;
        for (int i = 0; i < n; ++i) {
            if (!active(i) || b.parts[i].fixed || index[i] >= index[c.id]) continue;
            if (too_close(c.court,court(i),b.gap_nm)) return "court_gap:"+b.parts[c.id].ref+":"+b.parts[i].ref;
            const auto& other = index[i] >= 0 ? group[index[i]].pads : pads[i];
            if (bad_copper(c.pads,other,b.copper_gap_nm)) return "copper_gap:"+b.parts[c.id].ref+":"+b.parts[i].ref;
        }
    }
    for (const auto& r : b.moving_rules) {
        const auto& owners = r.owner_part_ids;
        if (owners.empty()) return "moving_rule_shear:"+r.id;
        bool have = false;
        int first_owner = -1;
        Pose delta;
        for (int i : owners) {
            if (i < 0 || i >= n) return "invalid_rule_owner:"+r.id;
            if (!active(i)) continue;
            const auto& p = b.parts[i];
            Pose d;
            if (!p.fixed) {
                const Pose& q = index[i] >= 0 ? group[index[i]].pose : poses[i];
                d = {q.x_nm-p.x0_nm,q.y_nm-p.y0_nm,norm_angle(q.ang_deg-p.ang0_deg)};
            }
            if (have && (d.x_nm != delta.x_nm || d.y_nm != delta.y_nm || d.ang_deg != delta.ang_deg))
                return "moving_rule_shear:"+r.id;
            if (!have) first_owner = i;
            delta = d;
            have = true;
        }
        if (!have) continue;
        if (r.keep_angle_fixed && delta.ang_deg != 0) return "moving_rule_rotated:"+r.id;
        Poly mp;
        if (r.keep_angle_fixed || delta.ang_deg == 0.0) {
            mp = transform_poly(r.poly0,0,0,0,delta.x_nm,delta.y_nm,0);
        } else {
            const auto& p0 = b.parts[first_owner];
            const Pose q0 = p0.fixed ? Pose{p0.x0_nm, p0.y0_nm, p0.ang0_deg}
                                     : (index[first_owner] >= 0 ? group[index[first_owner]].pose : poses[first_owner]);
            mp = transform_poly(r.poly0,p0.x0_nm,p0.y0_nm,p0.ang0_deg,q0.x_nm,q0.y_nm,q0.ang_deg);
        }
        if (!poly_covers_poly(b.edge_polys,mp)) return "moving_rule_outside_edge:"+r.id;
        for (const auto& ob : b.obstacles) {
            if (ob.kind != "drill" && ob.kind != "rule" && ob.kind != "service") continue;
            if (too_close(mp,ob.poly,r.gap_nm)) return "moving_rule_obstacle:"+r.id+":"+ob.id;
        }
        for (int i = 0; i < n; ++i) {
            if (!active(i) || std::find(owners.begin(),owners.end(),i) != owners.end()) continue;
            // SL01 does not serialize per-part face; opposite-face virtual anchors use OPP_ + empty court.
            if (b.parts[i].ref.starts_with("OPP_") || court(i).outer.empty()) continue;
            if (too_close(mp,court(i),r.gap_nm)) return "moving_rule_court:"+r.id+":"+b.parts[i].ref;
        }
    }
    return {};
}
} // namespace

bool check_part_legal_exact(const BoardData& b, const StaticEnv& e, const std::vector<uint8_t>& placed,
                            const std::vector<Poly>& courts, const std::vector<Pads>& pads,
                            const std::vector<Pose>& poses, int id, const Pose& pose,
                            const std::vector<std::pair<int,Pose>>& extra) {
    std::vector<Candidate> group;
    group.reserve(extra.size()+1);
    group.push_back({id,pose,{},{}});
    for (const auto& [i,q] : extra) group.push_back({i,q,{},{}});
    return validate(b,e,placed,courts,pads,poses,group).empty();
}
std::string verify_hard_geometry_cpp(const BoardData& b, const std::vector<Pose>& poses) {
    if (poses.size() != b.parts.size()) return "reference set mismatch";
    std::vector<Candidate> group;
    group.reserve(poses.size());
    for (int i = 0; i < int(poses.size()); ++i) group.push_back({i,poses[i],{},{}});
    StaticEnv e;
    cache_static(b,e);
    return validate(b,e,{},{},{},poses,group);
}
} // namespace slime
