#include "slime_proto.h"
#include "slime_types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace slime {
namespace {
using Pin = std::pair<int,int>;
using Vec = std::vector<double>;
constexpr double mm = 1.0 / NM;

template<class T>
bool valid(const std::vector<T>& v, int i) {
    return i >= 0 && static_cast<size_t>(i) < v.size();
}

bool valid_pin(const BoardData& b, Pin pin) {
    return valid(b.parts,pin.first) && valid(b.parts[pin.first].pads,pin.second);
}

bool opposite(const PartSpec& p) { return p.ref.starts_with("OPP_"); }
bool anchor(const PartSpec& p) { return p.fixed || opposite(p); }

bool local_net(const NetSpec& net) {
    return net.pins.size() >= 2 && net.pins.size() <= 20 && net.weight > 0 &&
           !is_ground_net(net.name);
}

// Use the nearest native courtyard edge, not the footprint origin (often pin 1).
int edge_of(const PartSpec& p, const PadSpec& pad) {
    const Box& b = p.court0.bbox;
    const double x = pad.x0_nm, y = pad.y0_nm;
    const double d[] = {y-b.y0, b.y1-y, b.x1-x, x-b.x0};
    return std::min_element(d,d+4) - d;
}

std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

// Extract exact leading alphabetic reference prefix (e.g. "OPP_LDO1" -> "LDO", "HP1" -> "HP").
std::string ref_prefix(std::string_view ref) {
    if (ref.starts_with("OPP_")) ref.remove_prefix(4);
    std::string out;
    for (char c : ref) {
        if (!std::isalpha(static_cast<unsigned char>(c))) break;
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    return out;
}

bool ic(const PartSpec& p) {
    const auto pref = ref_prefix(p.ref);
    return pref == "U" || pref == "IC" || pref == "VR" || pref == "PMIC" ||
           pref == "MCU" || pref == "MPU" || pref == "REG" || pref == "LDO" ||
           pref == "AMP" || pref == "DAC" || pref == "ADC" ||
           p.role == "ic" || p.role == "pmic" || p.role == "mcu" || p.role == "regulator";
}

bool port(const PartSpec& p) {
    const auto pref = ref_prefix(p.ref);
    return pref == "J" || pref == "CN" || pref == "CON" || pref == "CONN" ||
           pref == "USB" || p.role == "conn" || p.role == "connector" ||
           (anchor(p) && p.pads.size() >= 2);
}

// Match pin tokens in hierarchical names and Net-(U1-SW1), not SWDIO, PHONE, etc.
bool hot_loop(std::string_view name) {
    if (const auto slash = name.rfind('/'); slash != name.npos) name.remove_prefix(slash + 1);
    while (!name.empty()) {
        auto i = name.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        if (i == name.npos) break;
        name.remove_prefix(i);
        auto word = name.substr(0,name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
        for (auto token : {"SW","SWA","SWB","LX","LXA","LXB","BST","BOOT","BOOTSTRAP","PH","PHASE",
                           "RF","RFIN","RFOUT","ANT","ANTENNA"})
            if (word == token) return true;
        name.remove_prefix(word.size());
    }
    return false;
}

// One representative pad per part for the net's star; use exact pad indices, not numbers.
std::vector<Pin> endpoints(const BoardData& b, const NetSpec& net) {
    std::vector<Pin> pins;
    pins.reserve(net.pins.size());
    for (auto pin : net.pins) {
        if (valid_pin(b,pin) && std::none_of(pins.begin(),pins.end(),
                [pin](Pin x){ return x.first == pin.first; })) pins.push_back(pin);
    }
    return pins;
}
} // namespace

AutoConditioning auto_condition_board(const BoardData& board, const SolverConfig& cfg) {
    AutoConditioning result;
    const auto& parts = board.parts;
    const int n = parts.size();
    const auto& outline = board.edge_polys.empty() ? board.allowed_polys : board.edge_polys;
    if (!outline.empty()) {
        Box b = outline.front().bbox;
        for (const auto& p : outline) {
            b.x0 = std::min(b.x0,p.bbox.x0); b.x1 = std::max(b.x1,p.bbox.x1);
            b.y0 = std::min(b.y0,p.bbox.y0); b.y1 = std::max(b.y1,p.bbox.y1);
        }
        const double diag = std::hypot(double(b.x1)-b.x0,double(b.y1)-b.y0)*mm;
        if (diag > 0) result.scale_diag_mm = diag;
    }
    result.pin_edge_demand.resize(n);
    for (int i=0; i<n; ++i)
        for (const auto& pad : parts[i].pads)
            if (!is_ground_net(pad.net_name) && (pad.net_id >= 0 || !pad.net_name.empty()))
                ++result.pin_edge_demand[i][edge_of(parts[i],pad)];

    // Union overlapping groups transitively. Fixed parts cannot even act as a link.
    std::vector<int> parent(n);
    std::iota(parent.begin(),parent.end(),0);
    auto root = [&](int i) {
        while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    };
    for (const auto& group : cfg.explicit_couples) {
        int first = -1;
        for (int i : group) if (valid(parts,i) && !anchor(parts[i])) {
            if (first < 0) first = i;
            else parent[root(i)] = root(first);
        }
    }
    struct Candidate { int priority; BranchSpec branch; };
    std::vector<Candidate> candidates;
    result.branches = board.explicit_branches;
    for (const auto& net : board.nets) {
        if (!local_net(net)) continue;
        // Also accept hand-built boards with only NetSpec connectivity.
        for (auto pin : net.pins) if (valid_pin(board,pin)) {
            const auto& p = parts[pin.first];
            const auto& pad = p.pads[pin.second];
            if (pad.net_id<0 && pad.net_name.empty()) ++result.pin_edge_demand[pin.first][edge_of(p,pad)];
        }
        auto pins = endpoints(board,net);
        if (pins.size() < 2) continue;
        const auto name = upper(net.name);
        const bool hot = hot_loop(name);
        auto source = std::find_if(pins.begin(),pins.end(),[&](Pin p){return ic(parts[p.first]);});
        if (source != pins.end()) std::iter_swap(source,pins.begin());
        const auto [a,pa] = pins[0];
        // A pi matching network may continue through a second named RF net
        // without the IC on it. An anchor on that net is never a union vertex.
        if (hot || (net.tier==1 && net.pins.size()<=3)) {
            int leader = ic(parts[a]) && !anchor(parts[a]) ? a : -1;
            for (Pin pin : pins) {
                const int i = pin.first;
                const auto& p = parts[i];
                if (anchor(p) || ic(p) || port(p)) continue;
                const auto pref = ref_prefix(p.ref);
                const bool boot_cap = (pref == "C" || pref == "CBOOT") &&
                    (upper(p.role).find("BOOT") != std::string::npos || upper(p.ref).starts_with("CBOOT"));
                const bool loop_device = pref == "L" || pref == "D" || pref == "FB" || boot_cap;
                if (!loop_device && !(hot && (p.is_two_pin || p.pads.size()==2))) continue;
                if (leader>=0) parent[root(i)] = root(leader);
                else if (hot) leader = i;
            }
        }
        if (!board.explicit_branches.empty()) continue;
        const bool diff = name.ends_with("_P") || name.ends_with("_N") ||
                          name.ends_with('+') || name.ends_with('-');
        for (size_t j=1; j<pins.size(); ++j) {
            const auto [b,pb] = pins[j];
            const auto& p = parts[b];
            const bool bus = ic(parts[a]) && (ic(p) || port(p));
            const int rank = net.tier==1 || hot ? 4 : diff ? 3 :
                             net.tier==2 && net.weight>1 ? 2 : bus ? 1 : 0;
            if (!rank) continue;
            std::string id = "auto:"+std::to_string(net.id)+":"+std::to_string(a)+":"+std::to_string(b);
            candidates.push_back({rank,{std::move(id),net.id,net.name,a,pa,b,pb,
                                         net.width_mm,net.weight,false}});
        }
    }
    std::vector<std::vector<int>> groups(n);
    for (int i=0; i<n; ++i) groups[root(i)].push_back(i);
    for (auto& g : groups) if (g.size()>1) result.rigid_couples.push_back(std::move(g));
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){
        if (a.priority!=b.priority) return a.priority>b.priority;
        return a.branch.weight>b.branch.weight;
    });
    for (auto& c : candidates) {
        if (result.branches.size()>=32) break;
        result.branches.push_back(std::move(c.branch));
    }
    return result;
}

namespace {
using Matrix = std::vector<Vec>;

// Dense augmented [A | B], partial pivoting, all RHS solved in one factorization.
// The diffusion has row sum < 1 off-diagonal, and the other systems are regularized.
void solve(Matrix& a) {
    const int n = a.size();
    if (!n) return;
    const int cols = a.front().size();
    for (int k=0; k<n; ++k) {
        int pivot = k;
        for (int i=k+1; i<n; ++i)
            if (std::abs(a[i][k]) > std::abs(a[pivot][k])) pivot = i;
        if (pivot!=k) a[k].swap(a[pivot]);
        const auto& row = a[k];
        if (std::abs(row[k]) == 0.0) continue;
        for (int i=k+1; i<n; ++i) {
            auto& dst = a[i];
            if (dst[k]==0) continue;
            const double factor = dst[k]/row[k];
            for (int j=k+1; j<cols; ++j) dst[j] -= factor*row[j];
        }
    }
    for (int i=n-1; i>=0; --i) {
        auto& dst = a[i];
        if (std::abs(dst[i]) == 0.0) {
            for (int j=n; j<cols; ++j) dst[j] = 0.0;
            continue;
        }
        for (int k=i+1; k<n; ++k) {
            const double v = dst[k];
            if (v!=0) for (int j=n; j<cols; ++j) dst[j] -= v*a[k][j];
        }
        for (int j=n; j<cols; ++j) dst[j] /= dst[i];
    }
}

// Component adjacency and onion adjacency share the same deduplication rule.
std::vector<int> vertices(const BoardData& board, const NetSpec& net, const std::vector<int>* owners = nullptr) {
    std::vector<int> ids;
    ids.reserve(net.pins.size());
    for (auto pin : net.pins) {
        int i = pin.first;
        if (owners) i = valid(*owners,i) ? (*owners)[i] : -1;
        if (valid(board.parts,i) && std::find(ids.begin(),ids.end(),i)==ids.end()) ids.push_back(i);
    }
    return ids;
}
} // namespace

OnionWeb peel_circuit_web(const BoardData& board, const std::vector<int>& explicit_nuclei,
                          int min_nucleus_pads, double min_nucleus_area_mm2) {
    const auto& parts = board.parts;
    if (parts.size() > proto::kMaxParts)
        throw std::invalid_argument("too many parts");
    if (explicit_nuclei.size() > proto::kMaxNuclei)
        throw std::invalid_argument("too many explicit nuclei");
    const int n = parts.size();
    struct Edge { int to; double weight; bool tier1; };
    std::vector<std::vector<Edge>> graph(n);
    Vec degree(n);
    for (const auto& net : board.nets) {
        if (!local_net(net)) continue;
        const auto ids = vertices(board,net);
        if (ids.size()<2) continue;
        const double w = net.weight/(ids.size()-1);
        for (int i : ids) for (int j : ids) if (j!=i) {
            graph[i].push_back({j,w,net.tier==1});
            degree[i] += w;
        }
    }
    OnionWeb web;
    std::vector<int> opp, tiny;
    std::vector<std::pair<double,int>> candidates;
    for (int i=0; i<n; ++i) {
        const auto& p = parts[i];
        const auto& r = p.ref;
        const int np = p.pads.size();
        const auto pref = ref_prefix(r);
        if (opposite(p)) {
            if (np>=3 && degree[i]>0) opp.push_back(i);
        } else if (p.fixed) {
            const bool mounting = pref=="H" || pref=="MH" || pref=="TP" ||
                                  pref=="FID" || pref=="MP" || pref=="NT";
            if (np>=2 && !mounting) web.fixed_nuclei.push_back(i);
        } else if (explicit_nuclei.empty() && !p.is_two_pin) {
            if (np>=3) tiny.push_back(i);
            if (pref=="RN" || pref=="Y" || pref=="L" ||
                pref=="D" || pref=="Q" || pref=="LED" || pref=="FB") continue;
            const double area = p.court0.area_mm2;
            if (np>=min_nucleus_pads && area>=min_nucleus_area_mm2 && degree[i]>0)
                candidates.emplace_back(degree[i]*std::sqrt(area),i);
        }
    }
    auto& mov = web.movable_nuclei;
    if (!explicit_nuclei.empty()) {
        for (int i : explicit_nuclei)
            if (valid(parts,i) && !anchor(parts[i]) && std::find(mov.begin(),mov.end(),i)==mov.end())
                mov.push_back(i);
    } else {
        std::sort(candidates.begin(),candidates.end(),[&](const auto& x,const auto& y){
            if (x.first!=y.first) return x.first>y.first;
            return parts[x.second].ref>parts[y.second].ref;
        });
        for (auto c : candidates) if (mov.size()<7) mov.push_back(c.second);
        if (mov.empty()) for (int i : tiny) if (mov.size()<7) mov.push_back(i);
    }
    auto by_ref = [&](int i,int j){return parts[i].ref<parts[j].ref;};
    std::sort(web.fixed_nuclei.begin(),web.fixed_nuclei.end(),by_ref);
    std::sort(opp.begin(),opp.end(),by_ref);
    auto& nuclei = web.all_nuclei;
    nuclei = mov;
    nuclei.insert(nuclei.end(),web.fixed_nuclei.begin(),web.fixed_nuclei.end());
    nuclei.insert(nuclei.end(),opp.begin(),opp.end());
    const int m = nuclei.size();
    const size_t n_sz = parts.size();
    const size_t m_sz = nuclei.size();
    if (m_sz > 0 && n_sz > proto::kMaxAffinityElements / m_sz)
        throw std::length_error("affinity matrix exceeds limit");
    web.owner1.assign(n,-1);
    web.owner2.assign(n,-1);
    web.is_bridge.assign(n,0);
    web.shell.assign(n,3);
    web.onion_members.resize(n);
    web.affinity.assign(n,Vec(m));
    if (!m) return web;

    // Substitute the identity rows of absorbing states analytically. Remaining
    // equations are (I - .88 P_TT) H_T = .88 P_TN. No diagonal bias needed.
    std::vector<int> col(n,-1), row(n,-1);
    for (int k=0; k<m; ++k) {
        col[nuclei[k]]=k;
        web.affinity[nuclei[k]][k]=1;
    }
    int nt = 0;
    for (int i=0; i<n; ++i) if (col[i]<0 && degree[i]>0) row[i]=nt++;
    const size_t nt_sz = static_cast<size_t>(nt);
    if (nt_sz > 0 && (nt_sz + m_sz > proto::kMaxDiffusionElements / nt_sz))
        throw std::length_error("diffusion system exceeds limit");
    Matrix a(nt,Vec(nt+m));
    for (int i=0; i<n; ++i) if (row[i]>=0) {
        auto& eq = a[row[i]];
        eq[row[i]]=1;
        for (const auto& e : graph[i]) {
            const double v = 0.88*e.weight/degree[i];
            if (col[e.to]>=0) eq[nt+col[e.to]] += v;
            else eq[row[e.to]] -= v;
        }
    }
    solve(a);
    for (int i=0; i<n; ++i) {
        auto& h = web.affinity[i];
        if (row[i]>=0) std::copy_n(a[row[i]].begin()+nt,m,h.begin());
        if (col[i]>=0) {
            web.owner1[i]=i;
            web.shell[i]=0;
        } else {
            int first=-1, second=-1;
            auto score = [&](int k){ return k<0 ? 0.0 : h[k]*(opposite(parts[nuclei[k]]) ? 0.85 : 1); };
            for (int k=0; k<m; ++k) {
                if (score(k)>score(first)) { second=first; first=k; }
                else if (score(k)>score(second)) second=k;
            }
            if (first<0) {
                // An isolated component has no absorption probability; use the
                // nearest native seed for ownership, without inventing a bridge.
                double best = std::numeric_limits<double>::infinity();
                for (int k=0; k<m; ++k) {
                    const auto& p = parts[nuclei[k]];
                    const double d = std::hypot(double(p.x0_nm)-parts[i].x0_nm,double(p.y0_nm)-parts[i].y0_nm);
                    if (d<best) {best=d; first=k;}
                }
                if (degree[i]==0) h[first] = 1;
            }
            const int owner = web.owner1[i] = nuclei[first];
            if (second>=0 && h[second]>1e-3) {
                web.owner2[i]=nuclei[second];
                web.is_bridge[i]=h[first]>1e-4 && h[second]>=0.32*h[first];
            }
            // The depth rule only distinguishes one hop from two or more.
            bool direct=false, loop=false;
            for (auto e : graph[i]) if (e.to==owner) {direct=true; loop |= e.tier1;}
            if (web.is_bridge[i]) web.shell[i]=2;
            else if (direct) web.shell[i] = loop || parts[i].is_two_pin ? 1 : 2;
        }
        if (!anchor(parts[i])) web.onion_members[web.owner1[i]].push_back(i);
    }
    return web;
}

namespace {
struct XY { double x=0, y=0; };

double distance2(XY a, XY b) {
    const double dx=a.x-b.x, dy=a.y-b.y;
    return dx*dx + dy*dy;
}

// Regularized onion Laplacian, both coordinates in mm. Fixed and virtual
// nuclei contribute to the RHS only; their locations are Dirichlet data.
std::vector<XY> electrical_centers(const BoardData& board, const OnionWeb& web) {
    const auto& mov=web.movable_nuclei;
    const int n=mov.size();
    std::vector<int> idx(board.parts.size(),-1);
    Matrix a(n,Vec(n+2));
    auto pull = [&](int i, int pin, double w) {
        a[i][i]+=w;
        a[i][n]+=w*board.parts[pin].x0_nm*mm;
        a[i][n+1]+=w*board.parts[pin].y0_nm*mm;
    };
    for (int i=0; i<n; ++i) {
        idx[mov[i]]=i;
        pull(i,mov[i],0.25);
    }
    for (const auto& net : board.nets) {
        if (!local_net(net)) continue;
        const auto owners=vertices(board,net,&web.owner1);
        const double w=net.weight/(net.pins.size()-1);
        for (int u : owners) if (idx[u]>=0) {
            const int i=idx[u];
            for (int v : owners) if (u!=v) {
                if (idx[v]>=0) { a[i][i]+=w; a[i][idx[v]]-=w; }
                else if (anchor(board.parts[v])) pull(i,v,1.8*w);
            }
        }
    }
    solve(a);
    std::vector<XY> out(n);
    for (int i=0; i<n; ++i) out[i]={a[i][n],a[i][n+1]};
    return out;
}

struct Pixel { XY p; int left, up; };

std::vector<Pixel> free_pixels(const StaticEnv& e, int stride) {
    std::vector<Pixel> points;
    if (e.sat_nx<=0 || e.sat_ny<=0 || e.static_grid.size()<size_t(e.sat_nx)*e.sat_ny) return points;
    const int nx=(e.sat_nx-1)/stride+1;
    points.reserve(size_t(nx)*((e.sat_ny-1)/stride+1));
    std::vector<int> above(nx,-1);
    for (int y=0; y<e.sat_ny; y+=stride) {
        int left=-1;
        for (int x=0; x<e.sat_nx; x+=stride) {
            int& up=above[x/stride];
            if (e.static_grid[size_t(y)*e.sat_nx+x]) { left=up=-1; continue; }
            const XY p{(e.sat_x0+(x+0.5)*e.sat_step)*mm,(e.sat_y0+(y+0.5)*e.sat_step)*mm};
            points.push_back({p,left,up});
            left=up=static_cast<int>(points.size())-1;
        }
    }
    return points;
}

double dot(const Vec& a,const Vec& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.0);
}

void center_weights(Vec& w) {
    const double mean=std::accumulate(w.begin(),w.end(),0.0)/w.size();
    for (double& v : w) v-=mean;
}

struct Cells {
    std::vector<int> label;
    std::vector<XY> sum;
    Vec count, gradient;
    double dual=0, error=0;
};

// Quadrature of the Kantorovich dual. A positive gradient means a site needs
// more area, hence a larger (subtracted) squared-distance weight.
Cells assign(const std::vector<Pixel>& pixels, const std::vector<XY>& sites,
             const Vec& target, const Vec& weight, double area) {
    const int n=sites.size();
    Cells c;
    c.label.reserve(pixels.size());
    c.sum.resize(n); c.count.resize(n); c.gradient.resize(n);
    for (const auto& pixel : pixels) {
        int best=0;
        double d=distance2(pixel.p,sites[0])-weight[0];
        for (int i=1; i<n; ++i) {
            const double t=distance2(pixel.p,sites[i])-weight[i];
            if (t<d) { best=i; d=t; }
        }
        c.label.push_back(best);
        c.sum[best].x+=pixel.p.x;
        c.sum[best].y+=pixel.p.y;
        ++c.count[best];
        c.dual+=d;
    }
    c.dual=c.dual*area+dot(weight,target);
    for (int i=0; i<n; ++i) {
        c.gradient[i]=target[i]-area*c.count[i];
        c.error+=std::abs(c.gradient[i]);
    }
    return c;
}

// Precondition the dual gradient by the power-cell area Jacobian. A shared
// interface contributes length/(2*site separation). Project grid faces onto
// its normal instead of measuring diagonal interfaces in Manhattan distance.
Vec dual_step(const std::vector<Pixel>& pixels,const std::vector<XY>& sites,
              const Cells& c,double pitch) {
    const int n=sites.size();
    Matrix lap(n,Vec(n+1));
    for (size_t k=0; k<pixels.size(); ++k) {
        const int i=c.label[k];
        auto face = [&](int other, bool horizontal) {
            if (other<0 || c.label[other]==i) return;
            const int j=c.label[other];
            const auto a=sites[i], b=sites[j];
            const double projection=std::abs(horizontal ? a.x-b.x : a.y-b.y);
            const double v=0.5*pitch*projection/std::max(1e-12,distance2(a,b));
            lap[i][i]+=v; lap[j][j]+=v;
            lap[i][j]-=v; lap[j][i]-=v;
        };
        face(pixels[k].left,true);
        face(pixels[k].up,false);
    }
    for (int i=0; i<n; ++i) {
        // Pin the common weight nullspace and allow disjoint free islands.
        lap[i][i]+=0.005;
        lap[i][n]=c.gradient[i];
    }
    solve(lap);
    Vec step(n);
    for (int i=0; i<n; ++i) step[i]=lap[i][n];
    center_weights(step);
    return step;
}

// Type-II Anderson mixing, m=4. Minimize ||f + sum beta_j (f_j-f)||
// for fixed-point residual f = G(w)-w, then mix the corresponding G's.
struct Anderson {
    struct Entry { Vec f, image; };
    std::vector<Entry> history;
    Vec mix(const Vec& w, const Vec& f) {
        const int n=w.size(), m=history.size();
        Vec image(n), step=f;
        for (int i=0; i<n; ++i) image[i]=w[i]+f[i];
        if (m) {
            Matrix diff(m,Vec(n)), normal(m,Vec(m+1));
            double scale=0;
            for (int j=0; j<m; ++j) {
                for (int i=0; i<n; ++i) diff[j][i]=history[j].f[i]-f[i];
                for (int k=0; k<=j; ++k) normal[j][k]=normal[k][j]=dot(diff[j],diff[k]);
                scale+=normal[j][j];
                normal[j][m]=-dot(diff[j],f);
            }
            for (int j=0; j<m; ++j) normal[j][j]+=1e-8*scale+1e-14;
            solve(normal);
            for (int j=0; j<m; ++j) for (int i=0; i<n; ++i)
                step[i]+=0.8*normal[j][m]*(history[j].image[i]-image[i]);
        }
        if (m==4) history.erase(history.begin());
        history.push_back({f,std::move(image)});
        return step;
    }
};
} // namespace

PowerDiagramResult equilibrate_power_diagram_ot(const BoardData& board, const StaticEnv& env,
                                                const OnionWeb& web, uint32_t seed, int max_iters) {
    if (web.movable_nuclei.size() > proto::kMaxNuclei)
        throw std::invalid_argument("too many movable nuclei");
    const int n=web.movable_nuclei.size();
    if (!n) return {};
    const auto elec=electrical_centers(board,web);
    auto sites=elec;
    Vec w(n);
    auto result = [&]() {
        PowerDiagramResult r;
        for (auto p : sites) { r.cx_nm.push_back(p.x*NM); r.cy_nm.push_back(p.y*NM); }
        r.weight_mm2=w;
        return r;
    };
    const int budget=std::clamp(max_iters,0,64);
    if (!budget || env.sat_step<=0) return result();
    const int stride=std::max(1,int(std::lround(500000.0/env.sat_step)));
    const auto pixels=free_pixels(env,stride);
    if (pixels.empty()) return result();
    const double pitch=stride*double(env.sat_step)*mm, area=pitch*pitch;
    Vec target(n);
    for (int i=0; i<n; ++i) {
        const int id=web.movable_nuclei[i];
        if (valid(web.onion_members,id) && !web.onion_members[id].empty()) {
            for (int p : web.onion_members[id]) target[i]+=board.parts[p].court0.area_mm2;
        } else target[i]=board.parts[id].court0.area_mm2;
        target[i]=std::max(8.0,target[i]);
    }
    const double factor=area*pixels.size()/std::accumulate(target.begin(),target.end(),0.0);
    for (double& t : target) t*=factor;

    // Spend at most three of the twelve iterations spreading the sites. Freeze
    // them before extrapolating so residuals all describe the same dual.
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(-0.15,0.15);
    if (n>1) for (auto& p : sites) { p.x+=jitter(rng); p.y+=jitter(rng); }
    const int spread=std::min(3,budget);
    for (int it=0; it<spread; ++it) {
        const auto cells=assign(pixels,sites,target,w,area);
        for (int i=0; i<n; ++i) {
            if (cells.count[i]>0) {
                sites[i].x=0.55*cells.sum[i].x/cells.count[i]+0.45*elec[i].x;
                sites[i].y=0.55*cells.sum[i].y/cells.count[i]+0.45*elec[i].y;
            } else {
                // Seed empty cells in the largest uncovered gap.
                double far=-1;
                for (size_t k=0; k<pixels.size(); ++k) {
                    const double d=distance2(pixels[k].p,sites[cells.label[k]]);
                    if (d>far) { far=d; sites[i]=pixels[k].p; }
                }
                sites[i].x+=jitter(rng); sites[i].y+=jitter(rng);
            }
        }
        if (n==1) return result();
    }
    // Exact row/column alignment after Lloyd can make a whole raster line
    // switch owners at once. Keep a sub-pixel tilt only on those bisectors.
    for (int i=1; i<n; ++i) for (int j=0; j<i; ++j) {
        if (std::abs(sites[i].x-sites[j].x)<1e-9) sites[i].x+=jitter(rng);
        if (std::abs(sites[i].y-sites[j].y)<1e-9) sites[i].y+=jitter(rng);
    }
    if (spread==budget) return result();
    Anderson aa;
    auto cells=assign(pixels,sites,target,w,area);
    Vec best=w;
    double error=cells.error;
    for (int it=spread; it<budget && error>area*0.5*n; ++it) {
        const Vec plain=dual_step(pixels,sites,cells,pitch);
        Vec step=aa.mix(w,plain);
        bool mixed=aa.history.size()>1 && dot(step,cells.gradient)>0 && dot(step,step)<4*dot(plain,plain);
        if (!mixed) step=plain;
        // Backtrack on the actual sampled dual, not the Jacobian model. If
        // extrapolation stalled, retry the unmixed direction before damping.
        bool accepted=false;
        for (double damping=1; damping>=1.0/1024;) {
            Vec proposal=w;
            for (int i=0; i<n; ++i) proposal[i]+=damping*step[i];
            center_weights(proposal);
            auto trial=assign(pixels,sites,target,proposal,area);
            if (trial.dual>cells.dual && (!mixed || trial.error<0.9*cells.error)) {
                w=std::move(proposal);
                cells=std::move(trial);
                if (cells.error<error) { best=w; error=cells.error; }
                accepted=true;
                break;
            }
            if (mixed) { mixed=false; step=plain; }
            else damping*=0.5;
        }
        if (!accepted) break;
    }
    w=std::move(best);
    return result();
}


namespace {
struct Wire {
    XY a,b;
    double source_angle,target_angle,weight;
    int net;
};

bool crosses(const Wire& x, const Wire& y) {
    if (x.net==y.net) return false;
    auto side = [](const Wire& w,XY p) {
        return (w.b.x-w.a.x)*(p.y-w.a.y)-(w.b.y-w.a.y)*(p.x-w.a.x);
    };
    return side(x,y.a)*side(x,y.b)<0 && side(y,x.a)*side(y,x.b)<0;
}

// Clockwise pin and destination orders in board coordinates. Each wire votes
// for a cyclic shift. Minimize circular rank displacement across every seam;
// a wrap at -pi is free, a reversed sequence is not.
double cyclic_cost(std::vector<Wire>& wires) {
    const int n=wires.size();
    if (n<3) return 0;
    std::sort(wires.begin(),wires.end(),[](const Wire& a,const Wire& b){
        if (a.source_angle!=b.source_angle) return a.source_angle<b.source_angle;
        return a.target_angle<b.target_angle;
    });
    std::vector<int> targets(n);
    std::iota(targets.begin(),targets.end(),0);
    std::sort(targets.begin(),targets.end(),[&](int i,int j){
        const double a=wires[i].target_angle,b=wires[j].target_angle;
        return a==b ? i<j : a<b;
    });
    Vec votes(n);
    for (int i=0; i<n; ++i) votes[(i+n-targets[i])%n]+=wires[targets[i]].weight;
    double best=std::numeric_limits<double>::infinity();
    for (int shift=0; shift<n; ++shift) {
        double cost=0;
        for (int k=0; k<n; ++k) {
            const int d=std::abs(k-shift);
            cost+=votes[k]*std::min(d,n-d);
        }
        best=std::min(best,cost);
    }
    return best/n;
}
} // namespace

double score_nucleus_dps_pose(const BoardData& board, const OnionWeb& web,
                              const std::vector<Pose>& poses, const std::vector<uint8_t>& is_placed,
                              const std::vector<std::pair<double,double>>& vor_xy_nm,
                              int nuc_id, const Pose& cand_pose) {
    if (!valid(board.parts,nuc_id)) return std::numeric_limits<double>::infinity();
    const auto& part=board.parts[nuc_id];
    const auto& box=part.court0.bbox;
    Pt origin=transform_pt(std::midpoint(box.x0,box.x1),std::midpoint(box.y0,box.y1),
                           part.x0_nm,part.y0_nm,part.ang0_deg,
                           cand_pose.x_nm,cand_pose.y_nm,cand_pose.ang_deg);
    if (box.x0==box.x1 && box.y0==box.y1) origin={cand_pose.x_nm,cand_pose.y_nm};
    auto relative = [&](double x,double y){return XY{(x-origin.x)*mm,(y-origin.y)*mm};};
    std::vector<Wire> wires;
    wires.reserve(part.pads.size());
    double cost=0;
    for (const auto& net : board.nets) {
        if (!local_net(net)) continue;
        for (auto pin : net.pins) {
            if (pin.first!=nuc_id || !valid_pin(board,pin)) continue;
            const Pt p=part_pad_xy_at(part,part.pads[pin.second],cand_pose);
            const XY a=relative(p.x,p.y);
            const double angle=std::atan2(a.y,a.x);
            for (auto peer : net.pins) {
                const int j=peer.first;
                if (j==nuc_id || !valid_pin(board,peer)) continue;
                const auto& other=board.parts[j];
                XY b;
                double w=net.weight/(net.pins.size()-1);
                const bool placed=valid(poses,j) && valid(is_placed,j) && is_placed[j];
                if (placed || anchor(other)) {
                    const auto& pad=other.pads[peer.second];
                    const Pt q=placed ? part_pad_xy_at(other,pad,poses[j]) : Pt{pad.x0_nm,pad.y0_nm};
                    b=relative(q.x,q.y);
                    w*=anchor(other) ? 1.8 : 1.2;
                } else {
                    // Direct unplaced nucleus peer, or follow a series passive/bridge to its owning nucleus.
                    const auto& mov=web.movable_nuclei;
                    int target_nuc=j;
                    double mult=0.65;
                    bool resolved=false;
                    auto it=std::find(mov.begin(),mov.end(),target_nuc);
                    if (it==mov.end()) {
                        int o=valid(web.owner1,j) ? web.owner1[j] : -1;
                        if (o==nuc_id && valid(web.owner2,j)) o=web.owner2[j];
                        if (!valid(board.parts,o) || o==nuc_id) continue;
                        target_nuc=o;
                        mult=0.45;
                        const auto& op=board.parts[target_nuc];
                        const bool o_placed=valid(poses,target_nuc) && valid(is_placed,target_nuc) && is_placed[target_nuc];
                        if (o_placed || anchor(op)) {
                            const Pt q=o_placed ? Pt{poses[target_nuc].x_nm,poses[target_nuc].y_nm}
                                                : Pt{op.x0_nm,op.y0_nm};
                            b=relative(q.x,q.y);
                            w*=anchor(op) ? 0.85 : 0.55;
                            resolved=true;
                        } else {
                            it=std::find(mov.begin(),mov.end(),target_nuc);
                            if (it==mov.end()) continue;
                        }
                    }
                    if (!resolved) {
                        const int k=vor_xy_nm.size()==mov.size() ? int(it-mov.begin()) : target_nuc;
                        if (!valid(vor_xy_nm,k)) continue;
                        auto [x,y]=vor_xy_nm[k];
                        if (!std::isfinite(x) || !std::isfinite(y)) continue;
                        b=relative(x,y);
                        w*=mult;
                    }
                }
                // Cyclic order alone cannot distinguish a rigid quarter turn.
                // Retain its absolute phase and the directed pad-to-pad length.
                const double theta=std::atan2(b.y,b.x);
                cost+=0.15*w*std::sqrt(distance2(a,b));
                if ((a.x || a.y) && (b.x || b.y)) cost+=0.5*w*(1-std::cos(theta-angle));
                const Wire wire{a,b,angle,theta,w,net.id};
                for (const auto& prev : wires) if (crosses(prev,wire)) cost+=2.8;
                wires.push_back(wire);
            }
        }
    }
    return cost+2*cyclic_cost(wires);
}

std::vector<float> compute_porosity_field(const BoardData& board, const StaticEnv& env,
                                          const std::vector<Pose>& poses,
                                          const std::vector<uint8_t>& is_placed, double strength) {
    const int nx=env.sat_nx, ny=env.sat_ny;
    if (nx<=0 || ny<=0) return {};
    std::vector<float> field(size_t(nx)*ny);
    if (!(strength>0) || env.sat_step<=0) return field;
    // One compact tent kernel per projected pin. Overlapping tents estimate
    // local edge density; no blanket halo around empty sides or the IC body.
    // The caller applies this soft field only to outer-shell non-bypass parts.
    constexpr double depth=0.50, width=0.75; // mm, normal and tangential support
    const double step=env.sat_step*mm;
    const double radius=std::hypot(depth,width)/step;
    auto clip = [](double x,int limit){return int(std::clamp(x,0.0,double(limit)));};
    for (int i=0; i<int(board.parts.size()); ++i) {
        const auto& part=board.parts[i];
        if (opposite(part) || part.pads.size()<8 || !valid(is_placed,i) || !is_placed[i] || !valid(poses,i)) continue;
        const auto& box=part.court0.bbox;
        const auto& q=poses[i];
        const double angle=(part.ang0_deg-q.ang_deg)*PI/180;
        const double c=std::cos(angle),s=std::sin(angle);
        const XY normal[]={{s,-c},{-s,c},{c,s},{-c,-s}};
        for (const auto& pad : part.pads) {
            if (is_ground_net(pad.net_name)) continue;
            int side=edge_of(part,pad);
            Pt point{pad.x0_nm,pad.y0_nm};
            if (side<2) point.y=side ? box.y1 : box.y0;
            else point.x=side==2 ? box.x1 : box.x0;
            point=transform_pt(point.x,point.y,part.x0_nm,part.y0_nm,part.ang0_deg,
                               q.x_nm,q.y_nm,q.ang_deg);
            const double px=(double(point.x)-env.sat_x0)/env.sat_step;
            const double py=(double(point.y)-env.sat_y0)/env.sat_step;
            const auto [ux,uy]=normal[side];
            const int x0=clip(px-radius,nx), x1=clip(px+radius+1,nx);
            const int y0=clip(py-radius,ny), y1=clip(py+radius+1,ny);
            for (int y=y0; y<y1; ++y) for (int x=x0; x<x1; ++x) {
                const double dx=(x+0.5-px)*step,dy=(y+0.5-py)*step;
                const double d=dx*ux+dy*uy, along=std::abs(dx*uy-dy*ux);
                if (d<0 || d>=depth || along>=width) continue;
                const size_t idx=size_t(y)*nx+x;
                if (idx<env.static_grid.size() && env.static_grid[idx]) continue;
                const double density=0.65*strength*(1-d/depth)*(1-along/width);
                field[idx]=static_cast<float>(std::min(1.0,field[idx]+density));
            }
        }
    }
    return field;
}

} // namespace slime