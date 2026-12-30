#include "slime_proto.h"
#include "slime_types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace slime {
namespace {
using Pin = std::pair<int, int>;
using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;
constexpr double mm = 1.0 / NM;

template <class T>
bool valid(const std::vector<T>& v, int i) {
    return i >= 0 && static_cast<size_t>(i) < v.size();
}

bool valid_pin(const BoardData& b, Pin pin) {
    return valid(b.parts, pin.first) && valid(b.parts[pin.first].pads, pin.second);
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
    const double d[] = {y - b.y0, b.y1 - y, b.x1 - x, x - b.x0};
    return int(std::min_element(d, d + 4) - d);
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

bool is_mounting_or_non_owner(const PartSpec& p) {
    const auto pref = ref_prefix(p.ref);
    return pref == "H" || pref == "MH" || pref == "TP" || pref == "FID" ||
           pref == "MP" || pref == "NT" || pref == "RN" || pref == "LOGO" ||
           pref == "G" || pref == "REF" || p.role == "mounting";
}

bool ic(const PartSpec& p) {
    if (is_mounting_or_non_owner(p)) return false;
    const auto pref = ref_prefix(p.ref);
    if (pref == "U" || pref == "IC" || pref == "VR" || pref == "PMIC" ||
        pref == "MCU" || pref == "MPU" || pref == "REG" || pref == "LDO" ||
        pref == "AMP" || pref == "DAC" || pref == "ADC")
        return true;
    return p.role == "ic" || p.role == "pmic" || p.role == "mcu" || p.role == "regulator";
}

bool connector(const PartSpec& p) {
    const auto pref = ref_prefix(p.ref);
    return pref == "J" || pref == "CN" || pref == "CON" || pref == "CONN" ||
           pref == "USB" || pref == "P" || p.role == "conn" || p.role == "connector";
}

bool port(const PartSpec& p) {
    return connector(p) || (anchor(p) && p.pads.size() >= 2 && !is_mounting_or_non_owner(p));
}

// Match pin tokens in hierarchical names and Net-(U1-SW1), not SWDIO, PHONE, etc.
bool hot_loop(std::string_view name) {
    if (const auto slash = name.rfind('/'); slash != name.npos) name.remove_prefix(slash + 1);
    while (!name.empty()) {
        auto i = name.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        if (i == name.npos) break;
        name.remove_prefix(i);
        auto word = name.substr(0, name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
        for (auto token : {"SW", "SWA", "SWB", "LX", "LXA", "LXB", "BST", "BOOT", "BOOTSTRAP",
                           "PH", "PHASE", "RF", "RFIN", "RFOUT", "ANT", "ANTENNA"})
            if (word == token) return true;
        name.remove_prefix(word.size());
    }
    return false;
}

bool is_power_rail_name(std::string_view raw) {
    if (const auto slash = raw.rfind('/'); slash != raw.npos) raw.remove_prefix(slash + 1);
    std::string s = upper(std::string(raw));
    if (s.empty() || is_ground_net(s)) return false;
    std::string_view sv = s;
    if (!sv.empty() && (sv.front() == '+' || sv.front() == '-')) sv.remove_prefix(1);
    if (sv == "SYS" || sv == "BAT" || sv == "VDD" || sv == "VCC" || sv == "VBUS" ||
        sv == "VIN" || sv == "VOUT" || sv == "VSYS" || sv == "VBAT" || sv == "VREG" ||
        sv == "VUSB" || sv == "VCHG" || sv == "AVDD" || sv == "DVDD" || sv == "IOVDD" ||
        sv == "V33" || sv == "V18" || sv == "V5" || sv == "3V3" || sv == "1V8" ||
        sv == "5V" || sv == "12V" || sv == "3.3V" || sv == "1.8V")
        return true;
    if (sv.size() >= 2 && sv.size() <= 5 && sv.front() == 'V' &&
        std::all_of(sv.begin() + 1, sv.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) || c == 'V'; }))
        return true;
    return false;
}

// One representative pad per part for the net's star; use exact pad indices, not numbers.
std::vector<Pin> endpoints(const BoardData& b, const NetSpec& net) {
    std::vector<Pin> pins;
    pins.reserve(net.pins.size());
    for (auto pin : net.pins) {
        if (valid_pin(b, pin) && std::none_of(pins.begin(), pins.end(),
                [pin](Pin x) { return x.first == pin.first; }))
            pins.push_back(pin);
    }
    return pins;
}

// Dense augmented [A | B], partial pivoting, all RHS solved in one factorization.
void solve(Matrix& a) {
    const int n = static_cast<int>(a.size());
    if (!n) return;
    const int cols = static_cast<int>(a.front().size());
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (std::abs(a[i][k]) > std::abs(a[pivot][k])) pivot = i;
        if (pivot != k) a[k].swap(a[pivot]);
        const auto& row = a[k];
        if (std::abs(row[k]) == 0.0) continue;
        for (int i = k + 1; i < n; ++i) {
            auto& dst = a[i];
            if (dst[k] == 0.0) continue;
            const double factor = dst[k] / row[k];
            for (int j = k + 1; j < cols; ++j) dst[j] -= factor * row[j];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        auto& dst = a[i];
        if (std::abs(dst[i]) == 0.0) {
            for (int j = n; j < cols; ++j) dst[j] = 0.0;
            continue;
        }
        for (int k = i + 1; k < n; ++k) {
            const double v = dst[k];
            if (v != 0.0) for (int j = n; j < cols; ++j) dst[j] -= v * a[k][j];
        }
        for (int j = n; j < cols; ++j) dst[j] /= dst[i];
    }
}

struct XY {
    double x = 0.0;
    double y = 0.0;
};

double distance2(XY a, XY b) {
    const double dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy;
}

} // namespace

int64_t fine_pitch_standoff_nm(const PartSpec& part, int64_t gap_nm) {
    if (part.pads.size() < 8 || gap_nm < 150'000) return gap_nm;
    double best = std::numeric_limits<double>::infinity();
    const size_t np = part.pads.size();
    for (size_t i = 0; i < np; ++i) {
        for (size_t j = i + 1; j < np; ++j) {
            const double d = std::hypot(double(part.pads[i].x0_nm - part.pads[j].x0_nm),
                                        double(part.pads[i].y0_nm - part.pads[j].y0_nm));
            if (d > 1000.0 && d < best) best = d;
        }
    }
    const double pitch_mm = std::isfinite(best) ? best * mm : std::numeric_limits<double>::infinity();
    if (np >= 12 && pitch_mm <= 0.55) return std::max<int64_t>(gap_nm, 420'000);
    if (pitch_mm <= 1.30) return std::max<int64_t>(gap_nm, 320'000);
    return gap_nm;
}

AutoConditioning auto_condition_board(const BoardData& board, const SolverConfig& cfg) {
    AutoConditioning result;
    const auto& parts = board.parts;
    const int n = static_cast<int>(parts.size());
    const auto& outline = board.edge_polys.empty() ? board.allowed_polys : board.edge_polys;
    if (!outline.empty()) {
        Box b = outline.front().bbox;
        for (const auto& p : outline) {
            b.x0 = std::min(b.x0, p.bbox.x0);
            b.x1 = std::max(b.x1, p.bbox.x1);
            b.y0 = std::min(b.y0, p.bbox.y0);
            b.y1 = std::max(b.y1, p.bbox.y1);
        }
        const double diag = std::hypot(double(b.x1) - b.x0, double(b.y1) - b.y0) * mm;
        if (diag > 0) result.scale_diag_mm = diag;
    }
    result.pin_edge_demand.resize(n);
    for (int i = 0; i < n; ++i)
        for (const auto& pad : parts[i].pads)
            if (!is_ground_net(pad.net_name) && (pad.net_id >= 0 || !pad.net_name.empty()))
                ++result.pin_edge_demand[i][edge_of(parts[i], pad)];

    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (const auto& group : cfg.explicit_couples) {
        int first = -1;
        for (int i : group)
            if (valid(parts, i) && !anchor(parts[i])) {
                if (first < 0) first = i;
                else parent[root(i)] = root(first);
            }
    }
    struct Candidate {
        int priority;
        BranchSpec branch;
    };
    std::vector<Candidate> candidates;
    result.branches = board.explicit_branches;
    for (const auto& net : board.nets) {
        if (!local_net(net)) continue;
        for (auto pin : net.pins)
            if (valid_pin(board, pin)) {
                const auto& p = parts[pin.first];
                const auto& pad = p.pads[pin.second];
                if (pad.net_id < 0 && pad.net_name.empty())
                    ++result.pin_edge_demand[pin.first][edge_of(p, pad)];
            }
        auto pins = endpoints(board, net);
        if (pins.size() < 2) continue;
        const auto name = upper(net.name);
        const bool hot = hot_loop(name);
        auto source = std::find_if(pins.begin(), pins.end(), [&](Pin p) { return ic(parts[p.first]); });
        if (source != pins.end()) std::iter_swap(source, pins.begin());
        const auto [a, pa] = pins[0];
        if (hot || (net.tier == 1 && net.pins.size() <= 3)) {
            int leader = ic(parts[a]) && !anchor(parts[a]) ? a : -1;
            for (Pin pin : pins) {
                const int i = pin.first;
                const auto& p = parts[i];
                if (anchor(p) || ic(p) || port(p)) continue;
                const auto pref = ref_prefix(p.ref);
                const bool boot_cap = (pref == "C" || pref == "CBOOT") &&
                    (upper(p.role).find("BOOT") != std::string::npos || upper(p.ref).starts_with("CBOOT"));
                const bool loop_device = pref == "L" || pref == "D" || pref == "FB" || boot_cap;
                if (!loop_device && !(hot && (p.is_two_pin || p.pads.size() == 2))) continue;
                if (leader >= 0) parent[root(i)] = root(leader);
                else if (hot) leader = i;
            }
        }
        if (!board.explicit_branches.empty()) continue;
        const bool diff = name.ends_with("_P") || name.ends_with("_N") ||
                          name.ends_with('+') || name.ends_with('-');
        for (size_t j = 1; j < pins.size(); ++j) {
            const auto [b, pb] = pins[j];
            const auto& p = parts[b];
            const bool bus = ic(parts[a]) && (ic(p) || port(p));
            const int rank = net.tier == 1 || hot ? 4
                           : diff ? 3
                           : net.tier == 2 && net.weight > 1 ? 2
                           : bus ? 1
                           : 0;
            if (!rank) continue;
            std::string id = "auto:" + std::to_string(net.id) + ":" + std::to_string(a) + ":" + std::to_string(b);
            candidates.push_back({rank, {std::move(id), net.id, net.name, a, pa, b, pb, net.width_mm, net.weight, false}});
        }
    }
    std::vector<std::vector<int>> groups(n);
    for (int i = 0; i < n; ++i) groups[root(i)].push_back(i);
    for (auto& g : groups)
        if (g.size() > 1) result.rigid_couples.push_back(std::move(g));
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.branch.weight > b.branch.weight;
    });
    for (auto& c : candidates) {
        if (result.branches.size() >= 32) break;
        result.branches.push_back(std::move(c.branch));
    }
    return result;
}

PinRelationPlan build_pin_relation_plan(const BoardData& board, const SolverConfig& cfg) {
    const auto& parts = board.parts;
    if (parts.size() > proto::kMaxParts)
        throw std::invalid_argument("too many parts");
    if (cfg.explicit_nuclei.size() > proto::kMaxNuclei)
        throw std::invalid_argument("too many explicit nuclei");

    const int n = static_cast<int>(parts.size());
    const int nnets = static_cast<int>(board.nets.size());
    PinRelationPlan plan;
    plan.parts.resize(n);
    plan.indirect_links.resize(n);
    plan.local_reserve_mm2.assign(n, 0.0);
    plan.active_degree.assign(n, 0.0);
    plan.is_power_net.assign(nnets, 0);
    plan.pin_roles.resize(n);
    plan.exempt_porosity_pins.resize(n);
    plan.owner1.assign(n, -1);
    plan.shell.assign(n, 3);
    plan.is_bridge.assign(n, 0);

    // 1. Seed pin roles from SL02 hints (if provided) + ground defaults
    for (int i = 0; i < n; ++i) {
        const size_t np = parts[i].pads.size();
        plan.pin_roles[i].assign(np, 0);
        plan.exempt_porosity_pins[i].assign(np, 0);
        for (size_t j = 0; j < np; ++j) {
            if (is_ground_net(parts[i].pads[j].net_name)) {
                plan.pin_roles[i][j] = 1; // gnd
                plan.exempt_porosity_pins[i][j] = 1;
            }
        }
    }
    for (const auto& h : board.pin_role_hints) {
        if (valid_pin(board, {h.part_id, h.pad_idx})) {
            plan.pin_roles[h.part_id][h.pad_idx] = h.role;
            if (h.role == 1 || h.role == 2 || h.role == 3)
                plan.exempt_porosity_pins[h.part_id][h.pad_idx] = 1;
        }
    }

    // 2. Classify power rails (pins >= 8, power_out / >=2 power_in roles, or canonical power rail name)
    for (int ni = 0; ni < nnets; ++ni) {
        const auto& net = board.nets[ni];
        if (net.name.empty() || is_ground_net(net.name)) continue;
        bool has_pout = false;
        int n_pin = 0;
        for (auto pin : net.pins) {
            if (!valid_pin(board, pin)) continue;
            const uint8_t role = plan.pin_roles[pin.first][pin.second];
            if (role == 3) has_pout = true;
            if (role == 2) ++n_pin;
        }
        if (net.pins.size() >= 8 || has_pout || n_pin >= 2 || is_power_rail_name(net.name)) {
            plan.is_power_net[ni] = 1;
            for (auto pin : net.pins) {
                if (!valid_pin(board, pin)) continue;
                if (plan.pin_roles[pin.first][pin.second] == 0)
                    plan.pin_roles[pin.first][pin.second] = 2;
                plan.exempt_porosity_pins[pin.first][pin.second] = 1;
            }
        }
    }

    // 3. Identify explicit ESD hints, active devices, and fixed connectors
    std::vector<uint8_t> esd_hint(n, 0);
    for (int id : board.esd_part_ids)
        if (valid(parts, id)) esd_hint[id] = 1;

    std::vector<uint8_t> explicit_nuc(n, 0);
    for (int id : cfg.explicit_nuclei)
        if (valid(parts, id) && !anchor(parts[id])) explicit_nuc[id] = 1;

    std::vector<uint8_t> is_active(n, 0), is_conn(n, 0);
    for (int i = 0; i < n; ++i) {
        const auto& p = parts[i];
        if (is_mounting_or_non_owner(p)) continue;
        if (anchor(p)) {
            if (p.pads.size() >= 2 || opposite(p)) {
                is_active[i] = 1;
                if (connector(p) && p.fixed) is_conn[i] = 1;
            }
            continue;
        }
        if (esd_hint[i]) continue;
        if (explicit_nuc[i]) {
            is_active[i] = 1;
            continue;
        }
        if (p.is_two_pin) continue;
        const auto pref = ref_prefix(p.ref);
        if (pref == "R" || pref == "C" || pref == "L" || pref == "FB" ||
            pref == "Y" || pref == "X" || pref == "RT" || pref == "D" ||
            pref == "TVS" || pref == "ESD" || pref == "LED")
            continue;
        if (ic(p) || p.pads.size() >= 3) is_active[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (!is_active[i]) continue;
        if (anchor(parts[i])) {
            plan.fixed_anchors.push_back(i);
            plan.parts[i].kind = RelKind::FixedAnchor;
            plan.parts[i].priority = 0;
            plan.parts[i].anchor_part = i;
            plan.parts[i].porosity_exempt = true;
            plan.owner1[i] = i;
            plan.shell[i] = 0;
        } else {
            plan.movable_actives.push_back(i);
            plan.parts[i].kind = RelKind::IcCore;
            plan.parts[i].priority = 0;
            plan.parts[i].anchor_part = i;
            plan.parts[i].porosity_exempt = true;
            plan.owner1[i] = i;
            plan.shell[i] = 0;
        }
    }

    std::vector<uint8_t> is_conn_sig_net(nnets, 0);
    for (int ni = 0; ni < nnets; ++ni) {
        if (is_ground_net(board.nets[ni].name) || plan.is_power_net[ni]) continue;
        for (auto [pid, _] : board.nets[ni].pins)
            if (valid(parts, pid) && is_conn[pid]) {
                is_conn_sig_net[ni] = 1;
                break;
            }
    }

    auto active_pins_on = [&](int ni, int skip_part = -1) {
        std::vector<PinRef> out;
        if (!valid(board.nets, ni)) return out;
        for (auto [pid, pdi] : board.nets[ni].pins) {
            if (pid != skip_part && valid_pin(board, {pid, pdi}) && is_active[pid])
                out.push_back({pid, pdi});
        }
        return out;
    };

    std::vector<std::vector<int>> pad_net(n);
    for (int i = 0; i < n; ++i) {
        pad_net[i].resize(parts[i].pads.size(), -1);
        for (size_t j = 0; j < parts[i].pads.size(); ++j)
            pad_net[i][j] = parts[i].pads[j].net_id;
    }
    for (int ni = 0; ni < nnets; ++ni)
        for (auto [pid, pdi] : board.nets[ni].pins)
            if (valid_pin(board, {pid, pdi}) && pad_net[pid][pdi] < 0)
                pad_net[pid][pdi] = ni;

    auto pad_is_gnd = [&](int pid, int pdi) {
        const auto& pad = parts[pid].pads[pdi];
        if (is_ground_net(pad.net_name)) return true;
        int ni = pad_net[pid][pdi];
        return valid(board.nets, ni) && is_ground_net(board.nets[ni].name);
    };
    auto pad_is_power = [&](int pid, int pdi) {
        int ni = pad_net[pid][pdi];
        return valid(board.nets, ni) && plan.is_power_net[ni] != 0;
    };

    std::vector<uint8_t> claimed(n, 0);
    for (int i = 0; i < n; ++i)
        if (is_active[i] || anchor(parts[i])) claimed[i] = 1;

    std::vector<DecapHint> decap_hint_by_cap(n);
    for (const auto& dh : board.decap_hints) {
        if (valid(parts, dh.cap_part) && valid(parts, dh.owner_part))
            decap_hint_by_cap[dh.cap_part] = dh;
    }

    // ---- PASS 1: FLYING CAPS ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto& p = parts[i];
        if (!p.is_two_pin || p.pads.size() != 2) continue;
        const auto pref = ref_prefix(p.ref);
        if (pref != "C" && pref != "L" && pref != "FB") continue;
        int n0 = pad_net[i][0], n1 = pad_net[i][1];
        if (!valid(board.nets, n0) || !valid(board.nets, n1) || n0 == n1) continue;
        if (pad_is_gnd(i, 0) || pad_is_gnd(i, 1) || plan.is_power_net[n0] || plan.is_power_net[n1]) continue;
        auto a0 = active_pins_on(n0, i);
        auto a1 = active_pins_on(n1, i);
        int common_ic = -1;
        PinRef pa{}, pb{};
        for (const auto& x : a0) {
            for (const auto& y : a1) {
                if (x.part == y.part) {
                    common_ic = x.part;
                    pa = x;
                    pb = y;
                    break;
                }
            }
            if (common_ic >= 0) break;
        }
        if (common_ic >= 0) {
            claimed[i] = 1;
            auto& m = plan.parts[i];
            m.kind = RelKind::FlyingCap;
            m.priority = 0;
            m.sub_order = 0;
            m.anchor_part = common_ic;
            m.src_pins = {pa, pb};
            m.porosity_exempt = true;
            plan.owner1[i] = common_ic;
            plan.shell[i] = 1;
            plan.exempt_porosity_pins[pa.part][pa.pad] = 1;
            plan.exempt_porosity_pins[pb.part][pb.pad] = 1;
        }
    }

    // ---- PASS 2: OSCILLATOR TANKS ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto pref = ref_prefix(parts[i].ref);
        if (pref != "Y" && pref != "X") continue;
        std::vector<PinRef> ic_pins;
        std::vector<int> load_caps;
        for (size_t j = 0; j < parts[i].pads.size(); ++j) {
            int ni = pad_net[i][j];
            if (!valid(board.nets, ni) || pad_is_gnd(i, int(j)) || plan.is_power_net[ni]) continue;
            auto ap = active_pins_on(ni, i);
            ic_pins.insert(ic_pins.end(), ap.begin(), ap.end());
            for (auto [pid, _] : board.nets[ni].pins) {
                if (pid != i && valid(parts, pid) && !claimed[pid] && ref_prefix(parts[pid].ref) == "C" &&
                    parts[pid].is_two_pin && parts[pid].pads.size() == 2 &&
                    (pad_is_gnd(pid, 0) != pad_is_gnd(pid, 1))) {
                    if (std::find(load_caps.begin(), load_caps.end(), pid) == load_caps.end())
                        load_caps.push_back(pid);
                }
            }
        }
        if (!ic_pins.empty()) {
            const int anc = ic_pins.front().part;
            if (ic_pins.size() > 2) ic_pins.resize(2);
            auto setup_osc = [&](int id, int partner) {
                claimed[id] = 1;
                auto& m = plan.parts[id];
                m.kind = RelKind::OscTank;
                m.priority = 0;
                m.sub_order = 0;
                m.anchor_part = anc;
                m.src_pins = ic_pins;
                m.porosity_exempt = true;
                m.motif_partner = partner;
                plan.owner1[id] = anc;
                plan.shell[id] = 1;
            };
            setup_osc(i, -1);
            int prev = i;
            for (int c : load_caps) {
                setup_osc(c, prev);
                prev = c;
            }
            for (const auto& pr : ic_pins) plan.exempt_porosity_pins[pr.part][pr.pad] = 1;
        }
    }

    // ---- PASS 3: ESD / PORT PROTECTION CLAMPS ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto& p = parts[i];
        const auto pref = ref_prefix(p.ref);
        bool looks_esd = esd_hint[i] != 0;
        if (!looks_esd && (pref == "D" || pref == "TVS" || pref == "ESD" || pref == "Z") && p.pads.size() <= 6) {
            bool has_gnd = false, hits_conn = false;
            for (size_t j = 0; j < p.pads.size(); ++j) {
                if (pad_is_gnd(i, int(j))) has_gnd = true;
                else if (valid(board.nets, pad_net[i][j]) && is_conn_sig_net[pad_net[i][j]]) hits_conn = true;
            }
            looks_esd = has_gnd && hits_conn;
        }
        if (!looks_esd) continue;
        std::vector<PinRef> c_pins, d_pins;
        for (size_t j = 0; j < p.pads.size(); ++j) {
            int ni = pad_net[i][j];
            if (!valid(board.nets, ni) || pad_is_gnd(i, int(j)) || plan.is_power_net[ni]) continue;
            for (const auto& pr : active_pins_on(ni, i)) {
                if (is_conn[pr.part]) c_pins.push_back(pr);
                else d_pins.push_back(pr);
            }
        }
        if (!c_pins.empty()) {
            claimed[i] = 1;
            auto& m = plan.parts[i];
            m.kind = RelKind::EsdGuard;
            m.priority = 1;
            m.sub_order = 1;
            m.anchor_part = c_pins.front().part;
            m.src_pins = std::move(c_pins);
            m.dst_pins = std::move(d_pins);
            m.target_bias = m.dst_pins.empty() ? 0.0 : 0.15;
            m.porosity_exempt = true;
            plan.owner1[i] = m.anchor_part;
            plan.shell[i] = 1;
        }
    }

    // ---- PASS 4: RC SNUBBERS / ZOBEL NETWORKS ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i] || ref_prefix(parts[i].ref) != "C") continue;
        const auto& cp = parts[i];
        if (!cp.is_two_pin || cp.pads.size() != 2) continue;
        int n0 = pad_net[i][0], n1 = pad_net[i][1];
        if (!valid(board.nets, n0) || !valid(board.nets, n1) || pad_is_gnd(i, 0) || pad_is_gnd(i, 1)) continue;
        for (auto [sig_n, mid_n] : std::array<std::pair<int, int>, 2>{{{n0, n1}, {n1, n0}}}) {
            const auto& mn = board.nets[mid_n];
            if (mn.pins.size() != 2) continue;
            int other = -1;
            for (auto [pid, _] : mn.pins) if (pid != i) other = pid;
            if (!valid(parts, other) || claimed[other] || ref_prefix(parts[other].ref) != "R" ||
                !parts[other].is_two_pin || parts[other].pads.size() != 2)
                continue;
            const int r_other_pad = (pad_net[other][0] == mid_n) ? 1 : 0;
            if (!pad_is_gnd(other, r_other_pad)) continue;
            auto acts = active_pins_on(sig_n, i);
            if (acts.empty()) continue;
            std::stable_sort(acts.begin(), acts.end(), [&](const PinRef& a, const PinRef& b) {
                return (plan.pin_roles[a.part][a.pad] == 4 ? 0 : 1) < (plan.pin_roles[b.part][b.pad] == 4 ? 0 : 1);
            });
            if (acts.size() > 2) acts.resize(2);
            const int anc = acts.front().part;
            auto mark_snub = [&](int id, int partner) {
                claimed[id] = 1;
                auto& m = plan.parts[id];
                m.kind = RelKind::RcSnubber;
                m.priority = 1;
                m.sub_order = 3;
                m.anchor_part = anc;
                m.src_pins = acts;
                m.target_bias = acts.size() > 1 ? 0.15 : 0.0;
                m.porosity_exempt = false;
                m.motif_partner = partner;
                plan.owner1[id] = anc;
                plan.shell[id] = 1;
            };
            mark_snub(i, -1);
            mark_snub(other, i);
            break;
        }
    }

    // ---- PASS 5: RESISTOR LADDERS / DIVIDERS ----
    std::vector<std::vector<int>> lad_adj(n);
    std::vector<std::vector<int>> lad_taps(n);
    for (int i = 0; i < n; ++i) {
        if (claimed[i] || ref_prefix(parts[i].ref) != "R" || !parts[i].is_two_pin || parts[i].pads.size() != 2) continue;
        for (int j = 0; j < 2; ++j) {
            int ni = pad_net[i][j];
            if (!valid(board.nets, ni) || pad_is_gnd(i, j) || plan.is_power_net[ni]) continue;
            const auto& net = board.nets[ni];
            if (net.pins.size() > 4) continue;
            auto acts = active_pins_on(ni, i);
            if (acts.empty()) continue;
            for (auto [pid, _] : net.pins) {
                if (pid != i && valid(parts, pid) && !claimed[pid] && ref_prefix(parts[pid].ref) == "R" &&
                    parts[pid].is_two_pin && parts[pid].pads.size() == 2) {
                    lad_adj[i].push_back(pid);
                    lad_taps[i].push_back(ni);
                }
            }
        }
    }
    std::vector<uint8_t> lad_vis(n, 0);
    for (int i = 0; i < n; ++i) {
        if (lad_vis[i] || lad_adj[i].empty() || claimed[i]) continue;
        std::vector<int> comp, st{i};
        lad_vis[i] = 1;
        while (!st.empty()) {
            int u = st.back(); st.pop_back();
            comp.push_back(u);
            for (int v : lad_adj[u])
                if (!lad_vis[v] && !claimed[v]) { lad_vis[v] = 1; st.push_back(v); }
        }
        if (comp.size() < 2) continue;
        std::sort(comp.begin(), comp.end());
        std::vector<PinRef> taps;
        for (int u : comp)
            for (int ni : lad_taps[u])
                for (const auto& pr : active_pins_on(ni, u))
                    if (std::none_of(taps.begin(), taps.end(), [&](const PinRef& x) { return x.part == pr.part && x.pad == pr.pad; }))
                        taps.push_back(pr);
        if (taps.empty()) continue;
        const int anc = taps.front().part;
        int prev = -1;
        for (int u : comp) {
            claimed[u] = 1;
            auto& m = plan.parts[u];
            m.kind = RelKind::ResistorLadder;
            m.priority = 1;
            m.sub_order = 3;
            m.anchor_part = anc;
            m.src_pins = taps;
            m.porosity_exempt = false;
            m.motif_partner = prev;
            plan.owner1[u] = anc;
            plan.shell[u] = 1;
            prev = u;
        }
    }

    // ---- PASS 6: HOT-LOOP LOCAL RESERVOIR CAPS / INDUCTORS ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto& p = parts[i];
        if (!p.is_two_pin || p.pads.size() != 2) continue;
        const auto pref = ref_prefix(p.ref);
        if (pref != "C" && pref != "L" && pref != "FB") continue;
        const bool g0 = pad_is_gnd(i, 0), g1 = pad_is_gnd(i, 1);
        if (g0 == g1) continue;
        const int sig_pad = g0 ? 1 : 0;
        const int ni = pad_net[i][sig_pad];
        if (!valid(board.nets, ni) || plan.is_power_net[ni] || board.nets[ni].pins.size() > 4) continue;
        auto acts = active_pins_on(ni, i);
        if (acts.empty()) continue;
        const int anc = acts.front().part;
        if (std::all_of(acts.begin(), acts.end(), [&](const PinRef& pr) { return pr.part == anc; })) {
            claimed[i] = 1;
            auto& m = plan.parts[i];
            m.kind = RelKind::HotLoop;
            m.priority = (board.nets[ni].tier == 1 || pref == "C" || pref == "L") ? 0 : 1;
            m.sub_order = 0;
            m.anchor_part = anc;
            m.src_pins = {acts.front()};
            m.porosity_exempt = true;
            plan.owner1[i] = anc;
            plan.shell[i] = 1;
            plan.exempt_porosity_pins[acts.front().part][acts.front().pad] = 1;
        }
    }

    // ---- PASS 7: DECOUPLING CAPS ----
    std::map<std::pair<int, int>, int> owner_pad_load;
    auto bind_decap = [&](int i, int rpad, int gpad, int own_part, int own_pad) {
        claimed[i] = 1;
        auto& m = plan.parts[i];
        m.kind = RelKind::Decouples;
        m.priority = 1;
        m.sub_order = 2;
        m.anchor_part = own_part;
        m.decap_rail_pad = rpad;
        m.decap_gnd_pad = gpad;
        m.decap_target = {own_part, own_pad};
        if (own_pad >= 0) m.src_pins = {{own_part, own_pad}};
        m.porosity_exempt = true;
        plan.owner1[i] = own_part;
        plan.shell[i] = 1;
        if (valid_pin(board, {own_part, own_pad})) {
            ++owner_pad_load[{own_part, own_pad}];
            plan.exempt_porosity_pins[own_part][own_pad] = 1;
        }
    };

    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto& p = parts[i];
        if (!p.is_two_pin || p.pads.size() != 2 || ref_prefix(p.ref) != "C") continue;
        const bool g0 = pad_is_gnd(i, 0), g1 = pad_is_gnd(i, 1);
        if (g0 == g1) continue;
        const int rpad = g0 ? 1 : 0, gpad = g0 ? 0 : 1;
        const int ni = pad_net[i][rpad];
        if (!valid(board.nets, ni)) continue;
        const auto& dh = decap_hint_by_cap[i];
        if (valid(parts, dh.owner_part)) {
            int opad = valid_pin(board, {dh.owner_part, dh.owner_pad}) ? dh.owner_pad : -1;
            if (opad < 0) {
                int best_load = std::numeric_limits<int>::max();
                for (auto [pid, pdi] : board.nets[ni].pins) {
                    if (pid == dh.owner_part && valid_pin(board, {pid, pdi})) {
                        int ld = owner_pad_load[{pid, pdi}];
                        if (ld < best_load) { best_load = ld; opad = pdi; }
                    }
                }
            }
            bind_decap(i, rpad, gpad, dh.owner_part, opad);
            continue;
        }
        if (!plan.is_power_net[ni] && board.nets[ni].tier != 1) continue;
        auto acts = active_pins_on(ni, i);
        if (acts.empty()) continue;
        int best_k = -1;
        double best_sc = std::numeric_limits<double>::infinity();
        const double cx = p.pads[rpad].x0_nm * mm, cy = p.pads[rpad].y0_nm * mm;
        for (int k = 0; k < static_cast<int>(acts.size()); ++k) {
            const auto& pr = acts[k];
            const auto& op = parts[pr.part];
            const double d = std::hypot(cx - op.pads[pr.pad].x0_nm * mm, cy - op.pads[pr.pad].y0_nm * mm);
            const double sc = d + 12.0 * owner_pad_load[{pr.part, pr.pad}] + (ic(op) ? 0.0 : 8.0) + (opposite(op) ? 10.0 : 0.0);
            if (sc < best_sc) { best_sc = sc; best_k = k; }
        }
        if (best_k >= 0) bind_decap(i, rpad, gpad, acts[best_k].part, acts[best_k].pad);
    }

    // ---- PASS 8: DEDICATED PIN SHUNTS ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto& p = parts[i];
        if (!p.is_two_pin || p.pads.size() != 2) continue;
        const bool ref0 = pad_is_gnd(i, 0) || pad_is_power(i, 0);
        const bool ref1 = pad_is_gnd(i, 1) || pad_is_power(i, 1);
        if (ref0 == ref1) continue;
        const int sig_pad = ref0 ? 1 : 0;
        const int ni = pad_net[i][sig_pad];
        if (!valid(board.nets, ni) || board.nets[ni].pins.size() > 3) continue;
        auto acts = active_pins_on(ni, i);
        if (acts.empty()) continue;
        const int anc = acts.front().part;
        if (std::all_of(acts.begin(), acts.end(), [&](const PinRef& pr) { return pr.part == anc; })) {
            claimed[i] = 1;
            auto& m = plan.parts[i];
            m.kind = RelKind::PinShunt;
            m.priority = 1;
            m.sub_order = 5;
            m.anchor_part = anc;
            m.src_pins = {acts.front()};
            m.porosity_exempt = false;
            plan.owner1[i] = anc;
            plan.shell[i] = 1;
        }
    }

    // ---- PASS 9: SERIES INLINE ELEMENTS ----
    std::map<std::pair<int, int>, double> edge_acc;
    auto add_active_edge = [&](int a, int b, double w) {
        if (a == b || w <= 0.0) return;
        if (a > b) std::swap(a, b);
        edge_acc[{a, b}] += w;
    };

    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        const auto& p = parts[i];
        if (!p.is_two_pin || p.pads.size() != 2) continue;
        const int n0 = pad_net[i][0], n1 = pad_net[i][1];
        if (!valid(board.nets, n0) || !valid(board.nets, n1) || n0 == n1) continue;
        if (pad_is_gnd(i, 0) || pad_is_gnd(i, 1)) continue;
        const bool pw0 = plan.is_power_net[n0] != 0, pw1 = plan.is_power_net[n1] != 0;
        if (pw0 && pw1) continue;

        auto a0 = active_pins_on(n0, i);
        auto a1 = active_pins_on(n1, i);
        if ((pw0 && !a1.empty() && board.nets[n1].pins.size() == 2) ||
            (pw1 && !a0.empty() && board.nets[n0].pins.size() == 2)) {
            const PinRef anc = pw0 ? a1.front() : a0.front();
            claimed[i] = 1;
            auto& m = plan.parts[i];
            m.kind = RelKind::SeriesInline;
            m.priority = 2;
            m.sub_order = 4;
            m.anchor_part = anc.part;
            m.src_pins = {anc};
            m.porosity_exempt = false;
            plan.owner1[i] = anc.part;
            plan.shell[i] = 2;
            continue;
        }
        if (pw0 || pw1) continue;

        if (!a0.empty() && !a1.empty()) {
            const bool out0 = std::any_of(a0.begin(), a0.end(), [&](const PinRef& pr) { return plan.pin_roles[pr.part][pr.pad] == 4; });
            const bool out1 = std::any_of(a1.begin(), a1.end(), [&](const PinRef& pr) { return plan.pin_roles[pr.part][pr.pad] == 4; });
            const bool flip = out1 && !out0;
            const auto& sp = flip ? a1 : a0;
            const auto& dp = flip ? a0 : a1;
            const double bias = (out0 != out1) ? (ref_prefix(p.ref) == "R" ? 0.25 : 0.45) : 0.50;
            const double w_eff = 0.5 * (board.nets[n0].weight + board.nets[n1].weight);

            claimed[i] = 1;
            auto& m = plan.parts[i];
            m.kind = RelKind::SeriesInline;
            m.priority = 2;
            m.sub_order = 4;
            m.anchor_part = sp.front().part;
            m.src_pins = sp;
            m.dst_pins = dp;
            m.target_bias = bias;
            m.porosity_exempt = false;
            plan.owner1[i] = m.anchor_part;
            plan.shell[i] = 2;
            plan.is_bridge[i] = 1;

            for (const auto& s : sp) {
                for (const auto& d : dp) {
                    if (s.part == d.part) continue;
                    add_active_edge(s.part, d.part, w_eff * 0.75);
                    plan.indirect_links[s.part].push_back({s.pad, d.part, d.pad, w_eff * 0.55});
                    plan.indirect_links[d.part].push_back({d.pad, s.part, s.pad, w_eff * 0.55});
                }
            }
        }
    }

    // ---- PASS 10: PULL-BIAS & REMAINING PASSIVES ----
    for (int i = 0; i < n; ++i) {
        if (claimed[i]) continue;
        std::vector<PinRef> acts;
        for (size_t j = 0; j < parts[i].pads.size(); ++j) {
            int ni = pad_net[i][j];
            if (!valid(board.nets, ni) || pad_is_gnd(i, int(j)) || plan.is_power_net[ni]) continue;
            auto ap = active_pins_on(ni, i);
            acts.insert(acts.end(), ap.begin(), ap.end());
        }
        if (acts.empty()) {
            std::vector<int> q{i};
            std::vector<uint8_t> vis(n, 0);
            vis[i] = 1;
            for (size_t head = 0; head < q.size() && acts.empty(); ++head) {
                int u = q[head];
                for (size_t j = 0; j < parts[u].pads.size(); ++j) {
                    int ni = pad_net[u][j];
                    if (!valid(board.nets, ni) || pad_is_gnd(u, int(j)) || plan.is_power_net[ni] || board.nets[ni].pins.size() > 20)
                        continue;
                    for (auto [pid, pdi] : board.nets[ni].pins) {
                        if (!valid_pin(board, {pid, pdi})) continue;
                        if (is_active[pid]) acts.push_back({pid, pdi});
                        else if (!vis[pid]) { vis[pid] = 1; q.push_back(pid); }
                    }
                }
            }
        }
        claimed[i] = 1;
        auto& m = plan.parts[i];
        if (!acts.empty()) {
            std::stable_sort(acts.begin(), acts.end(), [&](const PinRef& a, const PinRef& b) {
                const int ra = is_conn[a.part] ? 0 : (ic(parts[a.part]) ? 1 : 2);
                const int rb = is_conn[b.part] ? 0 : (ic(parts[b.part]) ? 1 : 2);
                if (ra != rb) return ra < rb;
                return int(parts[a.part].fixed) < int(parts[b.part].fixed);
            });
            if (acts.size() > 2) acts.resize(2);
            m.kind = RelKind::PullBias;
            m.priority = 2;
            m.sub_order = 5;
            m.anchor_part = acts.front().part;
            m.src_pins = acts;
            m.target_bias = acts.size() > 1 ? 0.25 : 0.0;
            m.porosity_exempt = false;
            plan.owner1[i] = m.anchor_part;
            plan.shell[i] = 2;
        } else {
            m.kind = RelKind::Misc;
            m.priority = 3;
            m.sub_order = 6;
            int nearest = -1;
            double best_d = std::numeric_limits<double>::infinity();
            for (int k = 0; k < n; ++k) {
                if (!is_active[k]) continue;
                double d = std::hypot(double(parts[k].x0_nm - parts[i].x0_nm), double(parts[k].y0_nm - parts[i].y0_nm));
                if (d < best_d) { best_d = d; nearest = k; }
            }
            m.anchor_part = nearest;
            plan.owner1[i] = nearest;
            plan.shell[i] = 3;
        }
    }

    // ---- PASS 11: ACTIVE GRAPH EDGES (DIRECT BUSES/DIFF PAIRS + POWER STAGES) ----
    for (int ni = 0; ni < nnets; ++ni) {
        const auto& net = board.nets[ni];
        if (is_ground_net(net.name) || net.pins.size() < 2 || net.weight <= 0.0) continue;
        if (!plan.is_power_net[ni] && net.pins.size() <= 20) {
            std::vector<int> arefs;
            for (auto [pid, _] : net.pins)
                if (valid(parts, pid) && is_active[pid] && std::find(arefs.begin(), arefs.end(), pid) == arefs.end())
                    arefs.push_back(pid);
            if (arefs.size() >= 2) {
                const double ew = net.weight / double(arefs.size() - 1);
                for (size_t a = 0; a < arefs.size(); ++a)
                    for (size_t b = a + 1; b < arefs.size(); ++b)
                        add_active_edge(arefs[a], arefs[b], ew);
            }
        } else if (plan.is_power_net[ni]) {
            std::vector<int> srcs, loads;
            for (auto [pid, pdi] : net.pins) {
                if (!valid_pin(board, {pid, pdi}) || !is_active[pid]) continue;
                const bool is_src = (plan.pin_roles[pid][pdi] == 3) || is_conn[pid];
                auto& dst = is_src ? srcs : loads;
                if (std::find(dst.begin(), dst.end(), pid) == dst.end()) dst.push_back(pid);
            }
            if (!srcs.empty() && !loads.empty()) {
                int fanout = 0;
                for (int lr : loads)
                    if (std::find(srcs.begin(), srcs.end(), lr) == srcs.end()) ++fanout;
                if (fanout > 0) {
                    const double pw = std::max(1.5, 8.0 / double(fanout));
                    for (int sr : srcs)
                        for (int lr : loads)
                            if (sr != lr) add_active_edge(sr, lr, pw);
                }
            }
        }
    }

    for (const auto& [ab, w] : edge_acc) {
        plan.active_edges.push_back({ab.first, ab.second, w});
        plan.active_degree[ab.first] += w;
        plan.active_degree[ab.second] += w;
    }

    // ---- PASS 12: PER-IC LOCAL AREA RESERVE (REPLACES VORONOI!) ----
    for (int i = 0; i < n; ++i) {
        const auto& m = plan.parts[i];
        if (m.kind == RelKind::FixedAnchor || m.kind == RelKind::IcCore) continue;
        if (m.priority <= 1 && valid(parts, m.anchor_part))
            plan.local_reserve_mm2[m.anchor_part] += parts[i].court0.area_mm2;
    }

    return plan;
}

ActiveHaloResult compute_active_halo_targets(const BoardData& board,
                                             const StaticEnv& env,
                                             const PinRelationPlan& plan,
                                             uint32_t seed) {
    ActiveHaloResult out;
    const auto& mov = plan.movable_actives;
    const int n = static_cast<int>(mov.size());
    if (n == 0) return out;

    const int stride = env.sat_step > 0 ? std::max(1, int(std::lround(500'000.0 / env.sat_step))) : 2;
    std::vector<XY> free_pts;
    double board_cx = 0.0, board_cy = 0.0;
    if (env.sat_nx > 0 && env.sat_ny > 0 && env.static_grid.size() >= size_t(env.sat_nx) * env.sat_ny) {
        for (int y = 0; y < env.sat_ny; y += stride) {
            for (int x = 0; x < env.sat_nx; x += stride) {
                if (!env.static_grid[size_t(y) * env.sat_nx + x]) {
                    const double px = (env.sat_x0 + (x + 0.5) * env.sat_step) * mm;
                    const double py = (env.sat_y0 + (y + 0.5) * env.sat_step) * mm;
                    free_pts.push_back({px, py});
                    board_cx += px;
                    board_cy += py;
                }
            }
        }
    }
    if (!free_pts.empty()) {
        board_cx /= double(free_pts.size());
        board_cy /= double(free_pts.size());
    } else if (!board.allowed_polys.empty()) {
        const auto& bb = board.allowed_polys.front().bbox;
        board_cx = 0.5 * (bb.x0 + bb.x1) * mm;
        board_cy = 0.5 * (bb.y0 + bb.y1) * mm;
        free_pts.push_back({board_cx, board_cy});
    } else if (!board.edge_polys.empty()) {
        const auto& bb = board.edge_polys.front().bbox;
        board_cx = 0.5 * (bb.x0 + bb.x1) * mm;
        board_cy = 0.5 * (bb.y0 + bb.y1) * mm;
        free_pts.push_back({board_cx, board_cy});
    }

    std::vector<int> idx(board.parts.size(), -1);
    Matrix mat(n, Vec(n + 2, 0.0));
    for (int i = 0; i < n; ++i) {
        idx[mov[i]] = i;
        mat[i][i] += 0.20;
        mat[i][n] += 0.20 * board_cx;
        mat[i][n + 1] += 0.20 * board_cy;
    }
    for (const auto& e : plan.active_edges) {
        if (e.weight <= 0.0) continue;
        const int ia = valid(idx, e.a) ? idx[e.a] : -1;
        const int ib = valid(idx, e.b) ? idx[e.b] : -1;
        if (ia >= 0 && ib >= 0) {
            mat[ia][ia] += e.weight;
            mat[ib][ib] += e.weight;
            mat[ia][ib] -= e.weight;
            mat[ib][ia] -= e.weight;
        } else if (ia >= 0 && valid(board.parts, e.b) && anchor(board.parts[e.b])) {
            const double wf = e.weight * 1.8;
            mat[ia][ia] += wf;
            mat[ia][n] += wf * board.parts[e.b].x0_nm * mm;
            mat[ia][n + 1] += wf * board.parts[e.b].y0_nm * mm;
        } else if (ib >= 0 && valid(board.parts, e.a) && anchor(board.parts[e.a])) {
            const double wf = e.weight * 1.8;
            mat[ib][ib] += wf;
            mat[ib][n] += wf * board.parts[e.a].x0_nm * mm;
            mat[ib][n + 1] += wf * board.parts[e.a].y0_nm * mm;
        }
    }
    solve(mat);

    std::vector<XY> sol(n), cur(n);
    std::vector<double> radii_mm(n);
    for (int i = 0; i < n; ++i) {
        sol[i] = {mat[i][n], mat[i][n + 1]};
        cur[i] = sol[i];
        const int id = mov[i];
        const double res = plan.local_reserve_mm2[id];
        radii_mm[i] = std::max(1.5, 0.62 * std::sqrt(std::max(1.0, board.parts[id].court0.area_mm2 + 0.85 * res)));
    }

    auto project_free = [&](XY p) -> XY {
        if (free_pts.empty()) return p;
        double best = std::numeric_limits<double>::infinity();
        XY best_p = free_pts.front();
        for (const auto& fp : free_pts) {
            const double d2 = distance2(fp, p);
            if (d2 < best) { best = d2; best_p = fp; }
        }
        return best_p;
    };

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(-0.35, 0.35);
    std::uniform_real_distribution<double> ang_dist(0.0, 2.0 * PI);
    for (int i = 0; i < n; ++i) {
        cur[i].x += jitter(rng);
        cur[i].y += jitter(rng);
        cur[i] = project_free(cur[i]);
    }

    for (int it = 0; it < 16; ++it) {
        std::vector<XY> rep(n);
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const double dx = cur[i].x - cur[j].x;
                const double dy = cur[i].y - cur[j].y;
                const double dist = std::hypot(dx, dy);
                const double min_sep = radii_mm[i] + radii_mm[j];
                if (dist < min_sep) {
                    double ux, uy;
                    if (dist < 1e-4) {
                        const double a = ang_dist(rng);
                        ux = std::cos(a);
                        uy = std::sin(a);
                    } else {
                        ux = dx / dist;
                        uy = dy / dist;
                    }
                    const double push = 0.35 * (min_sep - dist);
                    rep[i].x += ux * push;
                    rep[i].y += uy * push;
                    rep[j].x -= ux * push;
                    rep[j].y -= uy * push;
                }
            }
        }
        const double pull = it < 11 ? 0.25 : 0.45;
        for (int i = 0; i < n; ++i) {
            cur[i] = project_free({
                (1.0 - pull) * (cur[i].x + rep[i].x) + pull * sol[i].x,
                (1.0 - pull) * (cur[i].y + rep[i].y) + pull * sol[i].y,
            });
        }
    }

    out.cx_nm.resize(n);
    out.cy_nm.resize(n);
    out.halo_r_mm = radii_mm;
    out.reserve_mm2.resize(n);
    for (int i = 0; i < n; ++i) {
        out.cx_nm[i] = cur[i].x * NM;
        out.cy_nm[i] = cur[i].y * NM;
        out.reserve_mm2[i] = plan.local_reserve_mm2[mov[i]];
    }
    return out;
}

namespace {
struct Wire {
    XY a, b;
    double source_angle, target_angle, weight;
    int net;
};

bool crosses(const Wire& x, const Wire& y) {
    if (x.net == y.net) return false;
    auto side = [](const Wire& w, XY p) {
        return (w.b.x - w.a.x) * (p.y - w.a.y) - (w.b.y - w.a.y) * (p.x - w.a.x);
    };
    return side(x, y.a) * side(x, y.b) < 0 && side(y, x.a) * side(y, x.b) < 0;
}

double cyclic_cost(std::vector<Wire>& wires) {
    const int n = static_cast<int>(wires.size());
    if (n < 3) return 0.0;
    std::sort(wires.begin(), wires.end(), [](const Wire& a, const Wire& b) {
        if (a.source_angle != b.source_angle) return a.source_angle < b.source_angle;
        return a.target_angle < b.target_angle;
    });
    std::vector<int> targets(n);
    std::iota(targets.begin(), targets.end(), 0);
    std::sort(targets.begin(), targets.end(), [&](int i, int j) {
        const double a = wires[i].target_angle, b = wires[j].target_angle;
        return a == b ? i < j : a < b;
    });
    Vec votes(n);
    for (int i = 0; i < n; ++i) votes[(i + n - targets[i]) % n] += wires[targets[i]].weight;
    double best = std::numeric_limits<double>::infinity();
    for (int shift = 0; shift < n; ++shift) {
        double cost = 0.0;
        for (int k = 0; k < n; ++k) {
            const int d = std::abs(k - shift);
            cost += votes[k] * std::min(d, n - d);
        }
        best = std::min(best, cost);
    }
    return best / n;
}
} // namespace

double score_active_dps_pose(const BoardData& board,
                             const PinRelationPlan& plan,
                             const std::vector<Pose>& poses,
                             const std::vector<uint8_t>& is_placed,
                             const std::vector<std::pair<double, double>>& macro_xy_nm,
                             int active_id,
                             const Pose& cand_pose) {
    if (!valid(board.parts, active_id)) return std::numeric_limits<double>::infinity();
    const auto& part = board.parts[active_id];
    const auto& box = part.court0.bbox;
    Pt origin = transform_pt(std::midpoint(box.x0, box.x1), std::midpoint(box.y0, box.y1),
                             part.x0_nm, part.y0_nm, part.ang0_deg,
                             cand_pose.x_nm, cand_pose.y_nm, cand_pose.ang_deg);
    if (box.x0 == box.x1 && box.y0 == box.y1) origin = {cand_pose.x_nm, cand_pose.y_nm};
    auto relative = [&](double x, double y) { return XY{(x - origin.x) * mm, (y - origin.y) * mm}; };

    const auto& mov = plan.movable_actives;
    auto macro_xy_for = [&](int pid) -> std::pair<bool, XY> {
        auto it = std::find(mov.begin(), mov.end(), pid);
        if (it == mov.end()) return {false, {}};
        const int k = int(it - mov.begin());
        if (!valid(macro_xy_nm, k)) return {false, {}};
        auto [x, y] = macro_xy_nm[k];
        if (!std::isfinite(x) || !std::isfinite(y)) return {false, {}};
        return {true, relative(x, y)};
    };

    std::vector<Wire> wires;
    wires.reserve(part.pads.size() + 8);
    double cost = 0.0;

    auto add_wire = [&](XY a, XY b, double w, int net_id) {
        const double angle = std::atan2(a.y, a.x);
        const double theta = std::atan2(b.y, b.x);
        cost += 0.15 * w * std::sqrt(distance2(a, b));
        if ((a.x || a.y) && (b.x || b.y)) cost += 0.48 * w * (1.0 - std::cos(theta - angle));
        const Wire wire{a, b, angle, theta, w, net_id};
        for (const auto& prev : wires)
            if (crosses(prev, wire)) cost += 2.8;
        wires.push_back(wire);
    };

    for (const auto& net : board.nets) {
        if (!local_net(net)) continue;
        for (auto pin : net.pins) {
            if (pin.first != active_id || !valid_pin(board, pin)) continue;
            const Pt p = part_pad_xy_at(part, part.pads[pin.second], cand_pose);
            const XY a = relative(p.x, p.y);
            for (auto peer : net.pins) {
                const int j = peer.first;
                if (j == active_id || !valid_pin(board, peer)) continue;
                const auto& other = board.parts[j];
                double w = net.weight / double(net.pins.size() - 1);
                const bool placed = valid(poses, j) && valid(is_placed, j) && is_placed[j];
                if (placed || anchor(other)) {
                    const auto& pad = other.pads[peer.second];
                    const Pt q = placed ? part_pad_xy_at(other, pad, poses[j]) : Pt{pad.x0_nm, pad.y0_nm};
                    add_wire(a, relative(q.x, q.y), w * (anchor(other) ? 1.7 : 1.2), net.id);
                } else {
                    int target_act = j;
                    double mult = 0.65;
                    auto [ok, bxy] = macro_xy_for(target_act);
                    if (!ok && valid(plan.owner1, j) && plan.owner1[j] >= 0 && plan.owner1[j] != active_id) {
                        target_act = plan.owner1[j];
                        mult = 0.45;
                        const auto& op = board.parts[target_act];
                        const bool o_placed = valid(poses, target_act) && valid(is_placed, target_act) && is_placed[target_act];
                        if (o_placed || anchor(op)) {
                            const Pt q = o_placed ? Pt{poses[target_act].x_nm, poses[target_act].y_nm} : Pt{op.x0_nm, op.y0_nm};
                            add_wire(a, relative(q.x, q.y), w * (anchor(op) ? 0.85 : 0.55), net.id);
                            continue;
                        }
                        std::tie(ok, bxy) = macro_xy_for(target_act);
                    }
                    if (ok) add_wire(a, bxy, w * mult, net.id);
                }
            }
        }
    }

    if (valid(plan.indirect_links, active_id)) {
        int fake_net = -1000;
        for (const auto& il : plan.indirect_links[active_id]) {
            if (!valid_pin(board, {active_id, il.my_pad}) || !valid_pin(board, {il.peer_part, il.peer_pad}))
                continue;
            const Pt p = part_pad_xy_at(part, part.pads[il.my_pad], cand_pose);
            const XY a = relative(p.x, p.y);
            const int j = il.peer_part;
            const auto& other = board.parts[j];
            const bool placed = valid(poses, j) && valid(is_placed, j) && is_placed[j];
            if (placed || anchor(other)) {
                const Pt q = placed ? part_pad_xy_at(other, other.pads[il.peer_pad], poses[j])
                                    : Pt{other.pads[il.peer_pad].x0_nm, other.pads[il.peer_pad].y0_nm};
                add_wire(a, relative(q.x, q.y), il.weight * 0.9, --fake_net);
            } else {
                auto [ok, bxy] = macro_xy_for(j);
                if (ok) add_wire(a, bxy, il.weight * 0.5, --fake_net);
            }
        }
    }

    return cost + 2.1 * cyclic_cost(wires);
}

std::vector<float> compute_signal_porosity_field(const BoardData& board,
                                                 const StaticEnv& env,
                                                 const PinRelationPlan& plan,
                                                 const std::vector<Pose>& poses,
                                                 const std::vector<uint8_t>& is_placed,
                                                 double strength) {
    const int nx = env.sat_nx, ny = env.sat_ny;
    if (nx <= 0 || ny <= 0) return {};
    std::vector<float> field(size_t(nx) * ny, 0.0f);
    if (!(strength > 0.0) || env.sat_step <= 0) return field;

    const double step = env.sat_step * mm;
    auto clip = [](double x, int limit) { return int(std::clamp(x, 0.0, double(limit))); };

    for (int i = 0; i < static_cast<int>(board.parts.size()); ++i) {
        const auto& part = board.parts[i];
        if (opposite(part) || part.pads.size() < 8 || !valid(is_placed, i) || !is_placed[i] || !valid(poses, i))
            continue;
        const bool is_fine = fine_pitch_standoff_nm(part, board.gap_nm) > board.gap_nm + 50'000;
        const double fine_boost = is_fine ? 1.35 : 1.0;
        const double depth = 0.85 * fine_boost;
        const double width = 0.72;
        const double radius = std::hypot(depth, width) / step;
        const auto& box = part.court0.bbox;
        const auto& q = poses[i];
        const double angle = (part.ang0_deg - q.ang_deg) * PI / 180.0;
        const double c = std::cos(angle), s = std::sin(angle);
        const XY normal[] = {{s, -c}, {-s, c}, {c, s}, {-c, -s}};

        for (size_t j = 0; j < part.pads.size(); ++j) {
            const auto& pad = part.pads[j];
            if (is_ground_net(pad.net_name)) continue;
            if (valid(plan.exempt_porosity_pins, i) && j < plan.exempt_porosity_pins[i].size() &&
                plan.exempt_porosity_pins[i][j])
                continue;
            if (valid(plan.pin_roles, i) && j < plan.pin_roles[i].size()) {
                const uint8_t r = plan.pin_roles[i][j];
                if (r == 1 || r == 2 || r == 3) continue;
            }
            const int side = edge_of(part, pad);
            Pt point{pad.x0_nm, pad.y0_nm};
            if (side < 2) point.y = side ? box.y1 : box.y0;
            else point.x = side == 2 ? box.x1 : box.x0;
            point = transform_pt(point.x, point.y, part.x0_nm, part.y0_nm, part.ang0_deg,
                                 q.x_nm, q.y_nm, q.ang_deg);
            const double px = (double(point.x) - env.sat_x0) / env.sat_step;
            const double py = (double(point.y) - env.sat_y0) / env.sat_step;
            const auto [ux, uy] = normal[side];
            const int x0 = clip(px - radius, nx), x1 = clip(px + radius + 1, nx);
            const int y0 = clip(py - radius, ny), y1 = clip(py + radius + 1, ny);
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    const double dx = (x + 0.5 - px) * step, dy = (y + 0.5 - py) * step;
                    const double d = dx * ux + dy * uy, along = std::abs(dx * uy - dy * ux);
                    if (d < 0.0 || d >= depth || along >= width) continue;
                    const size_t idx_g = size_t(y) * nx + x;
                    if (idx_g < env.static_grid.size() && env.static_grid[idx_g]) continue;
                    const double density = 0.65 * strength * fine_boost * (1.0 - d / depth) * (1.0 - along / width);
                    field[idx_g] = static_cast<float>(std::min(1.2, double(field[idx_g]) + density));
                }
            }
        }
    }
    return field;
}

} // namespace slime
