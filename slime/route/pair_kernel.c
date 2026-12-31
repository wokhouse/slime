// Coupled-pose differential-pair A* kernel over windowed (layer, x, y, dir, hand) state.
// Compiled alongside kernel.c into libslime_route.so.
//
// Move kinds encoded in output stride-6 tuples [li, x, y, dir, hand, move_kind]:
//   0 = MOVE_START
//   1 = MOVE_STRAIGHT  (1 grid step along dir)
//   2 = MOVE_TURN_L    (+45 deg turn + forced K_turn miter-safe straight steps)
//   3 = MOVE_TURN_R    (-45 deg turn + forced K_turn miter-safe straight steps)
//   4 = MOVE_VIA       (anisotropic twin-via layer transition + K_via straight steps, same hand)
//   5 = MOVE_TWIST     (staggered 2-via layer transition flipping Z_2 hand + K_via exit steps)
#include "kernel_internal.h"

#define DP_MOVE_START    0
#define DP_MOVE_STRAIGHT 1
#define DP_MOVE_TURN_L   2
#define DP_MOVE_TURN_R   3
#define DP_MOVE_VIA      4
#define DP_MOVE_TWIST    5

#define DP_MAX_STATES 24000000

static const int DP_DX[8] = { 1,  1,  0, -1, -1, -1,  0,  1 };
static const int DP_DY[8] = { 0,  1,  1,  1,  0, -1, -1, -1 };
static const float DP_STEP_LEN[8] = {
    1.0f, 1.41421356f, 1.0f, 1.41421356f,
    1.0f, 1.41421356f, 1.0f, 1.41421356f
};
// Unit perpendicular vector (-dy, dx) / |d| for each heading dir in 0..7
static const float DP_NX[8] = {
     0.0f, -0.70710678f, -1.0f, -0.70710678f,
     0.0f,  0.70710678f,  1.0f,  0.70710678f
};
static const float DP_NY[8] = {
     1.0f,  0.70710678f,  0.0f, -0.70710678f,
    -1.0f, -0.70710678f,  0.0f,  0.70710678f
};

typedef struct {
    int state;
    float g;
    float f;
} PairHeapEntry;

typedef struct {
    PairHeapEntry *data;
    int len;
    int cap;
} PairHeap;

static int ph_push(PairHeap *h, int state, float g, float f) {
    if (h->len >= h->cap) {
        int ncap = h->cap ? h->cap * 2 : 4096;
        PairHeapEntry *nd = (PairHeapEntry *)realloc(h->data, (size_t)ncap * sizeof(PairHeapEntry));
        if (!nd) return 0;
        h->data = nd;
        h->cap = ncap;
    }
    int i = h->len++;
    while (i > 0) {
        int par = (i - 1) >> 1;
        if (h->data[par].f <= f) break;
        h->data[i] = h->data[par];
        i = par;
    }
    h->data[i].state = state;
    h->data[i].g = g;
    h->data[i].f = f;
    return 1;
}

static PairHeapEntry ph_pop(PairHeap *h) {
    PairHeapEntry top = h->data[0];
    PairHeapEntry last = h->data[--h->len];
    int i = 0;
    int half = h->len >> 1;
    while (i < half) {
        int c = (i << 1) + 1;
        int r = c + 1;
        if (r < h->len && h->data[r].f < h->data[c].f) c = r;
        if (last.f <= h->data[c].f) break;
        h->data[i] = h->data[c];
        i = c;
    }
    if (h->len > 0) h->data[i] = last;
    return top;
}

// Check a single continuous grid point (fx, fy) on layer li for track width class w_idx.
// Checks 1-2 nearest cells along any fractional axis to prevent half-cell obstacle grazing on diagonals.
// Returns 0 if blocked by a hard wall/foreign pad, else 1 and adds congestion cost to *out_cost.
static inline int check_leg_point(
    const Router *rt,
    int li,
    float fx,
    float fy,
    int w_idx,
    int net_id,
    float present_fac,
    float *out_cost
) {
    int ix0 = (int)floorf(fx);
    int iy0 = (int)floorf(fy);
    float rx = fx - (float)ix0;
    float ry = fy - (float)iy0;
    int xs[2], ys[2];
    int nx_c = 1, ny_c = 1;
    if (rx < 0.22f) {
        xs[0] = ix0;
    } else if (rx > 0.78f) {
        xs[0] = ix0 + 1;
    } else {
        xs[0] = ix0;
        xs[1] = ix0 + 1;
        nx_c = 2;
    }
    if (ry < 0.22f) {
        ys[0] = iy0;
    } else if (ry > 0.78f) {
        ys[0] = iy0 + 1;
    } else {
        ys[0] = iy0;
        ys[1] = iy0 + 1;
        ny_c = 2;
    }

    const int W = rt->W;
    const int H = rt->H;
    const int M = rt->M;
    const int N = rt->N;
    const int base_w = w_idx * M + li * N;
    const int base_h = li * N;
    float max_pen = 0.0f;

    for (int a = 0; a < ny_c; a++) {
        int gy = ys[a];
        if (gy <= 1 || gy >= H - 2) return 0;
        for (int b = 0; b < nx_c; b++) {
            int gx = xs[b];
            if (gx <= 1 || gx >= W - 2) return 0;
            int idx_w = base_w + gy * W + gx;
            int16_t fv = rt->fixed[idx_w];
            if (fv != 0 && fv != net_id) return 0;
            int32_t ov = rt->occ[idx_w];
            if (ov > 0) {
                float pen = present_fac * (float)ov + rt->hist[base_h + gy * W + gx];
                if (pen > max_pen) max_pen = pen;
            }
        }
    }
    *out_cost += max_pen;
    return 1;
}

// Check a single continuous via point (fx, fy) on via plane 0.
static inline int check_via_point(
    const Router *rt,
    float fx,
    float fy,
    int net_id,
    float present_fac,
    float *out_cost
) {
    int gx = (int)floorf(fx + 0.5f);
    int gy = (int)floorf(fy + 0.5f);
    if (gx <= 2 || gx >= rt->W - 3 || gy <= 2 || gy >= rt->H - 3) return 0;
    int off = gy * rt->W + gx;
    const int16_t *fvia = rt->fixed_via ? rt->fixed_via : (rt->fixed + (size_t)rt->K * (size_t)rt->M);
    int16_t fv = fvia[off];
    if (fv != 0 && fv != net_id) return 0;
    int32_t ov = rt->occ_via[off];
    if (ov > 0) {
        *out_cost += present_fac * (float)ov + rt->vhist[off];
    }
    return 1;
}

// Validate both offset tracks + centerline anti-straddle at grid pose (li, x, y, dir, hand).
static inline int check_pair_pose(
    const Router *rt,
    int li,
    int x,
    int y,
    int dir,
    int hand,
    int w_idx,
    int p_nid,
    int n_nid,
    float half_off_cells,
    float present_fac,
    float *out_cost
) {
    if (x <= 1 || x >= rt->W - 2 || y <= 1 || y >= rt->H - 2) return 0;
    // Prevent pair from straddling a foreign hard wall or pad right between P and N
    int16_t cf = rt->fixed[li * rt->N + y * rt->W + x];
    if (cf != 0 && cf != p_nid && cf != n_nid) return 0;

    float sgn = (hand == 0) ? 1.0f : -1.0f;
    float ox = sgn * half_off_cells * DP_NX[dir];
    float oy = sgn * half_off_cells * DP_NY[dir];
    float leg_pen = 0.0f;
    if (!check_leg_point(rt, li, (float)x + ox, (float)y + oy, w_idx, p_nid, present_fac, &leg_pen)) return 0;
    if (!check_leg_point(rt, li, (float)x - ox, (float)y - oy, w_idx, n_nid, present_fac, &leg_pen)) return 0;
    *out_cost += leg_pen;
    return 1;
}

static inline float octile_dist(int dx, int dy) {
    int adx = dx < 0 ? -dx : dx;
    int ady = dy < 0 ? -dy : dy;
    int mn = adx < ady ? adx : ady;
    int mx = adx > ady ? adx : ady;
    return (float)mx + 0.41421356f * (float)mn;
}

static inline int dir_diff(int a, int b) {
    int d = (a - b) & 7;
    return d <= 4 ? d : (8 - d);
}

static int dp_ensure_workspace(Router *rt, int S) {
    if (S <= rt->dp_cap) return 1;
    int ncap = rt->dp_cap ? rt->dp_cap : 65536;
    while (ncap < S) {
        if (ncap > DP_MAX_STATES / 2) {
            ncap = S;
            break;
        }
        ncap *= 2;
    }
    if (ncap > DP_MAX_STATES) ncap = S;
    float *ng = (float *)malloc((size_t)ncap * sizeof(float));
    int32_t *np = (int32_t *)malloc((size_t)ncap * sizeof(int32_t));
    int32_t *ns = (int32_t *)calloc((size_t)ncap, sizeof(int32_t));
    int32_t *nc = (int32_t *)calloc((size_t)ncap, sizeof(int32_t));
    uint8_t *nm = (uint8_t *)malloc((size_t)ncap * sizeof(uint8_t));
    if (!ng || !np || !ns || !nc || !nm) {
        free(ng); free(np); free(ns); free(nc); free(nm);
        return 0;
    }
    free(rt->dp_g); free(rt->dp_parent); free(rt->dp_seen); free(rt->dp_closed); free(rt->dp_mv);
    rt->dp_g = ng;
    rt->dp_parent = np;
    rt->dp_seen = ns;
    rt->dp_closed = nc;
    rt->dp_mv = nm;
    rt->dp_cap = ncap;
    rt->dp_stamp = 1;
    return 1;
}

// Exported coupled-pose differential pair router (stamp-reused workspace, O(1) target heuristic).
// starts: n_starts * 5 int32s: [li, x, y, dir, hand]
// targets: n_targets * 5 int32s: [li, x, y, dir, hand] (dir < 0 => any dir; hand < 0 => any hand)
// out_poses: max_out * 6 int32s: [li, x, y, dir, hand, move_kind] ordered start -> goal.
// Returns number of poses written (>= 2 on success), 0 if no route found, -1 on invalid args / OOM.
int rt_route_pair_pose(
    Router *rt,
    int p_net_id,
    int n_net_id,
    int w_idx,
    int half_off_um,
    int via_half_sep_um,
    const int32_t *starts,
    int n_starts,
    const int32_t *targets,
    int n_targets,
    uint32_t layer_mask,
    float present_fac,
    const float *layer_costs,
    float via_cost,
    float twist_cost,
    float turn_cost,
    const float *guide_cost,
    const int32_t *bbox4,
    int guide_is_windowed,
    int max_expansions,
    int pad_cells,
    int goal_tol_cells,
    int32_t *out_poses,
    int max_out
) {
    if (!rt || !starts || !targets || !layer_costs || !out_poses) return -1;
    if (n_starts <= 0 || n_targets <= 0 || max_out < 2) return -1;
    if (w_idx < 0 || w_idx >= rt->K || p_net_id <= 0 || n_net_id <= 0) return -1;
    if (half_off_um <= 0 || via_half_sep_um <= 0 || rt->step_um <= 0) return -1;

    const int W = rt->W;
    const int H = rt->H;
    const int L = rt->L;
    const int N = rt->N;
    const float step_um_f = (float)rt->step_um;
    const float half_off_cells = (float)half_off_um / step_um_f;
    const float via_half_sep_cells = (float)via_half_sep_um / step_um_f;

    // Miter-safe forced straight steps after a +/-45 deg turn: K * step >= 2 * off * tan(22.5) + w
    int k_turn = (int)ceilf((2.0f * (float)half_off_um * 0.41421356f + (float)rt->step_um) / step_um_f);
    if (k_turn < 2) k_turn = 2;
    if (k_turn > 6) k_turn = 6;

    // Minimum straight clearance run after a twin-via transition before turning or another via (clears via_to_via!)
    int k_via = (int)ceilf((2.05f * (float)via_half_sep_um) / step_um_f);
    if (k_via < 3) k_via = 3;
    if (k_via > 14) k_via = 14;

    // Stagger distance along tangent for same-side native kTwist polarity flip
    int stag_cells = (int)ceilf((2.1f * (float)via_half_sep_um) / step_um_f);
    if (stag_cells < 3) stag_cells = 3;
    if (stag_cells > 16) stag_cells = 16;

    // Compute windowed bounding box around all starts and targets
    int min_x = W - 1, max_x = 0, min_y = H - 1, max_y = 0;
    for (int i = 0; i < n_starts; i++) {
        int sx = starts[i * 5 + 1];
        int sy = starts[i * 5 + 2];
        if (sx < min_x) min_x = sx;
        if (sx > max_x) max_x = sx;
        if (sy < min_y) min_y = sy;
        if (sy > max_y) max_y = sy;
    }
    for (int i = 0; i < n_targets; i++) {
        int tx = targets[i * 5 + 1];
        int ty = targets[i * 5 + 2];
        if (tx < min_x) min_x = tx;
        if (tx > max_x) max_x = tx;
        if (ty < min_y) min_y = ty;
        if (ty > max_y) max_y = ty;
    }
    if (pad_cells < 8) pad_cells = 8;
    int bx0, bx1, by0, by1;
    if (bbox4 != NULL && guide_is_windowed) {
        // Exact caller-supplied window matching guide_cost[L * bH * bW]
        bx0 = bbox4[0];
        by0 = bbox4[1];
        bx1 = bbox4[2];
        by1 = bbox4[3];
        if (bx0 < 1) bx0 = 1;
        if (by0 < 1) by0 = 1;
        if (bx1 > W - 2) bx1 = W - 2;
        if (by1 > H - 2) by1 = H - 2;
        if (bx0 > bx1 || by0 > by1) return 0;
    } else {
        bx0 = min_x - pad_cells;
        bx1 = max_x + pad_cells;
        by0 = min_y - pad_cells;
        by1 = max_y + pad_cells;
        if (bbox4 != NULL) {
            if (bbox4[0] < bx0) bx0 = bbox4[0];
            if (bbox4[1] < by0) by0 = bbox4[1];
            if (bbox4[2] > bx1) bx1 = bbox4[2];
            if (bbox4[3] > by1) by1 = bbox4[3];
        }
        if (bx0 < 1) bx0 = 1;
        if (by0 < 1) by0 = 1;
        if (bx1 > W - 2) bx1 = W - 2;
        if (by1 > H - 2) by1 = H - 2;
    }
    int bW = bx1 - bx0 + 1;
    int bH = by1 - by0 + 1;

    // Trim padding if workspace would exceed DP_MAX_STATES (only when not using caller's exact windowed guide!)
    while (!guide_is_windowed && (long long)L * (long long)bH * (long long)bW * 16LL > (long long)DP_MAX_STATES && pad_cells > 6) {
        pad_cells = (pad_cells * 3) / 4;
        bx0 = min_x - pad_cells; if (bx0 < 1) bx0 = 1;
        bx1 = max_x + pad_cells; if (bx1 > W - 2) bx1 = W - 2;
        by0 = min_y - pad_cells; if (by0 < 1) by0 = 1;
        by1 = max_y + pad_cells; if (by1 > H - 2) by1 = H - 2;
        bW = bx1 - bx0 + 1;
        bH = by1 - by0 + 1;
    }
    long long S_ll = (long long)L * (long long)bH * (long long)bW * 16LL;
    if (S_ll <= 0 || S_ll > (long long)DP_MAX_STATES) return 0;
    const int S = (int)S_ll;
    const int bN = bW * bH;
    const int plane_stride = bH * bW * 16;
    const int row_stride = bW * 16;
    #define GUIDE_AT(li_, gx_, gy_) ( \
        !guide_cost ? 1.0f : ( \
            guide_is_windowed \
                ? guide_cost[(li_) * bN + ((gy_) - by0) * bW + ((gx_) - bx0)] \
                : guide_cost[(li_) * N + (gy_) * W + (gx_)] \
        ) \
    )

    if (!dp_ensure_workspace(rt, S)) return -1;
    if (rt->dp_stamp >= INT32_MAX - 2) {
        memset(rt->dp_seen, 0, (size_t)rt->dp_cap * sizeof(int32_t));
        memset(rt->dp_closed, 0, (size_t)rt->dp_cap * sizeof(int32_t));
        rt->dp_stamp = 1;
    }
    const int32_t stamp = ++rt->dp_stamp;
    float *restrict g_cost = rt->dp_g;
    int32_t *restrict parent = rt->dp_parent;
    int32_t *restrict seen = rt->dp_seen;
    int32_t *restrict closed = rt->dp_closed;
    uint8_t *restrict mv_kind = rt->dp_mv;
    PairHeap heap = { (PairHeapEntry *)rt->dp_heap, 0, rt->dp_heap_cap };

    // Precompute O(1) admissible target bbox + layer/hand masks (avoids 72x inner-loop scan!)
    int t_xmin = W - 1, t_xmax = 0, t_ymin = H - 1, t_ymax = 0;
    uint32_t t_lmask = 0u;
    int t_hmask = 0;
    for (int t = 0; t < n_targets; t++) {
        int tli = targets[t * 5 + 0];
        int tx  = targets[t * 5 + 1];
        int ty  = targets[t * 5 + 2];
        int th  = targets[t * 5 + 4];
        if (tx < t_xmin) t_xmin = tx;
        if (tx > t_xmax) t_xmax = tx;
        if (ty < t_ymin) t_ymin = ty;
        if (ty > t_ymax) t_ymax = ty;
        if (tli >= 0 && tli < 31) t_lmask |= (1u << tli);
        if (th < 0) t_hmask |= 3;
        else t_hmask |= (1 << (th & 1));
    }

    float min_lc = 1e9f;
    for (int l = 0; l < L; l++) {
        if ((layer_mask & (1u << l)) && layer_costs[l] < min_lc) min_lc = layer_costs[l];
    }
    if (min_lc > 1e8f) min_lc = 0.0f;
    const float h_scale = 1.0f + min_lc;

    #define PACK_STATE(li_, x_, y_, d_, h_) \
        ((li_) * plane_stride + ((y_) - by0) * row_stride + ((x_) - bx0) * 16 + ((d_) << 1) + (h_))

    #define FAST_HEUR(li_, x_, y_, h_) ( \
        octile_dist(((x_) < t_xmin ? (t_xmin - (x_)) : ((x_) > t_xmax ? ((x_) - t_xmax) : 0)), \
                    ((y_) < t_ymin ? (t_ymin - (y_)) : ((y_) > t_ymax ? ((y_) - t_ymax) : 0))) * h_scale \
        + ((t_lmask & (1u << (li_))) ? 0.0f : via_cost) \
        + ((t_hmask & (1 << (h_))) ? 0.0f : (0.5f * twist_cost)) \
    )

    // Seed all legal start poses
    int seeded = 0;
    for (int i = 0; i < n_starts; i++) {
        int sli = starts[i * 5 + 0];
        int sx  = starts[i * 5 + 1];
        int sy  = starts[i * 5 + 2];
        int sd  = starts[i * 5 + 3] & 7;
        int sh  = starts[i * 5 + 4] & 1;
        if (sli < 0 || sli >= L || !(layer_mask & (1u << sli))) continue;
        if (sx < bx0 || sx > bx1 || sy < by0 || sy > by1) continue;
        float scost = 0.0f;
        if (!check_pair_pose(rt, sli, sx, sy, sd, sh, w_idx, p_net_id, n_net_id, half_off_cells, present_fac, &scost)) {
            continue;
        }
        int st = PACK_STATE(sli, sx, sy, sd, sh);
        if (seen[st] != stamp || scost < g_cost[st]) {
            seen[st] = stamp;
            g_cost[st] = scost;
            parent[st] = -1;
            mv_kind[st] = DP_MOVE_START;
            float hh = FAST_HEUR(sli, sx, sy, sh);
            if (!ph_push(&heap, st, scost, scost + hh)) {
                rt->dp_heap = heap.data; rt->dp_heap_cap = heap.cap;
                return -1;
            }
            seeded++;
        }
    }

    if (seeded == 0) {
        rt->dp_heap = heap.data; rt->dp_heap_cap = heap.cap;
        return 0;
    }

    if (max_expansions <= 0) max_expansions = 250000;
    if (goal_tol_cells < 0) goal_tol_cells = 0;

    int goal_state = -1;
    int expansions = 0;

    while (heap.len > 0 && expansions < max_expansions) {
        PairHeapEntry cur = ph_pop(&heap);
        int st = cur.state;
        if (closed[st] == stamp) continue;
        closed[st] = stamp;
        expansions++;

        int rem = st;
        int li = rem / plane_stride; rem -= li * plane_stride;
        int ly = rem / row_stride;   rem -= ly * row_stride;
        int lx = rem >> 4;
        int dh = rem & 15;
        int dir = dh >> 1;
        int hand = dh & 1;
        int x = bx0 + lx;
        int y = by0 + ly;

        // Fast bbox filter before scanning individual target poses
        int hit_goal = 0;
        if ((t_lmask & (1u << li)) && (t_hmask & (1 << hand)) &&
            x >= t_xmin - goal_tol_cells && x <= t_xmax + goal_tol_cells &&
            y >= t_ymin - goal_tol_cells && y <= t_ymax + goal_tol_cells) {
            for (int t = 0; t < n_targets; t++) {
                int tli = targets[t * 5 + 0];
                int tx  = targets[t * 5 + 1];
                int ty  = targets[t * 5 + 2];
                int td  = targets[t * 5 + 3];
                int th  = targets[t * 5 + 4];
                if (tli != li) continue;
                if (th >= 0 && th != hand) continue;
                int adx = x > tx ? (x - tx) : (tx - x);
                int ady = y > ty ? (y - ty) : (ty - y);
                if (adx <= goal_tol_cells && ady <= goal_tol_cells) {
                    if (td < 0 || dir_diff(dir, td) <= 1) {
                        hit_goal = 1;
                        break;
                    }
                }
            }
        }
        if (hit_goal) {
            goal_state = st;
            break;
        }

        const float base_g = cur.g;
        const float lmul = 1.0f + layer_costs[li];

        #define RELAX_STATE(nli_, nx_, ny_, nd_, nh_, ng_, mvk_) do { \
            int nst_ = PACK_STATE((nli_), (nx_), (ny_), (nd_), (nh_)); \
            if (closed[nst_] != stamp && (seen[nst_] != stamp || (ng_) < g_cost[nst_])) { \
                seen[nst_] = stamp; \
                g_cost[nst_] = (ng_); \
                parent[nst_] = st; \
                mv_kind[nst_] = (uint8_t)(mvk_); \
                float bh_ = FAST_HEUR((nli_), (nx_), (ny_), (nh_)); \
                if (!ph_push(&heap, nst_, (ng_), (ng_) + 1.35f * bh_)) { \
                    rt->dp_heap = heap.data; rt->dp_heap_cap = heap.cap; \
                    return -1; \
                } \
            } \
        } while (0)

        // Move 1: Straight 1 step along dir
        {
            int nx = x + DP_DX[dir];
            int ny = y + DP_DY[dir];
            if (nx >= bx0 && nx <= bx1 && ny >= by0 && ny <= by1) {
                float pen = 0.0f;
                if (check_pair_pose(rt, li, nx, ny, dir, hand, w_idx, p_net_id, n_net_id, half_off_cells, present_fac, &pen)) {
                    float gm = GUIDE_AT(li, nx, ny);
                    float ng = base_g + DP_STEP_LEN[dir] * lmul * gm + pen;
                    RELAX_STATE(li, nx, ny, dir, hand, ng, DP_MOVE_STRAIGHT);
                }
            }
        }

        // Move 2 & 3: +/- 45 deg turn + forced K_turn miter-safe straight steps
        for (int turn_i = 0; turn_i < 2; turn_i++) {
            int ndir = (dir + (turn_i == 0 ? 1 : 7)) & 7;
            int ex = x + k_turn * DP_DX[ndir];
            int ey = y + k_turn * DP_DY[ndir];
            if (ex < bx0 || ex > bx1 || ey < by0 || ey > by1) continue;
            float pen = 0.0f;
            float gsum = 0.0f;
            int ok_t = 1;
            for (int k = 1; k <= k_turn; k++) {
                int cx = x + k * DP_DX[ndir];
                int cy = y + k * DP_DY[ndir];
                if (!check_pair_pose(rt, li, cx, cy, ndir, hand, w_idx, p_net_id, n_net_id, half_off_cells, present_fac, &pen)) {
                    ok_t = 0;
                    break;
                }
                float gm = GUIDE_AT(li, cx, cy);
                gsum += DP_STEP_LEN[ndir] * lmul * gm;
            }
            if (ok_t) {
                float ng = base_g + gsum + turn_cost + pen;
                RELAX_STATE(li, ex, ey, ndir, hand, ng, turn_i == 0 ? DP_MOVE_TURN_L : DP_MOVE_TURN_R);
            }
        }

        // Move 4 & 5: Multi-layer anisotropic twin-via (MOVE_VIA) and native Z_2 kTwist (MOVE_TWIST)
        if (L >= 2) {
            float sgn = (hand == 0) ? 1.0f : -1.0f;
            // 4a. Perpendicular twin-via pair (same hand)
            int ex_v = x + k_via * DP_DX[dir];
            int ey_v = y + k_via * DP_DY[dir];
            if (ex_v >= bx0 && ex_v <= bx1 && ey_v >= by0 && ey_v <= by1) {
                float vpx = (float)x + sgn * via_half_sep_cells * DP_NX[dir];
                float vpy = (float)y + sgn * via_half_sep_cells * DP_NY[dir];
                float vnx = (float)x - sgn * via_half_sep_cells * DP_NX[dir];
                float vny = (float)y - sgn * via_half_sep_cells * DP_NY[dir];
                float vpen = 0.0f;
                if (check_via_point(rt, vpx, vpy, p_net_id, present_fac, &vpen) &&
                    check_via_point(rt, vnx, vny, n_net_id, present_fac, &vpen)) {
                    for (int lj = 0; lj < L; lj++) {
                        if (lj == li || !(layer_mask & (1u << lj))) continue;
                        float pen_j = vpen;
                        float gsum_j = 0.0f;
                        float lmul_j = 1.0f + layer_costs[lj];
                        int ok_j = 1;
                        for (int k = 1; k <= k_via; k++) {
                            int cx = x + k * DP_DX[dir];
                            int cy = y + k * DP_DY[dir];
                            if (!check_pair_pose(rt, lj, cx, cy, dir, hand, w_idx, p_net_id, n_net_id, half_off_cells, present_fac, &pen_j)) {
                                ok_j = 0;
                                break;
                            }
                            float gm = GUIDE_AT(lj, cx, cy);
                            gsum_j += DP_STEP_LEN[dir] * lmul_j * gm;
                        }
                        if (ok_j) {
                            float ng = base_g + 2.0f * via_cost + gsum_j + pen_j;
                            RELAX_STATE(lj, ex_v, ey_v, dir, hand, ng, DP_MOVE_VIA);
                        }
                    }
                }
            }

            // 5. Native kTwist polarity flip (Haas 2026 / KRT same-side staggered barrel geometry):
            // BOTH vp (upstream) and vn (downstream by stag_cells) sit on +sgn * via_half_sep * n!
            // On li: P stops at vp; N runs along -sgn*off past vp (dist = via_half_sep + off >= req_vt) then turns into vn.
            // On lj: P leaves vp stepping onto -sgn*off past vn (dist = via_half_sep + off >= req_vt); N exits vn onto +sgn*off!
            int tot_tw = stag_cells + k_via;
            int ex_t = x + tot_tw * DP_DX[dir];
            int ey_t = y + tot_tw * DP_DY[dir];
            if (ex_t >= bx0 && ex_t <= bx1 && ey_t >= by0 && ey_t <= by1) {
                float vpx = (float)x + sgn * via_half_sep_cells * DP_NX[dir];
                float vpy = (float)y + sgn * via_half_sep_cells * DP_NY[dir];
                float vnx = (float)(x + stag_cells * DP_DX[dir]) + sgn * via_half_sep_cells * DP_NX[dir];
                float vny = (float)(y + stag_cells * DP_DY[dir]) + sgn * via_half_sep_cells * DP_NY[dir];
                float tw_vpen = 0.0f;
                if (check_via_point(rt, vpx, vpy, p_net_id, present_fac, &tw_vpen) &&
                    check_via_point(rt, vnx, vny, n_net_id, present_fac, &tw_vpen)) {
                    // Verify N clears li along [0..stag_cells] on -hand side
                    int ok_n_li = 1;
                    float n_pen = 0.0f;
                    for (int k = 1; k <= stag_cells; k++) {
                        float fx = (float)(x + k * DP_DX[dir]) - sgn * half_off_cells * DP_NX[dir];
                        float fy = (float)(y + k * DP_DY[dir]) - sgn * half_off_cells * DP_NY[dir];
                        if (!check_leg_point(rt, li, fx, fy, w_idx, n_net_id, present_fac, &n_pen)) {
                            ok_n_li = 0;
                            break;
                        }
                    }
                    if (ok_n_li) {
                        int nhand = 1 - hand;
                        for (int lj = 0; lj < L; lj++) {
                            if (lj == li || !(layer_mask & (1u << lj))) continue;
                            float pen_tw = tw_vpen + n_pen;
                            float lmul_j = 1.0f + layer_costs[lj];
                            int ok_tw = 1;
                            // Verify P clears lj along [1..stag_cells] on -sgn*off side (passing cleanly under vn!)
                            for (int k = 1; k <= stag_cells; k++) {
                                float fx = (float)(x + k * DP_DX[dir]) - sgn * half_off_cells * DP_NX[dir];
                                float fy = (float)(y + k * DP_DY[dir]) - sgn * half_off_cells * DP_NY[dir];
                                if (!check_leg_point(rt, lj, fx, fy, w_idx, p_net_id, present_fac, &pen_tw)) {
                                    ok_tw = 0;
                                    break;
                                }
                            }
                            if (!ok_tw) continue;
                            // Verify both tracks exit cleanly on lj for k_via steps with flipped nhand
                            float gsum_tw = (float)stag_cells * DP_STEP_LEN[dir] * (0.5f * (lmul + lmul_j));
                            for (int k = stag_cells + 1; k <= tot_tw; k++) {
                                int cx = x + k * DP_DX[dir];
                                int cy = y + k * DP_DY[dir];
                                if (!check_pair_pose(rt, lj, cx, cy, dir, nhand, w_idx, p_net_id, n_net_id, half_off_cells, present_fac, &pen_tw)) {
                                    ok_tw = 0;
                                    break;
                                }
                                float gm = GUIDE_AT(lj, cx, cy);
                                gsum_tw += DP_STEP_LEN[dir] * lmul_j * gm;
                            }
                            if (ok_tw) {
                                float ng = base_g + 2.0f * via_cost + twist_cost + gsum_tw + pen_tw;
                                RELAX_STATE(lj, ex_t, ey_t, dir, nhand, ng, DP_MOVE_TWIST);
                            }
                        }
                    }
                }
            }
        }
        #undef RELAX_STATE
    }

    #undef GUIDE_AT
    #undef FAST_HEUR
    #undef PACK_STATE

    rt->dp_heap = heap.data;
    rt->dp_heap_cap = heap.cap;

    if (goal_state < 0) {
        return 0;
    }

    // Reconstruct path backwards into temp buffer, then reverse into out_poses (start -> goal)
    int count = 0;
    int cur_s = goal_state;
    while (cur_s >= 0) {
        count++;
        cur_s = parent[cur_s];
        if (count > max_out) {
            return -1;
        }
    }

    cur_s = goal_state;
    for (int idx = count - 1; idx >= 0; idx--) {
        int rem = cur_s;
        int li = rem / plane_stride; rem -= li * plane_stride;
        int ly = rem / row_stride;   rem -= ly * row_stride;
        int lx = rem >> 4;
        int dh = rem & 15;
        int dir = dh >> 1;
        int hand = dh & 1;
        out_poses[idx * 6 + 0] = li;
        out_poses[idx * 6 + 1] = bx0 + lx;
        out_poses[idx * 6 + 2] = by0 + ly;
        out_poses[idx * 6 + 3] = dir;
        out_poses[idx * 6 + 4] = hand;
        out_poses[idx * 6 + 5] = (int32_t)mv_kind[cur_s];
        cur_s = parent[cur_s];
    }

    return count;
}
