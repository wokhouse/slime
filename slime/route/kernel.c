// Reusable dynamic multi-layer, multi-width negotiated PCB routing kernel.
// Compiled with: zig cc -O3 -shared -fPIC -o libroute.so kernel.c -lm
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int p;
    float g;
    float f;
} Entry;

typedef struct {
    int dx;
    int dy;
} Offset;

typedef struct {
    int W, H, L, K;           // width, height, routing layers, track width classes (via class = K)
    int N, M;                 // N = W*H, M = L*N
    int step_um;
    int max_w_classes;        // K + 1
    int16_t *fixed;           // borrowed pointer: (K+1)*M int16
    int16_t *occ;             // (K+1)*M int16
    float *hist;              // M floats (per-layer track congestion history)
    float *vhist;             // N floats (through-via congestion history)
    int *seen;                // M ints
    int *done;                // M ints
    int *parent;              // M ints
    int *which;               // M ints
    float *cost;              // M floats
    int *via_block;           // N ints
    int stamp;
    Entry *heap;
    int heap_cap;
    int heap_len;
    // Precomputed circular clearance offset footprints delta[a][b]
    Offset **deltas;          // (K+1)*(K+1) arrays
    int *delta_n;             // (K+1)*(K+1) counts
    int own_via_r2;           // squared cell radius for same-net via spacing
} Router;

static inline int is_blocked_track(const Router *rt, int net, int w, int p) {
    int16_t v = rt->fixed[(size_t)w * rt->M + p];
    return v != 0 && v != net;
}

static inline int is_blocked_via(const Router *rt, int net, int u) {
    int16_t v = rt->fixed[(size_t)rt->K * rt->M + u];
    return v != 0 && v != net;
}

static int heap_push(Router *rt, int p, float g, float f) {
    if (rt->heap_len + 2 >= rt->heap_cap) {
        int ncap = rt->heap_cap * 2;
        Entry *nh = (Entry *)realloc(rt->heap, (size_t)ncap * sizeof(Entry));
        if (!nh) return -1;
        rt->heap = nh;
        rt->heap_cap = ncap;
    }
    int i = ++rt->heap_len;
    while (i > 1 && rt->heap[i >> 1].f > f) {
        rt->heap[i] = rt->heap[i >> 1];
        i >>= 1;
    }
    rt->heap[i].p = p;
    rt->heap[i].g = g;
    rt->heap[i].f = f;
    return 0;
}

static inline Entry heap_pop(Router *rt) {
    Entry top = rt->heap[1];
    Entry last = rt->heap[rt->heap_len--];
    int i = 1;
    while ((i << 1) <= rt->heap_len) {
        int j = i << 1;
        if (j < rt->heap_len && rt->heap[j + 1].f < rt->heap[j].f) j++;
        if (rt->heap[j].f >= last.f) break;
        rt->heap[i] = rt->heap[j];
        i = j;
    }
    rt->heap[i] = last;
    return top;
}

Router *rt_create(
    int W, int H, int L, int K,
    int step_um, int clearance_um,
    const int *width_um,
    int via_od_um, int via_clearance_um, int via_drill_um, int hole_to_hole_um,
    int16_t *fixed_base
) {
    Router *rt = (Router *)calloc(1, sizeof(Router));
    if (!rt) return NULL;
    rt->W = W;
    rt->H = H;
    rt->L = L;
    rt->K = K;
    rt->N = W * H;
    rt->M = L * rt->N;
    rt->step_um = step_um;
    rt->max_w_classes = K + 1;
    rt->fixed = fixed_base;

    size_t tot_occ = (size_t)(K + 1) * rt->M;
    rt->occ = (int16_t *)calloc(tot_occ, sizeof(int16_t));
    rt->hist = (float *)calloc((size_t)rt->M, sizeof(float));
    rt->vhist = (float *)calloc((size_t)rt->N, sizeof(float));
    rt->seen = (int *)calloc((size_t)rt->M, sizeof(int));
    rt->done = (int *)calloc((size_t)rt->M, sizeof(int));
    rt->parent = (int *)calloc((size_t)rt->M, sizeof(int));
    rt->which = (int *)calloc((size_t)rt->M, sizeof(int));
    rt->cost = (float *)calloc((size_t)rt->M, sizeof(float));
    rt->via_block = (int *)calloc((size_t)rt->N, sizeof(int));
    rt->heap_cap = rt->M * 2 + 4096;
    rt->heap = (Entry *)malloc((size_t)rt->heap_cap * sizeof(Entry));

    int C = K + 1;
    rt->deltas = (Offset **)calloc((size_t)(C * C), sizeof(Offset *));
    rt->delta_n = (int *)calloc((size_t)(C * C), sizeof(int));

    int *dia = (int *)malloc((size_t)C * sizeof(int));
    for (int i = 0; i < K; i++) dia[i] = width_um[i];
    dia[K] = via_od_um;

    int via_self_um = via_od_um + via_clearance_um;
    int drill_self_um = via_drill_um + hole_to_hole_um;
    if (drill_self_um > via_self_um) via_self_um = drill_self_um;
    float own_r = ((float)(via_self_um + 10)) / (float)step_um;
    rt->own_via_r2 = (int)ceilf(own_r * own_r);

    for (int a = 0; a < C; a++) {
        for (int b = 0; b < C; b++) {
            int d_um;
            if (a == K && b == K) {
                d_um = via_self_um + 16;
            } else if (a == K || b == K) {
                d_um = via_clearance_um + (dia[a] + dia[b]) / 2 + 16;
            } else {
                d_um = clearance_um + (dia[a] + dia[b]) / 2 + 16;
            }
            int rad = (d_um + step_um - 1) / step_um;
            int cap = (2 * rad + 1) * (2 * rad + 1);
            Offset *arr = (Offset *)malloc((size_t)cap * sizeof(Offset));
            int cnt = 0;
            long long d2_lim = (long long)d_um * (long long)d_um;
            long long step2 = (long long)step_um * (long long)step_um;
            for (int dy = -rad; dy <= rad; dy++) {
                for (int dx = -rad; dx <= rad; dx++) {
                    if (step2 * ((long long)dx * dx + (long long)dy * dy) < d2_lim) {
                        arr[cnt].dx = dx;
                        arr[cnt].dy = dy;
                        cnt++;
                    }
                }
            }
            rt->deltas[a * C + b] = arr;
            rt->delta_n[a * C + b] = cnt;
        }
    }
    free(dia);
    return rt;
}

void rt_free(Router *rt) {
    if (!rt) return;
    int C = rt->max_w_classes;
    if (rt->deltas) {
        for (int i = 0; i < C * C; i++) free(rt->deltas[i]);
        free(rt->deltas);
    }
    free(rt->delta_n);
    free(rt->occ);
    free(rt->hist);
    free(rt->vhist);
    free(rt->seen);
    free(rt->done);
    free(rt->parent);
    free(rt->which);
    free(rt->cost);
    free(rt->via_block);
    free(rt->heap);
    free(rt);
}

void rt_clear_history(Router *rt) {
    memset(rt->hist, 0, (size_t)rt->M * sizeof(float));
    memset(rt->vhist, 0, (size_t)rt->N * sizeof(float));
}

void rt_decay(Router *rt, float factor) {
    for (int i = 0; i < rt->M; i++) rt->hist[i] *= factor;
    for (int i = 0; i < rt->N; i++) rt->vhist[i] *= factor;
}

void rt_paint(Router *rt, const int *nodes, const int *widths, int size, int sign) {
    int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M, C = K + 1;
    for (int i = 0; i < size; i++) {
        int a = widths[i];
        int p = nodes[i];
        if (a < 0 || a > K) continue;
        int lay = (a == K) ? 0 : (p / N);
        int u = p % N;
        int ux = u % W;
        int uy = u / W;
        for (int b = 0; b < C; b++) {
            int cnt = rt->delta_n[a * C + b];
            const Offset *offs = rt->deltas[a * C + b];
            int16_t *occ_b = rt->occ + (size_t)b * M;
            if (b == K) {
                // Painting into the plane-wide via occupancy map (layer 0 slot of class K)
                for (int t = 0; t < cnt; t++) {
                    int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                    if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                        occ_b[ny * W + nx] += (int16_t)sign;
                    }
                }
            } else if (a == K) {
                // Through-via blocks track class `b` on ALL routing layers!
                for (int t = 0; t < cnt; t++) {
                    int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                    if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                        int base_u = ny * W + nx;
                        for (int l = 0; l < L; l++) {
                            occ_b[l * N + base_u] += (int16_t)sign;
                        }
                    }
                }
            } else {
                // Track on layer `lay` blocks track class `b` on same layer `lay`
                int16_t *occ_bl = occ_b + lay * N;
                for (int t = 0; t < cnt; t++) {
                    int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                    if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                        occ_bl[ny * W + nx] += (int16_t)sign;
                    }
                }
            }
        }
    }
}

int rt_conflicts(Router *rt, const int *nodes, const int *widths, int size, float add_hist) {
    int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M;
    int count = 0;
    for (int i = 0; i < size; i++) {
        int a = widths[i];
        int p = nodes[i];
        int idx = (a == K) ? (p % N) : p;
        if (rt->occ[(size_t)a * M + idx] <= 0) continue;
        count++;
        if (add_hist > 0.0f) {
            int lay = (a == K) ? 0 : (p / N);
            int u = p % N;
            int ux = u % W, uy = u / W;
            for (int dy = -3; dy <= 3; dy++) {
                int ny = uy + dy;
                if ((unsigned)ny >= (unsigned)H) continue;
                for (int dx = -3; dx <= 3; dx++) {
                    int d2 = dx * dx + dy * dy;
                    if (d2 > 10) continue;
                    int nx = ux + dx;
                    if ((unsigned)nx >= (unsigned)W) continue;
                    int nu = ny * W + nx;
                    float e = add_hist * (1.0f - 0.075f * (float)d2);
                    rt->vhist[nu] += e;
                    if (a == K) {
                        for (int l = 0; l < L; l++) rt->hist[l * N + nu] += e;
                    } else {
                        rt->hist[lay * N + nu] += e;
                    }
                }
            }
        }
    }
    return count;
}

void rt_available(const Router *rt, int net, int w, uint8_t *ok_out) {
    int count = (w == rt->K) ? rt->N : rt->M;
    const int16_t *fx = rt->fixed + (size_t)w * rt->M;
    const int16_t *oc = rt->occ + (size_t)w * rt->M;
    for (int p = 0; p < count; p++) {
        ok_out[p] = ((fx[p] == 0 || fx[p] == net) && oc[p] == 0) ? 1 : 0;
    }
}

static inline float octilinear_h(int x, int y, int tx, int ty) {
    int dx = abs(x - tx);
    int dy = abs(y - ty);
    return (dx > dy) ? ((float)dx + 0.41421356f * (float)dy) : ((float)dy + 0.41421356f * (float)dx);
}

static const int DX8[8] = {1, 0, -1, 0, 1, 1, -1, -1};
static const int DY8[8] = {0, 1, 0, -1, 1, -1, 1, -1};

int rt_route_branch(
    Router *rt,
    int net,
    const int *starts, int n_starts,
    int target,
    int base_w, int wide_w,
    int layer_mask,
    float present,
    const float *layer_costs,
    float turn_cost,
    float hf,
    float via_cost,
    const int *own_vias, int n_own_vias,
    const float *phys_cost,
    int *out_nodes, int *out_widths, int max_out
) {
    int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M;
    int strict = (present > 9999.0f);
    rt->stamp++;
    int st = rt->stamp;
    rt->heap_len = 0;

    int tu = target % N;
    int tx = tu % W, ty = tu / W;
    int t_lay = target / N;

    // Stamp own-via exclusion zones so a single net does not violate hole-to-hole with itself
    int vr = (int)ceilf(sqrtf((float)rt->own_via_r2));
    for (int i = 0; i < n_own_vias; i++) {
        int vu = own_vias[i] % N;
        int vx = vu % W, vy = vu / W;
        for (int dy = -vr; dy <= vr; dy++) {
            int ny = vy + dy;
            if ((unsigned)ny >= (unsigned)H) continue;
            for (int dx = -vr; dx <= vr; dx++) {
                if (dx * dx + dy * dy >= rt->own_via_r2) continue;
                int nx = vx + dx;
                if ((unsigned)nx < (unsigned)W) rt->via_block[ny * W + nx] = st;
            }
        }
    }

    const int16_t *occ_base = rt->occ + (size_t)base_w * M;
    const int16_t *occ_wide = rt->occ + (size_t)wide_w * M;
    const int16_t *occ_via = rt->occ + (size_t)K * M;

    for (int i = 0; i < n_starts; i++) {
        int p = starts[i];
        if (p < 0 || p >= M) continue;
        int pl = p / N;
        if (!((layer_mask >> pl) & 1)) continue;
        if (rt->seen[p] == st) continue;
        if (is_blocked_track(rt, net, base_w, p)) continue;
        if (strict && occ_base[p] > 0) continue;
        int pu = p % N;
        float h = octilinear_h(pu % W, pu / W, tx, ty) + (pl != t_lay ? via_cost * 0.5f : 0.0f);
        rt->seen[p] = st;
        rt->cost[p] = 0.0f;
        rt->parent[p] = -1;
        rt->which[p] = (wide_w != base_w && !is_blocked_track(rt, net, wide_w, p) && occ_wide[p] == 0) ? wide_w : base_w;
        heap_push(rt, p, 0.0f, h * hf);
    }

    while (rt->heap_len > 0) {
        Entry e = heap_pop(rt);
        int p = e.p;
        if (rt->done[p] == st) continue;
        rt->done[p] = st;

        if (p == target) {
            int r = 0;
            while (p >= 0 && r < max_out) {
                out_nodes[r] = p;
                out_widths[r] = rt->which[p];
                r++;
                p = rt->parent[p];
            }
            return r;
        }

        int pl = p / N;
        int pu = p % N;
        int px = pu % W, py = pu / W;
        int par = rt->parent[p];
        int last_step = (par < 0 || (par / N) != pl) ? 0 : (p - par);
        float lmul = 1.0f + layer_costs[pl];

        for (int j = 0; j < 8; j++) {
            int nx = px + DX8[j], ny = py + DY8[j];
            if ((unsigned)nx >= (unsigned)W || (unsigned)ny >= (unsigned)H) continue;
            int step_d = DY8[j] * W + DX8[j];
            int q = p + step_d;
            if (rt->done[q] == st || is_blocked_track(rt, net, base_w, q)) continue;
            int clash = occ_base[q] > 0;
            if (clash && strict) continue;

            float pmod = phys_cost ? phys_cost[q] : 1.0f;
            float g = e.g + (j < 4 ? 1.0f : 1.41421356f) * lmul * pmod;
            if (last_step != 0 && last_step != step_d) g += turn_cost;
            if (rt->seen[q] == st && rt->cost[q] <= g) continue;

            int w_pick = base_w;
            if (wide_w != base_w) {
                if (!is_blocked_track(rt, net, wide_w, q) && occ_wide[q] == 0) {
                    w_pick = wide_w;
                } else {
                    g += 0.85f;
                }
            }
            g += rt->hist[q] + (clash ? present : 0.0f);
            if (rt->seen[q] != st || rt->cost[q] > g) {
                rt->cost[q] = g;
                rt->seen[q] = st;
                rt->parent[q] = p;
                rt->which[q] = w_pick;
                float h = octilinear_h(nx, ny, tx, ty) + (pl != t_lay ? via_cost * 0.5f : 0.0f);
                heap_push(rt, q, g, g + hf * h);
            }
        }

        // Through-via transition to any other permitted routing layer
        if (par >= 0 && (par / N) != pl) continue;  // no consecutive vias at same xy
        if (rt->via_block[pu] == st || is_blocked_via(rt, net, pu)) continue;
        int vclash = occ_via[pu] > 0;
        if (vclash && strict) continue;
        float vg_base = e.g + via_cost + rt->vhist[pu] * 2.5f + (vclash ? present * 4.5f : 0.0f);
        for (int nl = 0; nl < L; nl++) {
            if (nl == pl || !((layer_mask >> nl) & 1)) continue;
            int q = nl * N + pu;
            if (rt->done[q] == st || is_blocked_track(rt, net, base_w, q)) continue;
            if (strict && occ_base[q] > 0) continue;
            float g = vg_base + (occ_base[q] > 0 ? present : 0.0f);
            if (rt->seen[q] != st || rt->cost[q] > g) {
                rt->cost[q] = g;
                rt->seen[q] = st;
                rt->parent[q] = p;
                rt->which[q] = base_w;
                float h = octilinear_h(px, py, tx, ty) + (nl != t_lay ? via_cost * 0.5f : 0.0f);
                heap_push(rt, q, g, g + hf * h);
            }
        }
    }
    return 0;
}

// Plane-escape Dijkstra: from a pad node `start`, finds shortest legal stub on its own layer
// to either an existing same-net copper cell (`target_mask[p] != 0`) OR a legal plane-drop via!
// Writes `*out_via_u` = dropped via XY index (>= 0) or -1 if joined existing copper without via.
int rt_route_plane_drop(
    Router *rt,
    int net,
    int start,
    int base_w,
    float present,
    const float *layer_costs,
    float turn_cost,
    float via_cost,
    const int *own_vias, int n_own_vias,
    const uint8_t *target_mask,  // optional M-byte array (NULL if none)
    int *out_nodes, int *out_widths, int max_out,
    int *out_via_u
) {
    int W = rt->W, H = rt->H, K = rt->K, N = rt->N, M = rt->M;
    int strict = (present > 9999.0f);
    rt->stamp++;
    int st = rt->stamp;
    rt->heap_len = 0;
    *out_via_u = -1;

    if (start < 0 || start >= M) return 0;
    int sl = start / N;
    if (is_blocked_track(rt, net, base_w, start)) return 0;

    int vr = (int)ceilf(sqrtf((float)rt->own_via_r2));
    for (int i = 0; i < n_own_vias; i++) {
        int vu = own_vias[i] % N;
        int vx = vu % W, vy = vu / W;
        for (int dy = -vr; dy <= vr; dy++) {
            int ny = vy + dy;
            if ((unsigned)ny >= (unsigned)H) continue;
            for (int dx = -vr; dx <= vr; dx++) {
                if (dx * dx + dy * dy >= rt->own_via_r2) continue;
                int nx = vx + dx;
                if ((unsigned)nx < (unsigned)W) rt->via_block[ny * W + nx] = st;
            }
        }
    }

    const int16_t *occ_base = rt->occ + (size_t)base_w * M;
    const int16_t *occ_via = rt->occ + (size_t)K * M;

    rt->seen[start] = st;
    rt->cost[start] = 0.0f;
    rt->parent[start] = -1;
    rt->which[start] = base_w;
    heap_push(rt, start, 0.0f, 0.0f);

    float best_score = 1e30f;
    int best_at = -1;
    int best_uses_via = 0;
    float lmul = 1.0f + layer_costs[sl];

    while (rt->heap_len > 0) {
        Entry e = heap_pop(rt);
        int p = e.p;
        if (rt->done[p] == st) continue;
        rt->done[p] = st;
        if (e.g >= best_score) break;

        if (target_mask && target_mask[p]) {
            best_score = e.g;
            best_at = p;
            best_uses_via = 0;
            break;
        }

        int pu = p % N;
        if (rt->via_block[pu] != st && !is_blocked_via(rt, net, pu) && !(strict && occ_via[pu] > 0)) {
            float vsc = e.g + via_cost + rt->vhist[pu] * 2.5f + (occ_via[pu] > 0 ? present * 5.0f : 0.0f);
            if (vsc < best_score) {
                best_score = vsc;
                best_at = p;
                best_uses_via = 1;
            }
        }

        int px = pu % W, py = pu / W;
        int par = rt->parent[p];
        int last_step = (par < 0) ? 0 : (p - par);
        for (int j = 0; j < 8; j++) {
            int nx = px + DX8[j], ny = py + DY8[j];
            if ((unsigned)nx >= (unsigned)W || (unsigned)ny >= (unsigned)H) continue;
            int step_d = DY8[j] * W + DX8[j];
            int q = p + step_d;
            if (rt->done[q] == st || is_blocked_track(rt, net, base_w, q)) continue;
            int clash = occ_base[q] > 0;
            if (clash && strict) continue;
            float g = e.g + (j < 4 ? 1.0f : 1.41421356f) * lmul;
            if (last_step != 0 && last_step != step_d) g += turn_cost;
            g += rt->hist[q] + (clash ? present : 0.0f);
            if (g >= best_score) continue;
            if (rt->seen[q] != st || rt->cost[q] > g) {
                rt->cost[q] = g;
                rt->seen[q] = st;
                rt->parent[q] = p;
                rt->which[q] = base_w;
                heap_push(rt, q, g, g);
            }
        }
    }

    if (best_at < 0) return 0;
    if (best_uses_via) *out_via_u = best_at % N;
    int r = 0;
    int p = best_at;
    while (p >= 0 && r < max_out) {
        out_nodes[r] = p;
        out_widths[r] = rt->which[p];
        r++;
        p = rt->parent[p];
    }
    return r;
}
