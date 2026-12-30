// Reusable dynamic multi-layer, multi-width, span-aware multi-via negotiated PCB routing kernel.
// Compiled with: zig cc -O3 -Wall -Wextra -shared -fPIC -o libslime_route.so kernel.c -lm
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define RT_MAX_VIA_TYPES 16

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
    int l_lo;
    int l_hi;
    uint32_t span_mask;
    int od_um;
    int drill_um;
    int clearance_um;
    float cost_mul;
    int kind;
} ViaTypeC;

typedef struct {
    int W, H, L, K;           // width, height, routing layers, track width classes
    int n_via_types;          // number of span-aware via technologies (via class = K + vt)
    int N, M;                 // N = W*H, M = L*N
    int step_um;
    int max_w_classes;        // K + n_via_types
    ViaTypeC *via_types;      // n_via_types entries
    int16_t *fixed;           // borrowed pointer: (K+1)*M int16
    int16_t *fixed_via;       // optional borrowed pointer: n_via_types*N int16 (NULL -> fixed + K*M)
    int32_t *occ;             // K*M int32 (per-width, per-layer track occupancy)
    int32_t *occ_via;         // n_via_types*N int32 (per-via-type span-aware occupancy)
    float *hist;              // M floats (per-layer track congestion history)
    float *vhist;             // n_via_types*N floats (per-via-type congestion history)
    int *seen;                // M ints
    int *done;                // M ints
    int *parent;              // M ints
    int *which;               // M ints
    int *via_used;            // M ints (via type index transitioned into node, or -1)
    float *cost;              // M floats
    int *via_block;           // n_via_types*N ints (same-net via spacing per via type)
    int stamp;
    Entry *heap;
    int heap_cap;
    int heap_len;
    // Precomputed circular clearance offset footprints delta[a][b] for a,b in [0, K + n_via_types)
    Offset **deltas;          // C*C arrays of (dx, dy)
    int **delta_lin;          // C*C arrays of precomputed linear (dy*W + dx) offsets
    int *delta_n;             // C*C counts
    int *delta_rad;           // C*C max(|dx|, |dy|) radius for interior fast-path
    int *own_via_r2;          // n_via_types*n_via_types squared cell radii for same-net via spacing
    int *own_via_r;           // n_via_types*n_via_types ceil(sqrt(r2))
    float min_via_cost_mul;   // min cost_mul across via_types for admissible A* heuristic
} Router;

static inline int mul_int_overflow(int a, int b, int *out) {
    if (a < 0 || b < 0) return 1;
    if (a == 0 || b == 0) {
        *out = 0;
        return 0;
    }
    if (a > INT_MAX / b) return 1;
    *out = a * b;
    return 0;
}

static inline int mul_size_overflow(size_t a, size_t b, size_t *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return 0;
    }
    if (a > SIZE_MAX / b) return 1;
    *out = a * b;
    return 0;
}

static inline void sat_add_i32(int32_t *cell, int sign) {
    int64_t v = (int64_t)(*cell) + (int64_t)sign;
    if (v > (int64_t)INT32_MAX) v = (int64_t)INT32_MAX;
    else if (v < (int64_t)INT32_MIN) v = (int64_t)INT32_MIN;
    *cell = (int32_t)v;
}

static inline int is_blocked_val(int16_t v, int net) {
    return v != 0 && v != net;
}

static inline const int16_t *fixed_via_ptr(const Router *rt, int vt) {
    if (rt->fixed_via) {
        return rt->fixed_via + (size_t)vt * (size_t)rt->N;
    }
    return rt->fixed + (size_t)rt->K * (size_t)rt->M;
}

static int next_stamp(Router *rt) {
    if (rt->stamp >= INT_MAX - 1) {
        memset(rt->seen, 0, (size_t)rt->M * sizeof(int));
        memset(rt->done, 0, (size_t)rt->M * sizeof(int));
        memset(rt->via_block, 0, (size_t)rt->n_via_types * (size_t)rt->N * sizeof(int));
        rt->stamp = 1;
    } else {
        rt->stamp++;
    }
    return rt->stamp;
}

static int heap_grow(Router *rt) {
    if (rt->heap_cap > INT_MAX / 2) return -1;
    int ncap = rt->heap_cap * 2;
    size_t nbytes = 0;
    if (mul_size_overflow((size_t)ncap, sizeof(Entry), &nbytes)) return -1;
    Entry *nh = (Entry *)realloc(rt->heap, nbytes);
    if (!nh) return -1;
    rt->heap = nh;
    rt->heap_cap = ncap;
    return 0;
}

static inline int heap_push(Router *rt, int p, float g, float f) {
    if (__builtin_expect(rt->heap_len + 2 >= rt->heap_cap, 0)) {
        if (heap_grow(rt) != 0) return -1;
    }
    Entry *heap = rt->heap;
    int i = ++rt->heap_len;
    while (i > 1) {
        int par = i >> 1;
        if (heap[par].f <= f) break;
        heap[i] = heap[par];
        i = par;
    }
    heap[i].p = p;
    heap[i].g = g;
    heap[i].f = f;
    return 0;
}

static inline Entry heap_pop(Router *rt) {
    Entry *heap = rt->heap;
    int n = rt->heap_len;
    Entry top = heap[1];
    Entry last = heap[n--];
    rt->heap_len = n;
    int i = 1;
    for (;;) {
        int j = i << 1;
        if (j > n) break;
        if (j < n && heap[j + 1].f < heap[j].f) j++;
        if (heap[j].f >= last.f) break;
        heap[i] = heap[j];
        i = j;
    }
    heap[i] = last;
    return top;
}

static inline void stamp_own_vias_ex(
    Router *rt,
    const int *own_vias,
    const int *own_via_types,
    int n_own_vias,
    int st
) {
    if (n_own_vias <= 0) return;
    const int W = rt->W, H = rt->H, N = rt->N, M = rt->M;
    const int V = rt->n_via_types;
    int *via_block_all = rt->via_block;

    for (int i = 0; i < n_own_vias; i++) {
        int ov = own_vias[i];
        if (ov < 0 || ov >= M) continue;
        int vu = ov % N;
        int vx = vu % W, vy = vu / W;
        int vt_a = 0;
        uint32_t mask_a = 0xFFFFFFFFu;
        if (own_via_types) {
            vt_a = own_via_types[i];
            if (vt_a < 0 || vt_a >= V) vt_a = 0;
            mask_a = rt->via_types[vt_a].span_mask;
        }
        for (int vt_b = 0; vt_b < V; vt_b++) {
            if ((mask_a & rt->via_types[vt_b].span_mask) == 0u) continue;
            int pair_idx = vt_a * V + vt_b;
            int vr = rt->own_via_r[pair_idx];
            long long r2_lim = (long long)rt->own_via_r2[pair_idx];
            int *via_block = via_block_all + (size_t)vt_b * (size_t)N;
            int dy_lo = (vy - vr < 0) ? -vy : -vr;
            int dy_hi = (vy + vr >= H) ? (H - 1 - vy) : vr;
            int dx_lo = (vx - vr < 0) ? -vx : -vr;
            int dx_hi = (vx + vr >= W) ? (W - 1 - vx) : vr;
            for (int dy = dy_lo; dy <= dy_hi; dy++) {
                long long dy2 = (long long)dy * (long long)dy;
                int row = (vy + dy) * W + vx;
                for (int dx = dx_lo; dx <= dx_hi; dx++) {
                    if (dy2 + (long long)dx * (long long)dx < r2_lim) {
                        via_block[row + dx] = st;
                    }
                }
            }
        }
    }
}

void rt_free(Router *rt) {
    if (!rt) return;
    int C = rt->max_w_classes;
    int cc = 0;
    if (C > 0 && !mul_int_overflow(C, C, &cc)) {
        if (rt->deltas) {
            for (int i = 0; i < cc; i++) free(rt->deltas[i]);
        }
        if (rt->delta_lin) {
            for (int i = 0; i < cc; i++) free(rt->delta_lin[i]);
        }
    }
    free(rt->via_types);
    free(rt->deltas);
    free(rt->delta_lin);
    free(rt->delta_n);
    free(rt->delta_rad);
    free(rt->own_via_r2);
    free(rt->own_via_r);
    free(rt->occ);
    free(rt->occ_via);
    free(rt->hist);
    free(rt->vhist);
    free(rt->seen);
    free(rt->done);
    free(rt->parent);
    free(rt->which);
    free(rt->via_used);
    free(rt->cost);
    free(rt->via_block);
    free(rt->heap);
    free(rt);
}

Router *rt_create_ex(
    int W, int H, int L, int K,
    int step_um, int clearance_um,
    const int *width_um,
    int n_via_types,
    const int *via_l_lo,
    const int *via_l_hi,
    const int *via_od_um,
    const int *via_clearance_um,
    const int *via_drill_um,
    const float *via_cost_mul,
    const int *via_kind,
    int hole_to_hole_um,
    int16_t *fixed_base,
    int16_t *fixed_via_spans
) {
    if (W <= 0 || H <= 0 || L <= 0 || L > 31 || K <= 0 || K > 1024 || step_um <= 0) return NULL;
    if (clearance_um < 0 || hole_to_hole_um < 0) return NULL;
    if (n_via_types <= 0 || n_via_types > RT_MAX_VIA_TYPES) return NULL;
    if (!width_um || !fixed_base) return NULL;
    if (!via_l_lo || !via_l_hi || !via_od_um || !via_clearance_um || !via_drill_um || !via_cost_mul || !via_kind)
        return NULL;
    for (int i = 0; i < K; i++) {
        if (width_um[i] <= 0) return NULL;
    }
    for (int vt = 0; vt < n_via_types; vt++) {
        int lo = via_l_lo[vt];
        int hi = via_l_hi[vt];
        if (lo < 0 || hi >= L || lo > hi) return NULL;
        if (L > 1 && lo == hi) return NULL;
        if (via_od_um[vt] <= 0 || via_clearance_um[vt] < 0 || via_drill_um[vt] < 0) return NULL;
        if (!isfinite(via_cost_mul[vt]) || via_cost_mul[vt] <= 0.0f) return NULL;
    }

    int N = 0, M = 0;
    if (mul_int_overflow(W, H, &N) || N <= 0) return NULL;
    if (mul_int_overflow(L, N, &M) || M <= 0) return NULL;

    int C = K + n_via_types;
    int CC = 0;
    if (mul_int_overflow(C, C, &CC) || CC <= 0) return NULL;

    int VV = 0;
    if (mul_int_overflow(n_via_types, n_via_types, &VV) || VV <= 0) return NULL;

    size_t tot_occ = 0;
    if (mul_size_overflow((size_t)K, (size_t)M, &tot_occ)) return NULL;
    size_t occ_bytes = 0;
    if (mul_size_overflow(tot_occ, sizeof(int32_t), &occ_bytes)) return NULL;
    (void)occ_bytes;

    size_t tot_occ_via = 0;
    if (mul_size_overflow((size_t)n_via_types, (size_t)N, &tot_occ_via)) return NULL;
    size_t occ_via_bytes = 0;
    if (mul_size_overflow(tot_occ_via, sizeof(int32_t), &occ_via_bytes)) return NULL;
    (void)occ_via_bytes;

    if (M > (INT_MAX - 4096) / 2) return NULL;
    int heap_cap = M * 2 + 4096;
    size_t heap_bytes = 0;
    if (mul_size_overflow((size_t)heap_cap, sizeof(Entry), &heap_bytes)) return NULL;

    Router *rt = (Router *)calloc(1, sizeof(Router));
    if (!rt) return NULL;
    rt->W = W;
    rt->H = H;
    rt->L = L;
    rt->K = K;
    rt->n_via_types = n_via_types;
    rt->N = N;
    rt->M = M;
    rt->step_um = step_um;
    rt->max_w_classes = C;
    rt->fixed = fixed_base;
    rt->fixed_via = fixed_via_spans;
    rt->heap_cap = heap_cap;

    rt->via_types = (ViaTypeC *)calloc((size_t)n_via_types, sizeof(ViaTypeC));
    rt->occ = (int32_t *)calloc(tot_occ, sizeof(int32_t));
    rt->occ_via = (int32_t *)calloc(tot_occ_via, sizeof(int32_t));
    rt->hist = (float *)calloc((size_t)M, sizeof(float));
    rt->vhist = (float *)calloc(tot_occ_via, sizeof(float));
    rt->seen = (int *)calloc((size_t)M, sizeof(int));
    rt->done = (int *)calloc((size_t)M, sizeof(int));
    rt->parent = (int *)calloc((size_t)M, sizeof(int));
    rt->which = (int *)calloc((size_t)M, sizeof(int));
    rt->via_used = (int *)calloc((size_t)M, sizeof(int));
    rt->cost = (float *)calloc((size_t)M, sizeof(float));
    rt->via_block = (int *)calloc(tot_occ_via, sizeof(int));
    rt->heap = (Entry *)malloc(heap_bytes);
    rt->deltas = (Offset **)calloc((size_t)CC, sizeof(Offset *));
    rt->delta_lin = (int **)calloc((size_t)CC, sizeof(int *));
    rt->delta_n = (int *)calloc((size_t)CC, sizeof(int));
    rt->delta_rad = (int *)calloc((size_t)CC, sizeof(int));
    rt->own_via_r2 = (int *)calloc((size_t)VV, sizeof(int));
    rt->own_via_r = (int *)calloc((size_t)VV, sizeof(int));

    if (!rt->via_types || !rt->occ || !rt->occ_via || !rt->hist || !rt->vhist ||
        !rt->seen || !rt->done || !rt->parent || !rt->which || !rt->via_used ||
        !rt->cost || !rt->via_block || !rt->heap || !rt->deltas || !rt->delta_lin ||
        !rt->delta_n || !rt->delta_rad || !rt->own_via_r2 || !rt->own_via_r) {
        rt_free(rt);
        return NULL;
    }

    float min_cm = via_cost_mul[0];
    for (int vt = 0; vt < n_via_types; vt++) {
        int lo = via_l_lo[vt];
        int hi = via_l_hi[vt];
        uint32_t span_cnt = (uint32_t)(hi - lo + 1);
        uint32_t sm = ((span_cnt >= 32u) ? 0xFFFFFFFFu : ((1u << span_cnt) - 1u)) << (uint32_t)lo;
        rt->via_types[vt].l_lo = lo;
        rt->via_types[vt].l_hi = hi;
        rt->via_types[vt].span_mask = sm;
        rt->via_types[vt].od_um = via_od_um[vt];
        rt->via_types[vt].drill_um = via_drill_um[vt];
        rt->via_types[vt].clearance_um = via_clearance_um[vt];
        rt->via_types[vt].cost_mul = via_cost_mul[vt];
        rt->via_types[vt].kind = via_kind[vt];
        if (via_cost_mul[vt] < min_cm) min_cm = via_cost_mul[vt];
    }
    rt->min_via_cost_mul = min_cm;

    int *dia = (int *)malloc((size_t)C * sizeof(int));
    if (!dia) {
        rt_free(rt);
        return NULL;
    }
    for (int i = 0; i < K; i++) dia[i] = width_um[i];
    for (int vt = 0; vt < n_via_types; vt++) dia[K + vt] = via_od_um[vt];

    // Precompute pairwise same-net via spacing radii
    for (int va = 0; va < n_via_types; va++) {
        for (int vb = 0; vb < n_via_types; vb++) {
            int clr_ab = via_clearance_um[va] > via_clearance_um[vb] ? via_clearance_um[va] : via_clearance_um[vb];
            long long via_self_ll = ((long long)via_od_um[va] + (long long)via_od_um[vb]) / 2LL + (long long)clr_ab;
            long long drill_self_ll = ((long long)via_drill_um[va] + (long long)via_drill_um[vb]) / 2LL + (long long)hole_to_hole_um;
            if (drill_self_ll > via_self_ll) via_self_ll = drill_self_ll;
            if (via_self_ll > INT_MAX - 16) {
                free(dia);
                rt_free(rt);
                return NULL;
            }
            double own_r = ((double)via_self_ll + 10.0) / (double)step_um;
            double own_r2_d = ceil(own_r * own_r);
            if (!isfinite(own_r2_d) || own_r2_d < 0.0 || own_r2_d > (double)(INT_MAX / 2)) {
                free(dia);
                rt_free(rt);
                return NULL;
            }
            int pidx = va * n_via_types + vb;
            rt->own_via_r2[pidx] = (int)own_r2_d;
            rt->own_via_r[pidx] = (int)ceil(sqrt((double)rt->own_via_r2[pidx]));
        }
    }

    for (int a = 0; a < C; a++) {
        for (int b = 0; b < C; b++) {
            long long d_ll;
            if (a >= K && b >= K) {
                int va = a - K, vb = b - K;
                int clr_ab = via_clearance_um[va] > via_clearance_um[vb] ? via_clearance_um[va] : via_clearance_um[vb];
                long long od_sep = ((long long)via_od_um[va] + (long long)via_od_um[vb]) / 2LL + (long long)clr_ab;
                long long dr_sep = ((long long)via_drill_um[va] + (long long)via_drill_um[vb]) / 2LL + (long long)hole_to_hole_um;
                d_ll = (dr_sep > od_sep ? dr_sep : od_sep) + 16LL;
            } else if (a >= K || b >= K) {
                int vt = (a >= K) ? (a - K) : (b - K);
                d_ll = (long long)via_clearance_um[vt] + ((long long)dia[a] + (long long)dia[b]) / 2LL + 16LL;
            } else {
                d_ll = (long long)clearance_um + ((long long)dia[a] + (long long)dia[b]) / 2LL + 16LL;
            }
            if (d_ll < 0 || d_ll > INT_MAX - step_um) {
                free(dia);
                rt_free(rt);
                return NULL;
            }
            int d_um = (int)d_ll;
            int rad = (d_um + step_um - 1) / step_um;
            if (rad < 0 || rad > (INT_MAX - 1) / 2) {
                free(dia);
                rt_free(rt);
                return NULL;
            }
            int rad_x = (rad < W) ? rad : (W - 1);
            int rad_y = (rad < H) ? rad : (H - 1);
            int span_x = 2 * rad_x + 1;
            int span_y = 2 * rad_y + 1;
            int cap = 0;
            if (mul_int_overflow(span_x, span_y, &cap) || cap <= 0) {
                free(dia);
                rt_free(rt);
                return NULL;
            }
            size_t arr_bytes = 0, lin_bytes = 0;
            if (mul_size_overflow((size_t)cap, sizeof(Offset), &arr_bytes) ||
                mul_size_overflow((size_t)cap, sizeof(int), &lin_bytes)) {
                free(dia);
                rt_free(rt);
                return NULL;
            }
            Offset *arr = (Offset *)malloc(arr_bytes);
            int *lin = (int *)malloc(lin_bytes);
            if (!arr || !lin) {
                free(arr);
                free(lin);
                free(dia);
                rt_free(rt);
                return NULL;
            }
            int cnt = 0;
            int max_abs = 0;
            long long d2_lim = (long long)d_um * (long long)d_um;
            long long step2 = (long long)step_um * (long long)step_um;
            for (int dy = -rad_y; dy <= rad_y; dy++) {
                long long dy2 = (long long)dy * (long long)dy;
                int ady = dy < 0 ? -dy : dy;
                if (ady >= H) continue;
                for (int dx = -rad_x; dx <= rad_x; dx++) {
                    int adx = dx < 0 ? -dx : dx;
                    if (adx >= W) continue;
                    long long dist2 = dy2 + (long long)dx * (long long)dx;
                    if (dist2 == 0 || (step2 > 0 && dist2 <= LLONG_MAX / step2 && step2 * dist2 < d2_lim)) {
                        long long off = (long long)dy * (long long)W + (long long)dx;
                        if (off < (long long)INT_MIN || off > (long long)INT_MAX) continue;
                        arr[cnt].dx = dx;
                        arr[cnt].dy = dy;
                        lin[cnt] = (int)off;
                        cnt++;
                        if (adx > max_abs) max_abs = adx;
                        if (ady > max_abs) max_abs = ady;
                    }
                }
            }
            int idx_ab = a * C + b;
            rt->deltas[idx_ab] = arr;
            rt->delta_lin[idx_ab] = lin;
            rt->delta_n[idx_ab] = cnt;
            rt->delta_rad[idx_ab] = max_abs;
        }
    }
    free(dia);
    return rt;
}

Router *rt_create(
    int W, int H, int L, int K,
    int step_um, int clearance_um,
    const int *width_um,
    int via_od_um, int via_clearance_um, int via_drill_um, int hole_to_hole_um,
    int16_t *fixed_base
) {
    int l_lo = 0;
    int l_hi = (L > 1) ? (L - 1) : 0;
    float cost_mul = 1.0f;
    int kind = 0;
    return rt_create_ex(
        W, H, L, K,
        step_um, clearance_um, width_um,
        1, &l_lo, &l_hi, &via_od_um, &via_clearance_um, &via_drill_um, &cost_mul, &kind,
        hole_to_hole_um, fixed_base, NULL
    );
}

void rt_clear_history(Router *rt) {
    if (!rt) return;
    memset(rt->hist, 0, (size_t)rt->M * sizeof(float));
    memset(rt->vhist, 0, (size_t)rt->n_via_types * (size_t)rt->N * sizeof(float));
}

void rt_decay(Router *rt, float factor) {
    if (!rt) return;
    float *restrict hist = rt->hist;
    float *restrict vhist = rt->vhist;
    const int M = rt->M;
    const size_t VN = (size_t)rt->n_via_types * (size_t)rt->N;
    for (int i = 0; i < M; i++) hist[i] *= factor;
    for (size_t i = 0; i < VN; i++) vhist[i] *= factor;
}

void rt_paint(Router *rt, const int *nodes, const int *widths, int size, int sign) {
    if (!rt || !nodes || !widths || size <= 0 || (sign != 1 && sign != -1)) return;
    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, V = rt->n_via_types;
    const int N = rt->N, M = rt->M, C = rt->max_w_classes;
    int32_t *occ_trk_all = rt->occ;
    int32_t *occ_via_all = rt->occ_via;

    for (int i = 0; i < size; i++) {
        int a = widths[i];
        int p = nodes[i];
        if (a < 0 || a >= C || p < 0 || p >= M) continue;
        int is_via_a = (a >= K);
        int vt_a = is_via_a ? (a - K) : -1;
        int lay = is_via_a ? 0 : (L == 2 ? (p >= N ? 1 : 0) : (p / N));
        int u = is_via_a ? (p % N) : (p - lay * N);
        int ux = u % W;
        int uy = u / W;
        int row_a = a * C;
        uint32_t mask_a = is_via_a ? rt->via_types[vt_a].span_mask : (1u << (uint32_t)lay);

        for (int b = 0; b < C; b++) {
            int idx_ab = row_a + b;
            int cnt = rt->delta_n[idx_ab];
            int rad = rt->delta_rad[idx_ab];
            int interior = (ux >= rad && ux < W - rad && uy >= rad && uy < H - rad);

            if (b >= K) {
                int vt_b = b - K;
                // Span overlap check: only stamp occ_via[vt_b] if a's layer/span intersects vt_b's span
                if ((mask_a & rt->via_types[vt_b].span_mask) == 0u) continue;
                int32_t *occ_vb = occ_via_all + (size_t)vt_b * (size_t)N;
                if (interior) {
                    const int *lin = rt->delta_lin[idx_ab];
                    int32_t *dst = occ_vb + u;
                    for (int t = 0; t < cnt; t++) {
                        sat_add_i32(&dst[lin[t]], sign);
                    }
                } else {
                    const Offset *offs = rt->deltas[idx_ab];
                    for (int t = 0; t < cnt; t++) {
                        int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                        if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                            sat_add_i32(&occ_vb[ny * W + nx], sign);
                        }
                    }
                }
            } else if (is_via_a) {
                int l_lo = rt->via_types[vt_a].l_lo;
                int l_hi = rt->via_types[vt_a].l_hi;
                int32_t *occ_b = occ_trk_all + (size_t)b * (size_t)M;
                if (interior) {
                    const int *lin = rt->delta_lin[idx_ab];
                    for (int l = l_lo; l <= l_hi; l++) {
                        int32_t *dst = occ_b + (size_t)l * (size_t)N + u;
                        for (int t = 0; t < cnt; t++) {
                            sat_add_i32(&dst[lin[t]], sign);
                        }
                    }
                } else {
                    const Offset *offs = rt->deltas[idx_ab];
                    for (int t = 0; t < cnt; t++) {
                        int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                        if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                            int base_u = ny * W + nx;
                            for (int l = l_lo; l <= l_hi; l++) {
                                sat_add_i32(&occ_b[(size_t)l * (size_t)N + (size_t)base_u], sign);
                            }
                        }
                    }
                }
            } else {
                int32_t *occ_bl = occ_trk_all + (size_t)b * (size_t)M + (size_t)lay * (size_t)N;
                if (interior) {
                    const int *lin = rt->delta_lin[idx_ab];
                    int32_t *dst = occ_bl + u;
                    for (int t = 0; t < cnt; t++) {
                        sat_add_i32(&dst[lin[t]], sign);
                    }
                } else {
                    const Offset *offs = rt->deltas[idx_ab];
                    for (int t = 0; t < cnt; t++) {
                        int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                        if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                            sat_add_i32(&occ_bl[ny * W + nx], sign);
                        }
                    }
                }
            }
        }
    }
    (void)V;
}

int rt_conflicts(Router *rt, const int *nodes, const int *widths, int size, float add_hist) {
    if (!rt || !nodes || !widths || size <= 0) return 0;
    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, V = rt->n_via_types;
    const int N = rt->N, M = rt->M, C = rt->max_w_classes;
    const int32_t *occ_trk = rt->occ;
    const int32_t *occ_via = rt->occ_via;
    float *hist = rt->hist;
    float *vhist = rt->vhist;
    int count = 0;

    for (int i = 0; i < size; i++) {
        int a = widths[i];
        int p = nodes[i];
        if (a < 0 || a >= C || p < 0 || p >= M) continue;
        int is_via = (a >= K);
        int vt = is_via ? (a - K) : -1;
        int hit = 0;
        if (is_via) {
            hit = (occ_via[(size_t)vt * (size_t)N + (size_t)(p % N)] > 0);
        } else {
            hit = (occ_trk[(size_t)a * (size_t)M + (size_t)p] > 0);
        }
        if (!hit) continue;
        count++;
        if (add_hist > 0.0f) {
            int lay = is_via ? 0 : (L == 2 ? (p >= N ? 1 : 0) : (p / N));
            int u = is_via ? (p % N) : (p - lay * N);
            int ux = u % W, uy = u / W;
            uint32_t mask_a = is_via ? rt->via_types[vt].span_mask : (1u << (uint32_t)lay);
            int l_lo = is_via ? rt->via_types[vt].l_lo : lay;
            int l_hi = is_via ? rt->via_types[vt].l_hi : lay;
            for (int dy = -3; dy <= 3; dy++) {
                int ny = uy + dy;
                if ((unsigned)ny >= (unsigned)H) continue;
                int dy2 = dy * dy;
                int row_u = ny * W + ux;
                for (int dx = -3; dx <= 3; dx++) {
                    int d2 = dx * dx + dy2;
                    if (d2 > 10) continue;
                    int nx = ux + dx;
                    if ((unsigned)nx >= (unsigned)W) continue;
                    int nu = row_u + dx;
                    float e = add_hist * (1.0f - 0.075f * (float)d2);
                    for (int vt2 = 0; vt2 < V; vt2++) {
                        if ((mask_a & rt->via_types[vt2].span_mask) != 0u) {
                            vhist[(size_t)vt2 * (size_t)N + (size_t)nu] += e;
                        }
                    }
                    for (int l = l_lo; l <= l_hi; l++) {
                        hist[(size_t)l * (size_t)N + (size_t)nu] += e;
                    }
                }
            }
        }
    }
    return count;
}

void rt_available(const Router *rt, int net, int w, uint8_t *ok_out) {
    if (!rt || !ok_out || w < 0 || w >= rt->max_w_classes) return;
    int is_via = (w >= rt->K);
    int count = is_via ? rt->N : rt->M;
    if (net <= 0 || net > INT16_MAX) {
        memset(ok_out, 0, (size_t)count);
        return;
    }
    if (is_via) {
        int vt = w - rt->K;
        const int16_t *fx = fixed_via_ptr(rt, vt);
        const int32_t *oc = rt->occ_via + (size_t)vt * (size_t)rt->N;
        for (int p = 0; p < count; p++) {
            int16_t fv = fx[p];
            ok_out[p] = ((fv == 0 || fv == net) && oc[p] == 0) ? 1 : 0;
        }
    } else {
        const int16_t *fx = rt->fixed + (size_t)w * (size_t)rt->M;
        const int32_t *oc = rt->occ + (size_t)w * (size_t)rt->M;
        for (int p = 0; p < count; p++) {
            int16_t fv = fx[p];
            ok_out[p] = ((fv == 0 || fv == net) && oc[p] == 0) ? 1 : 0;
        }
    }
}

static inline float octilinear_h(int x, int y, int tx, int ty) {
    int dx = x >= tx ? (x - tx) : (tx - x);
    int dy = y >= ty ? (y - ty) : (ty - y);
    return (dx > dy) ? ((float)dx + 0.41421356f * (float)dy) : ((float)dy + 0.41421356f * (float)dx);
}

static const int DX8[8] = {1, 0, -1, 0, 1, 1, -1, -1};
static const int DY8[8] = {0, 1, 0, -1, 1, -1, 1, -1};

int rt_route_branch_ex(
    Router *rt,
    int net,
    const int *starts, int n_starts,
    int target,
    int base_w, int wide_w,
    uint32_t layer_mask,
    float present,
    const float *layer_costs,
    float turn_cost,
    float hf,
    float via_cost,
    const int *own_vias, const int *own_via_types, int n_own_vias,
    const float *phys_cost,
    const float *phys_cost_x,
    const float *phys_cost_y,
    int *out_nodes, int *out_widths, int *out_via_types, int max_out
) {
    if (!rt || !layer_costs || !out_nodes || !out_widths || max_out <= 0) return -1;
    if (net <= 0 || net > INT16_MAX) return -1;
    if (n_starts < 0 || (n_starts > 0 && !starts)) return -1;
    if (n_own_vias < 0 || (n_own_vias > 0 && !own_vias)) return -1;

    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, V = rt->n_via_types;
    const int N = rt->N, M = rt->M;
    if (base_w < 0 || base_w >= K || wide_w < 0 || wide_w >= K) return -1;
    if (target < 0 || target >= M) return -1;
    if (L > 31) return -1;

    const int strict = (present > 9999.0f);
    const int use_wide = (wide_w != base_w);
    const int use_hv = (phys_cost_x != NULL && phys_cost_y != NULL);
    const int st = next_stamp(rt);
    rt->heap_len = 0;

    const int t_lay = (L == 1) ? 0 : (L == 2 ? (target >= N ? 1 : 0) : (target / N));
    const int tu = target - t_lay * N;
    const int tx = tu % W, ty = tu / W;

    stamp_own_vias_ex(rt, own_vias, own_via_types, n_own_vias, st);

    const int16_t *fixed_base = rt->fixed + (size_t)base_w * (size_t)M;
    const int16_t *fixed_wide = rt->fixed + (size_t)wide_w * (size_t)M;
    const int32_t *occ_base = rt->occ + (size_t)base_w * (size_t)M;
    const int32_t *occ_wide = rt->occ + (size_t)wide_w * (size_t)M;
    const int32_t *occ_via_all = rt->occ_via;
    const float *hist = rt->hist;
    const float *vhist_all = rt->vhist;
    int *seen = rt->seen;
    int *done = rt->done;
    int *parent = rt->parent;
    int *which = rt->which;
    int *via_used = rt->via_used;
    float *cost = rt->cost;
    const int *via_block_all = rt->via_block;
    const float half_via_cost = via_cost * rt->min_via_cost_mul * 0.5f;
    const int STEP8[8] = {1, W, -1, -W, W + 1, -W + 1, W - 1, -W - 1};

    for (int i = 0; i < n_starts; i++) {
        int p = starts[i];
        if (p < 0 || p >= M) continue;
        int pl = (L == 1) ? 0 : (L == 2 ? (p >= N ? 1 : 0) : (p / N));
        if (!((layer_mask >> pl) & 1u)) continue;
        if (seen[p] == st) continue;
        if (is_blocked_val(fixed_base[p], net)) continue;
        if (strict && occ_base[p] > 0) continue;
        int pu = p - pl * N;
        float h = octilinear_h(pu % W, pu / W, tx, ty) + (pl != t_lay ? half_via_cost : 0.0f);
        seen[p] = st;
        cost[p] = 0.0f;
        parent[p] = -1;
        via_used[p] = -1;
        which[p] = (use_wide && !is_blocked_val(fixed_wide[p], net) && occ_wide[p] == 0) ? wide_w : base_w;
        if (heap_push(rt, p, 0.0f, h * hf) != 0) return -1;
    }

    while (rt->heap_len > 0) {
        Entry e = heap_pop(rt);
        int p = e.p;
        if (done[p] == st) continue;
        done[p] = st;

        if (p == target) {
            int r = 0;
            while (p >= 0 && r < max_out) {
                out_nodes[r] = p;
                out_widths[r] = which[p];
                if (out_via_types) out_via_types[r] = via_used[p];
                r++;
                p = parent[p];
            }
            return r;
        }

        const int pl = (L == 1) ? 0 : (L == 2 ? (p >= N ? 1 : 0) : (p / N));
        const int lay_lo = pl * N;
        const int lay_hi = lay_lo + N;
        const int pu = p - lay_lo;
        const int px = pu % W, py = pu / W;
        const int par = parent[p];
        const int same_lay_par = (par >= lay_lo && par < lay_hi);
        const int last_step = same_lay_par ? (p - par) : 0;
        const float lmul = 1.0f + layer_costs[pl];
        const float diag_lmul = 1.41421356f * lmul;
        const float lay_via_pen = (pl != t_lay) ? half_via_cost : 0.0f;
        const float base_g = e.g;

        for (int j = 0; j < 8; j++) {
            int nx = px + DX8[j], ny = py + DY8[j];
            if ((unsigned)nx >= (unsigned)W || (unsigned)ny >= (unsigned)H) continue;
            int step_d = STEP8[j];
            int q = p + step_d;
            if (done[q] == st || is_blocked_val(fixed_base[q], net)) continue;
            int clash = occ_base[q] > 0;
            if (clash && strict) continue;

            float step_c = (j < 4) ? lmul : diag_lmul;
            if (use_hv) {
                if (j == 0 || j == 2) {
                    step_c *= phys_cost_x[q];
                } else if (j == 1 || j == 3) {
                    step_c *= phys_cost_y[q];
                } else {
                    step_c *= 0.5f * (phys_cost_x[q] + phys_cost_y[q]);
                }
            } else if (phys_cost) {
                step_c *= phys_cost[q];
            }
            float g = base_g + step_c;
            if (last_step != 0 && last_step != step_d) g += turn_cost;
            if (seen[q] == st && cost[q] <= g) continue;

            int w_pick = base_w;
            if (use_wide) {
                if (!is_blocked_val(fixed_wide[q], net) && occ_wide[q] == 0) {
                    w_pick = wide_w;
                } else {
                    g += 0.85f;
                }
            }
            g += hist[q] + (clash ? present : 0.0f);
            if (seen[q] != st || cost[q] > g) {
                cost[q] = g;
                seen[q] = st;
                parent[q] = p;
                which[q] = w_pick;
                via_used[q] = -1;
                float h = octilinear_h(nx, ny, tx, ty) + lay_via_pen;
                if (heap_push(rt, q, g, g + hf * h) != 0) return -1;
            }
        }

        // Span-aware via transitions across all configured via technologies
        uint32_t other_mask = layer_mask & ~(1u << pl);
        if (!other_mask) continue;
        if (par >= 0 && !same_lay_par) continue;  // no consecutive vias at same xy
        float h_xy = octilinear_h(px, py, tx, ty);

        for (int vt = 0; vt < V; vt++) {
            const ViaTypeC *vspec = &rt->via_types[vt];
            if (!((vspec->span_mask >> (uint32_t)pl) & 1u)) continue;
            uint32_t dest_mask = other_mask & vspec->span_mask;
            if (!dest_mask) continue;

            size_t v_off = (size_t)vt * (size_t)N + (size_t)pu;
            if (via_block_all[v_off] == st) continue;
            const int16_t *f_via = fixed_via_ptr(rt, vt);
            if (is_blocked_val(f_via[pu], net)) continue;
            int vclash = occ_via_all[v_off] > 0;
            if (vclash && strict) continue;

            float vg_base = base_g + via_cost * vspec->cost_mul
                          + vhist_all[v_off] * 2.5f
                          + (vclash ? present * 4.5f : 0.0f);

            for (int nl = vspec->l_lo; nl <= vspec->l_hi; nl++) {
                if (!((dest_mask >> (uint32_t)nl) & 1u)) continue;
                int q = nl * N + pu;
                if (done[q] == st || is_blocked_val(fixed_base[q], net)) continue;
                int qclash = occ_base[q] > 0;
                if (strict && qclash) continue;
                float g = vg_base + (qclash ? present : 0.0f);
                if (seen[q] != st || cost[q] > g) {
                    cost[q] = g;
                    seen[q] = st;
                    parent[q] = p;
                    which[q] = base_w;
                    via_used[q] = vt;
                    float h = h_xy + (nl != t_lay ? half_via_cost : 0.0f);
                    if (heap_push(rt, q, g, g + hf * h) != 0) return -1;
                }
            }
        }
    }
    return 0;
}

int rt_route_branch(
    Router *rt,
    int net,
    const int *starts, int n_starts,
    int target,
    int base_w, int wide_w,
    uint32_t layer_mask,
    float present,
    const float *layer_costs,
    float turn_cost,
    float hf,
    float via_cost,
    const int *own_vias, int n_own_vias,
    const float *phys_cost,
    int *out_nodes, int *out_widths, int max_out
) {
    return rt_route_branch_ex(
        rt, net, starts, n_starts, target, base_w, wide_w, layer_mask,
        present, layer_costs, turn_cost, hf, via_cost,
        own_vias, NULL, n_own_vias,
        phys_cost, NULL, NULL,
        out_nodes, out_widths, NULL, max_out
    );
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
    if (!rt || !layer_costs || !out_nodes || !out_widths || !out_via_u || max_out <= 0) return -1;
    if (net <= 0 || net > INT16_MAX) return -1;
    if (n_own_vias < 0 || (n_own_vias > 0 && !own_vias)) return -1;

    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M;
    if (base_w < 0 || base_w >= K) return -1;

    const int strict = (present > 9999.0f);
    const int st = next_stamp(rt);
    rt->heap_len = 0;
    *out_via_u = -1;

    if (start < 0 || start >= M) return 0;
    const int sl = (L == 1) ? 0 : (L == 2 ? (start >= N ? 1 : 0) : (start / N));
    const int lay_lo = sl * N;
    const int16_t *fixed_base = rt->fixed + (size_t)base_w * (size_t)M;
    const int16_t *fixed_via = fixed_via_ptr(rt, 0);
    const int32_t *occ_base = rt->occ + (size_t)base_w * (size_t)M;
    const int32_t *occ_via = rt->occ_via;  // via type 0 = through-via
    if (is_blocked_val(fixed_base[start], net)) return 0;
    if (strict && occ_base[start] > 0) return 0;

    stamp_own_vias_ex(rt, own_vias, NULL, n_own_vias, st);

    const float *hist = rt->hist;
    const float *vhist = rt->vhist;
    int *seen = rt->seen;
    int *done = rt->done;
    int *parent = rt->parent;
    int *which = rt->which;
    float *cost = rt->cost;
    const int *via_block = rt->via_block;
    const int STEP8[8] = {1, W, -1, -W, W + 1, -W + 1, W - 1, -W - 1};

    seen[start] = st;
    cost[start] = 0.0f;
    parent[start] = -1;
    which[start] = base_w;
    if (heap_push(rt, start, 0.0f, 0.0f) != 0) return -1;

    float best_score = 1e30f;
    int best_at = -1;
    int best_uses_via = 0;
    const float lmul = 1.0f + layer_costs[sl];
    const float diag_lmul = 1.41421356f * lmul;

    while (rt->heap_len > 0) {
        Entry e = heap_pop(rt);
        int p = e.p;
        if (done[p] == st) continue;
        done[p] = st;
        if (e.g >= best_score) break;

        if (target_mask && target_mask[p]) {
            best_score = e.g;
            best_at = p;
            best_uses_via = 0;
            break;
        }

        int pu = p - lay_lo;
        if (via_block[pu] != st && !is_blocked_val(fixed_via[pu], net) && !(strict && occ_via[pu] > 0)) {
            float vsc = e.g + via_cost + vhist[pu] * 2.5f + (occ_via[pu] > 0 ? present * 5.0f : 0.0f);
            if (vsc < best_score) {
                best_score = vsc;
                best_at = p;
                best_uses_via = 1;
            }
        }

        int px = pu % W, py = pu / W;
        int par = parent[p];
        int last_step = (par < 0) ? 0 : (p - par);
        for (int j = 0; j < 8; j++) {
            int nx = px + DX8[j], ny = py + DY8[j];
            if ((unsigned)nx >= (unsigned)W || (unsigned)ny >= (unsigned)H) continue;
            int step_d = STEP8[j];
            int q = p + step_d;
            if (done[q] == st || is_blocked_val(fixed_base[q], net)) continue;
            int clash = occ_base[q] > 0;
            if (clash && strict) continue;
            float g = e.g + ((j < 4) ? lmul : diag_lmul);
            if (last_step != 0 && last_step != step_d) g += turn_cost;
            g += hist[q] + (clash ? present : 0.0f);
            if (g >= best_score) continue;
            if (seen[q] != st || cost[q] > g) {
                cost[q] = g;
                seen[q] = st;
                parent[q] = p;
                which[q] = base_w;
                if (heap_push(rt, q, g, g) != 0) return -1;
            }
        }
    }

    if (best_at < 0) return 0;
    if (best_uses_via) *out_via_u = best_at - lay_lo;
    int r = 0;
    int p = best_at;
    while (p >= 0 && r < max_out) {
        out_nodes[r] = p;
        out_widths[r] = which[p];
        r++;
        p = parent[p];
    }
    return r;
}
