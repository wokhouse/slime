// Reusable dynamic multi-layer, multi-width negotiated PCB routing kernel.
// Compiled with: zig cc -O3 -Wall -Wextra -shared -fPIC -o libslime_route.so kernel.c -lm
#include <limits.h>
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
    int32_t *occ;             // (K+1)*M int32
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
    Offset **deltas;          // (K+1)*(K+1) arrays of (dx, dy)
    int **delta_lin;          // (K+1)*(K+1) arrays of precomputed linear (dy*W + dx) offsets
    int *delta_n;             // (K+1)*(K+1) counts
    int *delta_rad;           // (K+1)*(K+1) max(|dx|, |dy|) radius for interior fast-path
    int own_via_r2;           // squared cell radius for same-net via spacing
    int own_via_r;            // ceil(sqrt(own_via_r2))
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

static int next_stamp(Router *rt) {
    if (rt->stamp >= INT_MAX - 1) {
        memset(rt->seen, 0, (size_t)rt->M * sizeof(int));
        memset(rt->done, 0, (size_t)rt->M * sizeof(int));
        memset(rt->via_block, 0, (size_t)rt->N * sizeof(int));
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

static inline void stamp_own_vias(
    Router *rt,
    const int *own_vias,
    int n_own_vias,
    int st
) {
    if (n_own_vias <= 0) return;
    const int W = rt->W, H = rt->H, N = rt->N, M = rt->M;
    const int vr = rt->own_via_r;
    const long long r2_lim = (long long)rt->own_via_r2;
    int *via_block = rt->via_block;

    for (int i = 0; i < n_own_vias; i++) {
        int ov = own_vias[i];
        if (ov < 0 || ov >= M) continue;
        int vu = ov % N;
        int vx = vu % W, vy = vu / W;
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
    free(rt->deltas);
    free(rt->delta_lin);
    free(rt->delta_n);
    free(rt->delta_rad);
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

Router *rt_create(
    int W, int H, int L, int K,
    int step_um, int clearance_um,
    const int *width_um,
    int via_od_um, int via_clearance_um, int via_drill_um, int hole_to_hole_um,
    int16_t *fixed_base
) {
    if (W <= 0 || H <= 0 || L <= 0 || L > 31 || K <= 0 || K > 1024 || step_um <= 0) return NULL;
    if (clearance_um < 0 || via_od_um <= 0 || via_clearance_um < 0 || via_drill_um < 0 || hole_to_hole_um < 0) return NULL;
    if (!width_um || !fixed_base) return NULL;
    for (int i = 0; i < K; i++) {
        if (width_um[i] <= 0) return NULL;
    }

    int N = 0, M = 0;
    if (mul_int_overflow(W, H, &N) || N <= 0) return NULL;
    if (mul_int_overflow(L, N, &M) || M <= 0) return NULL;

    int C = K + 1;
    int CC = 0;
    if (mul_int_overflow(C, C, &CC) || CC <= 0) return NULL;

    size_t tot_occ = 0;
    if (mul_size_overflow((size_t)C, (size_t)M, &tot_occ)) return NULL;
    size_t occ_bytes = 0;
    if (mul_size_overflow(tot_occ, sizeof(int32_t), &occ_bytes)) return NULL;
    (void)occ_bytes;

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
    rt->N = N;
    rt->M = M;
    rt->step_um = step_um;
    rt->max_w_classes = C;
    rt->fixed = fixed_base;
    rt->heap_cap = heap_cap;

    rt->occ = (int32_t *)calloc(tot_occ, sizeof(int32_t));
    rt->hist = (float *)calloc((size_t)M, sizeof(float));
    rt->vhist = (float *)calloc((size_t)N, sizeof(float));
    rt->seen = (int *)calloc((size_t)M, sizeof(int));
    rt->done = (int *)calloc((size_t)M, sizeof(int));
    rt->parent = (int *)calloc((size_t)M, sizeof(int));
    rt->which = (int *)calloc((size_t)M, sizeof(int));
    rt->cost = (float *)calloc((size_t)M, sizeof(float));
    rt->via_block = (int *)calloc((size_t)N, sizeof(int));
    rt->heap = (Entry *)malloc(heap_bytes);
    rt->deltas = (Offset **)calloc((size_t)CC, sizeof(Offset *));
    rt->delta_lin = (int **)calloc((size_t)CC, sizeof(int *));
    rt->delta_n = (int *)calloc((size_t)CC, sizeof(int));
    rt->delta_rad = (int *)calloc((size_t)CC, sizeof(int));

    if (!rt->occ || !rt->hist || !rt->vhist || !rt->seen || !rt->done ||
        !rt->parent || !rt->which || !rt->cost || !rt->via_block ||
        !rt->heap || !rt->deltas || !rt->delta_lin || !rt->delta_n || !rt->delta_rad) {
        rt_free(rt);
        return NULL;
    }

    int *dia = (int *)malloc((size_t)C * sizeof(int));
    if (!dia) {
        rt_free(rt);
        return NULL;
    }
    for (int i = 0; i < K; i++) dia[i] = width_um[i];
    dia[K] = via_od_um;

    long long via_self_ll = (long long)via_od_um + (long long)via_clearance_um;
    long long drill_self_ll = (long long)via_drill_um + (long long)hole_to_hole_um;
    if (drill_self_ll > via_self_ll) via_self_ll = drill_self_ll;
    if (via_self_ll > INT_MAX - 16) {
        free(dia);
        rt_free(rt);
        return NULL;
    }
    int via_self_um = (int)via_self_ll;

    double own_r = ((double)via_self_um + 10.0) / (double)step_um;
    double own_r2_d = ceil(own_r * own_r);
    if (!isfinite(own_r2_d) || own_r2_d < 0.0 || own_r2_d > (double)(INT_MAX / 2)) {
        free(dia);
        rt_free(rt);
        return NULL;
    }
    rt->own_via_r2 = (int)own_r2_d;
    rt->own_via_r = (int)ceil(sqrt((double)rt->own_via_r2));

    for (int a = 0; a < C; a++) {
        for (int b = 0; b < C; b++) {
            long long d_ll;
            if (a == K && b == K) {
                d_ll = (long long)via_self_um + 16LL;
            } else if (a == K || b == K) {
                d_ll = (long long)via_clearance_um + ((long long)dia[a] + (long long)dia[b]) / 2LL + 16LL;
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

void rt_clear_history(Router *rt) {
    if (!rt) return;
    memset(rt->hist, 0, (size_t)rt->M * sizeof(float));
    memset(rt->vhist, 0, (size_t)rt->N * sizeof(float));
}

void rt_decay(Router *rt, float factor) {
    if (!rt) return;
    float *restrict hist = rt->hist;
    float *restrict vhist = rt->vhist;
    const int M = rt->M, N = rt->N;
    for (int i = 0; i < M; i++) hist[i] *= factor;
    for (int i = 0; i < N; i++) vhist[i] *= factor;
}

void rt_paint(Router *rt, const int *nodes, const int *widths, int size, int sign) {
    if (!rt || !nodes || !widths || size <= 0 || (sign != 1 && sign != -1)) return;
    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M, C = K + 1;
    int32_t *occ_base_all = rt->occ;
    for (int i = 0; i < size; i++) {
        int a = widths[i];
        int p = nodes[i];
        if (a < 0 || a > K || p < 0 || p >= M) continue;
        int lay = (a == K) ? 0 : (L == 2 ? (p >= N ? 1 : 0) : (p / N));
        int u = (a == K) ? (p % N) : (p - lay * N);
        int ux = u % W;
        int uy = u / W;
        int row_a = a * C;
        for (int b = 0; b < C; b++) {
            int idx_ab = row_a + b;
            int cnt = rt->delta_n[idx_ab];
            int rad = rt->delta_rad[idx_ab];
            int interior = (ux >= rad && ux < W - rad && uy >= rad && uy < H - rad);
            int32_t *occ_b = occ_base_all + (size_t)b * (size_t)M;
            if (b == K) {
                if (interior) {
                    const int *lin = rt->delta_lin[idx_ab];
                    int32_t *dst = occ_b + u;
                    for (int t = 0; t < cnt; t++) {
                        sat_add_i32(&dst[lin[t]], sign);
                    }
                } else {
                    const Offset *offs = rt->deltas[idx_ab];
                    for (int t = 0; t < cnt; t++) {
                        int nx = ux + offs[t].dx, ny = uy + offs[t].dy;
                        if ((unsigned)nx < (unsigned)W && (unsigned)ny < (unsigned)H) {
                            sat_add_i32(&occ_b[ny * W + nx], sign);
                        }
                    }
                }
            } else if (a == K) {
                if (interior) {
                    const int *lin = rt->delta_lin[idx_ab];
                    for (int l = 0; l < L; l++) {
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
                            for (int l = 0; l < L; l++) {
                                sat_add_i32(&occ_b[(size_t)l * (size_t)N + (size_t)base_u], sign);
                            }
                        }
                    }
                }
            } else {
                int32_t *occ_bl = occ_b + (size_t)lay * (size_t)N;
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
}

int rt_conflicts(Router *rt, const int *nodes, const int *widths, int size, float add_hist) {
    if (!rt || !nodes || !widths || size <= 0) return 0;
    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M;
    const int32_t *occ_all = rt->occ;
    float *hist = rt->hist;
    float *vhist = rt->vhist;
    int count = 0;
    for (int i = 0; i < size; i++) {
        int a = widths[i];
        int p = nodes[i];
        if (a < 0 || a > K || p < 0 || p >= M) continue;
        int idx = (a == K) ? (p % N) : p;
        if (occ_all[(size_t)a * (size_t)M + (size_t)idx] <= 0) continue;
        count++;
        if (add_hist > 0.0f) {
            int lay = (a == K) ? 0 : (L == 2 ? (p >= N ? 1 : 0) : (p / N));
            int u = (a == K) ? (p % N) : (p - lay * N);
            int ux = u % W, uy = u / W;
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
                    vhist[nu] += e;
                    if (a == K) {
                        for (int l = 0; l < L; l++) hist[l * N + nu] += e;
                    } else {
                        hist[lay * N + nu] += e;
                    }
                }
            }
        }
    }
    return count;
}

void rt_available(const Router *rt, int net, int w, uint8_t *ok_out) {
    if (!rt || !ok_out || w < 0 || w > rt->K) return;
    int count = (w == rt->K) ? rt->N : rt->M;
    if (net <= 0 || net > INT16_MAX) {
        memset(ok_out, 0, (size_t)count);
        return;
    }
    const int16_t *fx = rt->fixed + (size_t)w * (size_t)rt->M;
    const int32_t *oc = rt->occ + (size_t)w * (size_t)rt->M;
    for (int p = 0; p < count; p++) {
        int16_t fv = fx[p];
        ok_out[p] = ((fv == 0 || fv == net) && oc[p] == 0) ? 1 : 0;
    }
}

static inline float octilinear_h(int x, int y, int tx, int ty) {
    int dx = x >= tx ? (x - tx) : (tx - x);
    int dy = y >= ty ? (y - ty) : (ty - y);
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
    if (!rt || !layer_costs || !out_nodes || !out_widths || max_out <= 0) return -1;
    if (net <= 0 || net > INT16_MAX) return -1;
    if (n_starts < 0 || (n_starts > 0 && !starts)) return -1;
    if (n_own_vias < 0 || (n_own_vias > 0 && !own_vias)) return -1;

    const int W = rt->W, H = rt->H, L = rt->L, K = rt->K, N = rt->N, M = rt->M;
    if (base_w < 0 || base_w >= K || wide_w < 0 || wide_w >= K) return -1;
    if (target < 0 || target >= M) return -1;
    if (L > 31) return -1;

    const int strict = (present > 9999.0f);
    const int use_wide = (wide_w != base_w);
    const int st = next_stamp(rt);
    rt->heap_len = 0;

    const int t_lay = (L == 1) ? 0 : (L == 2 ? (target >= N ? 1 : 0) : (target / N));
    const int tu = target - t_lay * N;
    const int tx = tu % W, ty = tu / W;

    stamp_own_vias(rt, own_vias, n_own_vias, st);

    const int16_t *fixed_base = rt->fixed + (size_t)base_w * (size_t)M;
    const int16_t *fixed_wide = rt->fixed + (size_t)wide_w * (size_t)M;
    const int16_t *fixed_via = rt->fixed + (size_t)K * (size_t)M;
    const int32_t *occ_base = rt->occ + (size_t)base_w * (size_t)M;
    const int32_t *occ_wide = rt->occ + (size_t)wide_w * (size_t)M;
    const int32_t *occ_via = rt->occ + (size_t)K * (size_t)M;
    const float *hist = rt->hist;
    const float *vhist = rt->vhist;
    int *seen = rt->seen;
    int *done = rt->done;
    int *parent = rt->parent;
    int *which = rt->which;
    float *cost = rt->cost;
    const int *via_block = rt->via_block;
    const float half_via_cost = via_cost * 0.5f;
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
            if (phys_cost) step_c *= phys_cost[q];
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
                float h = octilinear_h(nx, ny, tx, ty) + lay_via_pen;
                if (heap_push(rt, q, g, g + hf * h) != 0) return -1;
            }
        }

        // Through-via transition to any other permitted routing layer
        uint32_t other_mask = layer_mask & ~(1u << pl);
        if (!other_mask) continue;
        if (par >= 0 && !same_lay_par) continue;  // no consecutive vias at same xy
        if (via_block[pu] == st || is_blocked_val(fixed_via[pu], net)) continue;
        int vclash = occ_via[pu] > 0;
        if (vclash && strict) continue;
        float vg_base = base_g + via_cost + vhist[pu] * 2.5f + (vclash ? present * 4.5f : 0.0f);
        float h_xy = octilinear_h(px, py, tx, ty);
        for (int nl = 0; nl < L; nl++) {
            if (!((other_mask >> nl) & 1u)) continue;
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
                float h = h_xy + (nl != t_lay ? half_via_cost : 0.0f);
                if (heap_push(rt, q, g, g + hf * h) != 0) return -1;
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
    const int16_t *fixed_via = rt->fixed + (size_t)K * (size_t)M;
    const int32_t *occ_base = rt->occ + (size_t)base_w * (size_t)M;
    const int32_t *occ_via = rt->occ + (size_t)K * (size_t)M;
    if (is_blocked_val(fixed_base[start], net)) return 0;
    if (strict && occ_base[start] > 0) return 0;

    stamp_own_vias(rt, own_vias, n_own_vias, st);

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
