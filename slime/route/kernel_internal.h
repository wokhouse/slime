// Shared internal structures for libslime_route (kernel.c + pair_kernel.c).
#ifndef SLIME_ROUTE_KERNEL_INTERNAL_H
#define SLIME_ROUTE_KERNEL_INTERNAL_H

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
    // Reusable stamp-cleared scratch workspace for pair_kernel.c (zero per-call malloc/init!)
    float *dp_g;
    int32_t *dp_parent;
    int32_t *dp_seen;
    int32_t *dp_closed;
    uint8_t *dp_mv;
    int dp_cap;
    int32_t dp_stamp;
    void *dp_heap;
    int dp_heap_cap;
} Router;

#endif // SLIME_ROUTE_KERNEL_INTERNAL_H
