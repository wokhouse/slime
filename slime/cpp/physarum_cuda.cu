// CUDA GPU-accelerated 2-layer multi-commodity Physarum solver (PH01/PHR1).
// Uses warm-started batched Jacobi-Preconditioned Conjugate Gradient across all K commodities
// simultaneously with 4-way commodity register tiling, periodic adaptive residual convergence
// checking, per-commodity freeze, and zero inner-loop device-to-device z-vector storage.
#include "slime_capi.h"
#include "slime_proto.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#if __cplusplus >= 202002L
#include <bit>
static_assert(std::endian::native == std::endian::little, "physarum_cuda.cu requires little-endian host");
#elif defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "physarum_cuda.cu requires little-endian host");
#endif

namespace {

using slime::proto::kConductanceMax;
using slime::proto::kConductanceMin;
using slime::proto::kDiagLenFactor;
using slime::proto::kEdgeCap;
using slime::proto::kMaxCommodities;
using slime::proto::kMaxGridDim;
using slime::proto::kMaxIters;
using slime::proto::kMaxPhysarumElements;
using slime::proto::kNormPctNet;
using slime::proto::kNormPctTotal;
using slime::proto::kPinEps;
using slime::proto::kSatK;
using slime::proto::kViaCap;
using slime::proto::kViaResistGate;

// Adaptive PCG convergence settings:
// Check preconditioned relative residual sqrt(rz / bz) < tol every kPcgCheckInterval steps.
// Intermediate ODE iterations use kPcgRelTolMid (fast while conductances evolve at dt ~ 0.45),
// tightening to kPcgRelTolFinal on the final two iterations for high-accuracy extracted flows.
// Converged commodities freeze immediately; hard/high-contrast grids can run up to the higher
// adaptive cap instead of stalling at a fixed low step count.
constexpr float kPcgRelTolMid = 6e-3f;
constexpr float kPcgRelTolFinal = 1e-3f;
constexpr float kPcgAbsFloor = 1e-24f;
constexpr int kPcgCheckInterval = 16;
constexpr int kPcgMaxStepsCold = 320;
constexpr int kPcgMaxStepsWarm = 224;

#define CUDA_OK(call)                                                     \
    do {                                                                  \
        cudaError_t err__ = (call);                                       \
        if (err__ != cudaSuccess) {                                       \
            err_out = std::string("CUDA error: ") + cudaGetErrorString(err__); \
            goto cleanup;                                                 \
        }                                                                 \
    } while (0)

// Edge arrays (all size M = L * ny * nx):
//   ex[l,y,x]: edge (x,y) <-> (x+1,y)
//   ey[l,y,x]: edge (x,y) <-> (x,y+1)
//   ed1[l,y,x]: edge (x,y) <-> (x+1,y+1)
//   ed2[l,y,x]: edge (x,y+1) <-> (x+1,y)
//   ev[y,x]: vertical via edge (l=0,x,y) <-> (l=1,x,y) [size N = ny*nx]

__global__ void k_init_lengths(
    int nx, int ny, int nl, float pitch_mm, float via_len_mm,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ resist,
    float* __restrict__ len_x, float* __restrict__ len_y,
    float* __restrict__ len_d1, float* __restrict__ len_d2,
    float* __restrict__ len_v,
    float* __restrict__ dx, float* __restrict__ dy,
    float* __restrict__ dd1, float* __restrict__ dd2,
    float* __restrict__ dv
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny;
    int M = nl * N;
    if (idx >= M) return;
    int l = idx / N;
    int rem = idx - l * N;
    int y = rem / nx;
    int x = rem - y * nx;
    uint8_t v0 = valid[idx];
    float r0 = resist[idx];

    // +X
    if (v0 && x + 1 < nx && valid[idx + 1]) {
        len_x[idx] = pitch_mm * 0.5f * (r0 + resist[idx + 1]);
        dx[idx] = 1.0f;
    } else {
        len_x[idx] = 0.0f;
        dx[idx] = 0.0f;
    }
    // +Y
    if (v0 && y + 1 < ny && valid[idx + nx]) {
        len_y[idx] = pitch_mm * 0.5f * (r0 + resist[idx + nx]);
        dy[idx] = 1.0f;
    } else {
        len_y[idx] = 0.0f;
        dy[idx] = 0.0f;
    }
    // +X+Y
    if (v0 && x + 1 < nx && y + 1 < ny && valid[idx + nx + 1]) {
        len_d1[idx] = pitch_mm * kDiagLenFactor * 0.5f * (r0 + resist[idx + nx + 1]);
        dd1[idx] = 1.0f;
    } else {
        len_d1[idx] = 0.0f;
        dd1[idx] = 0.0f;
    }
    // (x,y+1) <-> (x+1,y)
    if (x + 1 < nx && y + 1 < ny && valid[idx + nx] && valid[idx + 1]) {
        len_d2[idx] = pitch_mm * kDiagLenFactor * 0.5f * (resist[idx + nx] + resist[idx + 1]);
        dd2[idx] = 1.0f;
    } else {
        len_d2[idx] = 0.0f;
        dd2[idx] = 0.0f;
    }
    // Via edge (layer 0 -> layer 1)
    if (l == 0) {
        if (nl >= 2 && v0 && valid[N + rem] && r0 < kViaResistGate) {
            len_v[rem] = via_len_mm;
            dv[rem] = 1.0f;
        } else {
            len_v[rem] = 0.0f;
            dv[rem] = 0.0f;
        }
    }
}

__global__ void k_compute_weights_and_diag(
    int nx, int ny, int nl,
    const float* __restrict__ len_x, const float* __restrict__ len_y,
    const float* __restrict__ len_d1, const float* __restrict__ len_d2,
    const float* __restrict__ len_v,
    const float* __restrict__ dx, const float* __restrict__ dy,
    const float* __restrict__ dd1, const float* __restrict__ dd2,
    const float* __restrict__ dv,
    float* __restrict__ wx, float* __restrict__ wy,
    float* __restrict__ wd1, float* __restrict__ wd2,
    float* __restrict__ wv
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny;
    int M = nl * N;
    if (idx >= M) return;
    wx[idx] = (len_x[idx] > 0.0f) ? (dx[idx] / len_x[idx]) : 0.0f;
    wy[idx] = (len_y[idx] > 0.0f) ? (dy[idx] / len_y[idx]) : 0.0f;
    wd1[idx] = (len_d1[idx] > 0.0f) ? (dd1[idx] / len_d1[idx]) : 0.0f;
    wd2[idx] = (len_d2[idx] > 0.0f) ? (dd2[idx] / len_d2[idx]) : 0.0f;
    if (idx < N) {
        wv[idx] = (len_v[idx] > 0.0f) ? (dv[idx] / len_v[idx]) : 0.0f;
    }
}

__global__ void k_build_inv_diag(
    int nx, int ny, int nl,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    float* __restrict__ inv_diag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny;
    int M = nl * N;
    if (idx >= M) return;
    if (!valid[idx]) {
        inv_diag[idx] = 0.0f;
        return;
    }
    int l = idx / N;
    int rem = idx - l * N;
    int y = rem / nx;
    int x = rem - y * nx;
    float d = kPinEps;
    d += wx[idx];
    if (x > 0) d += wx[idx - 1];
    d += wy[idx];
    if (y > 0) d += wy[idx - nx];
    d += wd1[idx];
    if (x > 0 && y > 0) d += wd1[idx - nx - 1];
    if (x > 0 && y + 1 < ny) d += wd2[idx - 1];
    if (y > 0 && x + 1 < nx) d += wd2[idx - nx];
    if (nl >= 2) d += wv[rem];
    inv_diag[idx] = (d > 1e-12f) ? (1.0f / d) : 0.0f;
}

__device__ __forceinline__ float apply_laplacian_at(
    int k_off, int idx, int l, int rem, int x, int y, int nx, int ny, int nl, int N,
    const float* __restrict__ vec,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv
) {
    float vc = vec[k_off + idx];
    float acc = kPinEps * vc;
    float w;
    w = wx[idx]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx + 1]);
    if (x > 0) { w = wx[idx - 1]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx - 1]); }
    w = wy[idx]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx + nx]);
    if (y > 0) { w = wy[idx - nx]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx - nx]); }
    w = wd1[idx]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx + nx + 1]);
    if (x > 0 && y > 0) { w = wd1[idx - nx - 1]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx - nx - 1]); }
    if (x > 0 && y + 1 < ny) { w = wd2[idx - 1]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx + nx - 1]); }
    if (y > 0 && x + 1 < nx) { w = wd2[idx - nx]; if (w > 0.0f) acc += w * (vc - vec[k_off + idx - nx + 1]); }
    if (nl >= 2) {
        w = wv[rem];
        if (w > 0.0f) {
            int other = (1 - l) * N + rem;
            acc += w * (vc - vec[k_off + other]);
        }
    }
    return acc;
}

__global__ void k_pcg_init(
    int nx, int ny, int nl,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv, const float* __restrict__ inv_diag,
    const float* __restrict__ rhs,
    const float* __restrict__ x_vec,
    float* __restrict__ r_vec, float* __restrict__ p_vec,
    float* __restrict__ rz_sum, float* __restrict__ bz_sum
) {
    int N = nx * ny;
    int M = nl * N;
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_rz = 0.0f;
    float local_bz = 0.0f;
    if (idx < M && valid[idx]) {
        int l = idx / N;
        int rem = idx - l * N;
        int y = rem / nx;
        int x = rem - y * nx;
        int k_off = k * M;
        float ax = apply_laplacian_at(k_off, idx, l, rem, x, y, nx, ny, nl, N, x_vec, wx, wy, wd1, wd2, wv);
        float b = rhs[k_off + idx];
        float id = inv_diag[idx];
        float r = b - ax;
        float z = id * r;
        r_vec[k_off + idx] = r;
        p_vec[k_off + idx] = z;
        local_rz = r * z;
        local_bz = b * (id * b);
    } else if (idx < M) {
        int k_off = k * M;
        r_vec[k_off + idx] = 0.0f;
        p_vec[k_off + idx] = 0.0f;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_rz += __shfl_down_sync(0xffffffff, local_rz, offset);
        local_bz += __shfl_down_sync(0xffffffff, local_bz, offset);
    }
    __shared__ float smem_rz[8];
    __shared__ float smem_bz[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_rz[warp] = local_rz;
        smem_bz[warp] = local_bz;
    }
    __syncthreads();
    if (warp == 0) {
        float v_rz = (lane < 8) ? smem_rz[lane] : 0.0f;
        float v_bz = (lane < 8) ? smem_bz[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v_rz += __shfl_down_sync(0xffffffff, v_rz, offset);
            v_bz += __shfl_down_sync(0xffffffff, v_bz, offset);
        }
        if (lane == 0) {
            if (v_rz != 0.0f) atomicAdd(&rz_sum[k], v_rz);
            if (v_bz != 0.0f) atomicAdd(&bz_sum[k], v_bz);
        }
    }
}

__global__ void k_zero_scalars(
    int K,
    float* __restrict__ a,
    float* __restrict__ b,
    float* __restrict__ c,
    float* __restrict__ d
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    if (a) a[k] = 0.0f;
    if (b) b[k] = 0.0f;
    if (c) c[k] = 0.0f;
    if (d) d[k] = 0.0f;
}

// KT-way K-tiled Laplacian matvec + p^T Ap reduction on a 2D (32x8) spatial block grid:
// eliminates integer divisions and loads all 9 stencil weights once per KT commodities.
template <int KT>
__global__ void k_pcg_ap_tiled(
    int nx, int ny, int nl, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    const float* __restrict__ p_vec,
    const float* __restrict__ rz_cur,
    const float* __restrict__ bz_ref,
    float tol_sq,
    float* __restrict__ ap_vec,
    float* __restrict__ pap_sum,
    float* __restrict__ rz_clear
) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int kg = (nl == 2) ? (blockIdx.z >> 1) : blockIdx.z;
    const int l = (nl == 2) ? (blockIdx.z & 1) : 0;
    const int k0 = kg * KT;

    // rz_clear points to the stale rz slot not read by k_pcg_ap_tiled; clearing it here
    // avoids a per-iteration cudaMemset before k_pcg_step_xr_tiled accumulates into it.
    if (blockIdx.x == 0 && blockIdx.y == 0 && l == 0 && tid < KT) {
        int k = k0 + tid;
        if (k < K) rz_clear[k] = 0.0f;
    }

    bool act[KT];
    bool any_act = false;
    #pragma unroll
    for (int m = 0; m < KT; ++m) {
        act[m] = false;
        int k = k0 + m;
        if (k < K) {
            float thresh = fmaxf(tol_sq * bz_ref[k], kPcgAbsFloor);
            if (!(rz_cur[k] <= thresh)) {
                act[m] = true;
                any_act = true;
            }
        }
    }
    if (!any_act) return;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int N = nx * ny;
    const int M = nl * N;
    float lp[KT];
    #pragma unroll
    for (int m = 0; m < KT; ++m) lp[m] = 0.0f;

    if (x < nx && y < ny) {
        const int rem = y * nx + x;
        const int idx = l * N + rem;
        if (valid[idx]) {
            const float w_xp = wx[idx];
            const float w_xm = (x > 0) ? wx[idx - 1] : 0.0f;
            const float w_yp = wy[idx];
            const float w_ym = (y > 0) ? wy[idx - nx] : 0.0f;
            const float w_d1p = wd1[idx];
            const float w_d1m = (x > 0 && y > 0) ? wd1[idx - nx - 1] : 0.0f;
            const float w_d2a = (x > 0 && y + 1 < ny) ? wd2[idx - 1] : 0.0f;
            const float w_d2b = (y > 0 && x + 1 < nx) ? wd2[idx - nx] : 0.0f;
            const float w_v = (nl >= 2) ? wv[rem] : 0.0f;
            const int other = (nl >= 2) ? ((1 - l) * N + rem) : idx;

            #pragma unroll
            for (int m = 0; m < KT; ++m) {
                if (!act[m]) continue;
                const int k_off = (k0 + m) * M;
                const float vc = p_vec[k_off + idx];
                float acc = kPinEps * vc;
                if (w_xp > 0.0f) acc += w_xp * (vc - p_vec[k_off + idx + 1]);
                if (w_xm > 0.0f) acc += w_xm * (vc - p_vec[k_off + idx - 1]);
                if (w_yp > 0.0f) acc += w_yp * (vc - p_vec[k_off + idx + nx]);
                if (w_ym > 0.0f) acc += w_ym * (vc - p_vec[k_off + idx - nx]);
                if (w_d1p > 0.0f) acc += w_d1p * (vc - p_vec[k_off + idx + nx + 1]);
                if (w_d1m > 0.0f) acc += w_d1m * (vc - p_vec[k_off + idx - nx - 1]);
                if (w_d2a > 0.0f) acc += w_d2a * (vc - p_vec[k_off + idx + nx - 1]);
                if (w_d2b > 0.0f) acc += w_d2b * (vc - p_vec[k_off + idx - nx + 1]);
                if (w_v > 0.0f) acc += w_v * (vc - p_vec[k_off + other]);
                ap_vec[k_off + idx] = acc;
                lp[m] = vc * acc;
            }
        } else {
            #pragma unroll
            for (int m = 0; m < KT; ++m) {
                if (act[m]) ap_vec[(k0 + m) * M + idx] = 0.0f;
            }
        }
    }

    __shared__ float smem[KT][8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int m = 0; m < KT; ++m) {
        if (!act[m]) continue;
        float v = lp[m];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < KT; ++m) {
            if (!act[m]) continue;
            float v = (lane < 8) ? smem[m][lane] : 0.0f;
            for (int offset = 4; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffff, v, offset);
            if (lane == 0 && v != 0.0f) atomicAdd(&pap_sum[k0 + m], v);
        }
    }
}

// KT-way K-tiled x & r update + r^T M^-1 r reduction (z = inv_diag * r recomputed on the fly
// in k_pcg_update_p_tiled, eliminating an entire K*M device buffer and global write/read pair).
template <int KT>
__global__ void k_pcg_step_xr_tiled(
    int M, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ inv_diag,
    const float* __restrict__ p_vec,
    const float* __restrict__ ap_vec,
    const float* __restrict__ rz_old,
    const float* __restrict__ pap,
    const float* __restrict__ bz_ref,
    float tol_sq,
    float* __restrict__ x_vec,
    float* __restrict__ r_vec,
    float* __restrict__ rz_new
) {
    const int k0 = blockIdx.y * KT;
    bool act[KT];
    float alpha[KT];
    bool any_act = false;
    #pragma unroll
    for (int m = 0; m < KT; ++m) {
        act[m] = false;
        alpha[m] = 0.0f;
        int k = k0 + m;
        if (k < K) {
            float ro = rz_old[k];
            float thresh = fmaxf(tol_sq * bz_ref[k], kPcgAbsFloor);
            if (!(ro <= thresh)) {
                act[m] = true;
                any_act = true;
                float denom = pap[k];
                alpha[m] = (denom > kPcgAbsFloor) ? (ro / denom) : 0.0f;
            }
        }
    }
    if (!any_act) return;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float lrz[KT];
    #pragma unroll
    for (int m = 0; m < KT; ++m) lrz[m] = 0.0f;
    if (idx < M && valid[idx]) {
        const float id = inv_diag[idx];
        #pragma unroll
        for (int m = 0; m < KT; ++m) {
            if (!act[m]) continue;
            const int pos = (k0 + m) * M + idx;
            const float a = alpha[m];
            x_vec[pos] += a * p_vec[pos];
            const float r = r_vec[pos] - a * ap_vec[pos];
            r_vec[pos] = r;
            lrz[m] = r * (id * r);
        }
    }

    __shared__ float smem[KT][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 0; m < KT; ++m) {
        if (!act[m]) continue;
        float v = lrz[m];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < KT; ++m) {
            if (!act[m]) continue;
            float v = (lane < 8) ? smem[m][lane] : 0.0f;
            for (int offset = 4; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffff, v, offset);
            if (lane == 0 && v != 0.0f) atomicAdd(&rz_new[k0 + m], v);
        }
    }
}

template <int KT>
__global__ void k_pcg_update_p_tiled(
    int M, int K,
    const float* __restrict__ inv_diag,
    const float* __restrict__ r_vec,
    const float* __restrict__ rz_old,
    const float* __restrict__ rz_new,
    const float* __restrict__ bz_ref,
    float tol_sq,
    float* __restrict__ p_vec,
    float* __restrict__ pap_clear
) {
    const int k0 = blockIdx.y * KT;
    // pap_clear is not read by k_pcg_update_p_tiled; clearing it here avoids a per-iteration
    // cudaMemset before the next step's k_pcg_ap_tiled accumulates into it.
    if (blockIdx.x == 0 && threadIdx.x < KT) {
        int k = k0 + threadIdx.x;
        if (k < K) pap_clear[k] = 0.0f;
    }

    bool act[KT];
    float beta[KT];
    bool any_act = false;
    #pragma unroll
    for (int m = 0; m < KT; ++m) {
        act[m] = false;
        beta[m] = 0.0f;
        int k = k0 + m;
        if (k < K) {
            float thresh = fmaxf(tol_sq * bz_ref[k], kPcgAbsFloor);
            float ro = rz_old[k];
            float rn = rz_new[k];
            if (!(ro <= thresh) && !(rn <= thresh)) {
                act[m] = true;
                any_act = true;
                beta[m] = (ro > kPcgAbsFloor) ? (rn / ro) : 0.0f;
            }
        }
    }
    if (!any_act) return;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    const float id = inv_diag[idx];
    #pragma unroll
    for (int m = 0; m < KT; ++m) {
        if (!act[m]) continue;
        const int pos = (k0 + m) * M + idx;
        p_vec[pos] = id * r_vec[pos] + beta[m] * p_vec[pos];
    }
}

__global__ void k_check_converged(
    int K,
    const float* __restrict__ rz_cur,
    const float* __restrict__ bz_ref,
    float tol_sq,
    int* __restrict__ unconverged_out
) {
    int local_unc = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float thresh = fmaxf(tol_sq * bz_ref[k], kPcgAbsFloor);
        if (!(rz_cur[k] <= thresh)) ++local_unc;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_unc += __shfl_down_sync(0xffffffff, local_unc, offset);
    __shared__ int smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_unc;
    __syncthreads();
    if (warp == 0) {
        int v = (lane < 8) ? smem[lane] : 0;
        for (int offset = 4; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) *unconverged_out = v;
    }
}

__global__ void k_update_conductance(
    int nx, int ny, int nl, int K, float gamma, float dt,
    float inv_edge_cap_gamma, float inv_via_cap_gamma,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    const float* __restrict__ x_vec,
    float* __restrict__ dx, float* __restrict__ dy,
    float* __restrict__ dd1, float* __restrict__ dd2,
    float* __restrict__ dv
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny;
    int M = nl * N;
    if (idx >= M) return;

    const float wx_v = wx[idx];
    const float wy_v = wy[idx];
    const float wd1_v = wd1[idx];
    const float wd2_v = wd2[idx];
    const float wv_v = (idx < N) ? wv[idx] : 0.0f;

    const bool has_x = wx_v > 0.0f;
    const bool has_y = wy_v > 0.0f;
    const bool has_d1 = wd1_v > 0.0f;
    const bool has_d2 = wd2_v > 0.0f;
    const bool has_v = wv_v > 0.0f;
    if (!(has_x || has_y || has_d1 || has_d2 || has_v)) return;

    const bool need_c = has_x || has_y || has_d1 || has_v;
    const bool need_x1 = has_x || has_d2;
    const bool need_y1 = has_y || has_d2;

    float dv2_x = 0.0f;
    float dv2_y = 0.0f;
    float dv2_d1 = 0.0f;
    float dv2_d2 = 0.0f;
    float dv2_v = 0.0f;

    for (int k = 0; k < K; ++k) {
        const int base = k * M + idx;
        const float vc = need_c ? x_vec[base] : 0.0f;
        const float vx1 = need_x1 ? x_vec[base + 1] : 0.0f;
        const float vy1 = need_y1 ? x_vec[base + nx] : 0.0f;
        if (has_x) { float d = vc - vx1; dv2_x += d * d; }
        if (has_y) { float d = vc - vy1; dv2_y += d * d; }
        if (has_d1) { float d = vc - x_vec[base + nx + 1]; dv2_d1 += d * d; }
        if (has_d2) { float d = vy1 - vx1; dv2_d2 += d * d; }
        if (has_v) { float d = vc - x_vec[base + N]; dv2_v += d * d; }
    }

    auto apply_d = [&](float w, float dv2, float& d_val, float inv_cap_gamma) {
        float qm = w * sqrtf(dv2);
        float qg = powf(qm, gamma);
        float fq = qg / (1.0f + kSatK * qg * inv_cap_gamma);
        float nd = (1.0f - dt) * d_val + dt * fq;
        d_val = fminf(kConductanceMax, fmaxf(kConductanceMin, nd));
    };

    if (has_x) apply_d(wx_v, dv2_x, dx[idx], inv_edge_cap_gamma);
    if (has_y) apply_d(wy_v, dv2_y, dy[idx], inv_edge_cap_gamma);
    if (has_d1) apply_d(wd1_v, dv2_d1, dd1[idx], inv_edge_cap_gamma);
    if (has_d2) apply_d(wd2_v, dv2_d2, dd2[idx], inv_edge_cap_gamma);
    if (has_v) apply_d(wv_v, dv2_v, dv[idx], inv_via_cap_gamma);
}

__global__ void k_extract_total(
    int nx, int ny, int nl,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ dx, const float* __restrict__ dy,
    const float* __restrict__ dd1, const float* __restrict__ dd2,
    const float* __restrict__ dv,
    float* __restrict__ out_total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny;
    int M = nl * N;
    if (idx >= M) return;
    if (!valid[idx]) {
        out_total[idx] = 0.0f;
        return;
    }
    int l = idx / N;
    int rem = idx - l * N;
    int y = rem / nx;
    int x = rem - y * nx;

    float tv = dx[idx] + dy[idx] + dd1[idx];
    if (x > 0) tv += dx[idx - 1];
    if (y > 0) tv += dy[idx - nx];
    if (x > 0 && y > 0) tv += dd1[idx - nx - 1];
    if (x > 0 && y + 1 < ny) tv += dd2[idx - 1];
    if (y > 0 && x + 1 < nx) tv += dd2[idx - nx];
    if (nl >= 2) tv += dv[rem];
    out_total[idx] = tv;
}

__global__ void k_extract_flows(
    int nx, int ny, int nl,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    const float* __restrict__ x_vec,
    float* __restrict__ out_flows
) {
    int N = nx * ny;
    int M = nl * N;
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    int k_off = k * M;
    if (!valid[idx]) {
        out_flows[k_off + idx] = 0.0f;
        return;
    }
    int l = idx / N;
    int rem = idx - l * N;
    int y = rem / nx;
    int x = rem - y * nx;

    float vc = x_vec[k_off + idx];
    float f = 0.0f;
    float w;
    w = wx[idx]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx + 1]));
    if (x > 0) { w = wx[idx - 1]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx - 1])); }
    w = wy[idx]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx + nx]));
    if (y > 0) { w = wy[idx - nx]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx - nx])); }
    w = wd1[idx]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx + nx + 1]));
    if (x > 0 && y > 0) { w = wd1[idx - nx - 1]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx - nx - 1])); }
    if (x > 0 && y + 1 < ny) { w = wd2[idx - 1]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx + nx - 1])); }
    if (y > 0 && x + 1 < nx) { w = wd2[idx - nx]; if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + idx - nx + 1])); }
    if (nl >= 2) {
        w = wv[rem];
        if (w > 0.0f) f += fabsf(w * (vc - x_vec[k_off + (1 - l) * N + rem]));
    }
    out_flows[k_off + idx] = 0.5f * f;
}

void normalize_percentile(float* data, int n, float pct, std::vector<float>& pos) {
    pos.clear();
    for (int i = 0; i < n; ++i) {
        if (data[i] > 0.0f) pos.push_back(data[i]);
    }
    if (pos.empty()) return;
    const double rank = static_cast<double>(pos.size() - 1) * static_cast<double>(pct);
    const size_t lo = std::min(pos.size() - 1, static_cast<size_t>(rank));
    const size_t hi = std::min(pos.size() - 1, lo + 1);
    const double frac = rank - static_cast<double>(lo);
    std::nth_element(pos.begin(), pos.begin() + static_cast<std::ptrdiff_t>(lo), pos.end());
    float val = pos[lo];
    if (hi > lo && frac > 0.0) {
        const float hi_val = *std::min_element(pos.begin() + static_cast<std::ptrdiff_t>(hi), pos.end());
        val = static_cast<float>(static_cast<double>(val) + frac * (static_cast<double>(hi_val) - static_cast<double>(val)));
    }
    const float denom = std::max(val, 1e-6f);
    for (int i = 0; i < n; ++i) {
        data[i] = std::min(1.0f, std::max(0.0f, data[i] / denom));
    }
}

struct CudaPhysarumWorkspace {
    int device_id = -1;
    size_t cap_N = 0;
    size_t cap_M = 0;
    size_t cap_K = 0;
    size_t cap_KM = 0;

    uint8_t* d_valid = nullptr;
    float *d_resist = nullptr, *d_rhs = nullptr;
    float *d_lx = nullptr, *d_ly = nullptr, *d_ld1 = nullptr, *d_ld2 = nullptr, *d_lv = nullptr;
    float *d_dx = nullptr, *d_dy = nullptr, *d_dd1 = nullptr, *d_dd2 = nullptr, *d_dv = nullptr;
    float *d_wx = nullptr, *d_wy = nullptr, *d_wd1 = nullptr, *d_wd2 = nullptr, *d_wv = nullptr;
    float *d_invd = nullptr;
    float *d_x = nullptr, *d_r = nullptr, *d_p = nullptr, *d_ap = nullptr;
    float *d_rz0 = nullptr, *d_rz1 = nullptr, *d_pap = nullptr, *d_bz = nullptr;
    float *d_out_tot = nullptr, *d_out_flw = nullptr;
    int* d_unconverged = nullptr;
    int* h_unconverged = nullptr;
    cudaEvent_t ev_s = nullptr, ev_e = nullptr;

    ~CudaPhysarumWorkspace() { release(); }

    template <typename T>
    static void free_ptr(T*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    }

    template <typename T>
    static bool alloc_buf(T*& p, size_t count, std::string& err_out) {
        void* raw = nullptr;
        cudaError_t err = cudaMalloc(&raw, count * sizeof(T));
        if (err != cudaSuccess) {
            err_out = std::string("CUDA error: ") + cudaGetErrorString(err);
            return false;
        }
        p = static_cast<T*>(raw);
        return true;
    }

    void release_n() {
        free_ptr(d_lv);
        free_ptr(d_dv);
        free_ptr(d_wv);
        cap_N = 0;
    }

    void release_m() {
        free_ptr(d_valid);
        free_ptr(d_resist);
        free_ptr(d_lx);
        free_ptr(d_ly);
        free_ptr(d_ld1);
        free_ptr(d_ld2);
        free_ptr(d_dx);
        free_ptr(d_dy);
        free_ptr(d_dd1);
        free_ptr(d_dd2);
        free_ptr(d_wx);
        free_ptr(d_wy);
        free_ptr(d_wd1);
        free_ptr(d_wd2);
        free_ptr(d_invd);
        free_ptr(d_out_tot);
        cap_M = 0;
    }

    void release_k() {
        free_ptr(d_rz0);
        free_ptr(d_rz1);
        free_ptr(d_pap);
        free_ptr(d_bz);
        cap_K = 0;
    }

    void release_km() {
        free_ptr(d_rhs);
        free_ptr(d_x);
        free_ptr(d_r);
        free_ptr(d_p);
        free_ptr(d_ap);
        free_ptr(d_out_flw);
        cap_KM = 0;
    }

    void release() {
        if (ev_s) {
            cudaEventDestroy(ev_s);
            ev_s = nullptr;
        }
        if (ev_e) {
            cudaEventDestroy(ev_e);
            ev_e = nullptr;
        }
        free_ptr(d_unconverged);
        if (h_unconverged) {
            cudaFreeHost(h_unconverged);
            h_unconverged = nullptr;
        }
        release_n();
        release_m();
        release_k();
        release_km();
        device_id = -1;
    }

    bool ensure(size_t N, size_t M, size_t K, std::string& err_out) {
        constexpr size_t kMaxGridCells = size_t(kMaxGridDim) * kMaxGridDim;
        if (N == 0 || M == 0 || K == 0 ||
            N > kMaxGridCells || M > kMaxPhysarumElements ||
            K > kMaxCommodities || K > kMaxPhysarumElements / M) {
            err_out = "PH01 workspace dimensions exceed limit";
            return false;
        }
        size_t KM = K * M;

        int cur_dev = 0;
        cudaError_t derr = cudaGetDevice(&cur_dev);
        if (derr != cudaSuccess) {
            err_out = std::string("CUDA error: ") + cudaGetErrorString(derr);
            release();
            return false;
        }
        if (device_id != cur_dev) {
            release();
            device_id = cur_dev;
        }

        if (!ev_s) {
            cudaError_t err = cudaEventCreate(&ev_s);
            if (err != cudaSuccess) {
                err_out = std::string("CUDA error: ") + cudaGetErrorString(err);
                release();
                return false;
            }
        }
        if (!ev_e) {
            cudaError_t err = cudaEventCreate(&ev_e);
            if (err != cudaSuccess) {
                err_out = std::string("CUDA error: ") + cudaGetErrorString(err);
                release();
                return false;
            }
        }
        if (!d_unconverged && !alloc_buf(d_unconverged, 1, err_out)) {
            release();
            return false;
        }
        if (!h_unconverged) {
            void* raw = nullptr;
            cudaError_t err = cudaHostAlloc(&raw, sizeof(int), cudaHostAllocDefault);
            if (err != cudaSuccess) {
                err_out = std::string("CUDA error: ") + cudaGetErrorString(err);
                release();
                return false;
            }
            h_unconverged = static_cast<int*>(raw);
        }

        if (N > cap_N) {
            release_n();
            if (!alloc_buf(d_lv, N, err_out) ||
                !alloc_buf(d_dv, N, err_out) ||
                !alloc_buf(d_wv, N, err_out)) {
                release();
                return false;
            }
            cap_N = N;
        }
        if (M > cap_M) {
            release_m();
            if (!alloc_buf(d_valid, M, err_out) ||
                !alloc_buf(d_resist, M, err_out) ||
                !alloc_buf(d_lx, M, err_out) ||
                !alloc_buf(d_ly, M, err_out) ||
                !alloc_buf(d_ld1, M, err_out) ||
                !alloc_buf(d_ld2, M, err_out) ||
                !alloc_buf(d_dx, M, err_out) ||
                !alloc_buf(d_dy, M, err_out) ||
                !alloc_buf(d_dd1, M, err_out) ||
                !alloc_buf(d_dd2, M, err_out) ||
                !alloc_buf(d_wx, M, err_out) ||
                !alloc_buf(d_wy, M, err_out) ||
                !alloc_buf(d_wd1, M, err_out) ||
                !alloc_buf(d_wd2, M, err_out) ||
                !alloc_buf(d_invd, M, err_out) ||
                !alloc_buf(d_out_tot, M, err_out)) {
                release();
                return false;
            }
            cap_M = M;
        }
        if (K > cap_K) {
            release_k();
            if (!alloc_buf(d_rz0, K, err_out) ||
                !alloc_buf(d_rz1, K, err_out) ||
                !alloc_buf(d_pap, K, err_out) ||
                !alloc_buf(d_bz, K, err_out)) {
                release();
                return false;
            }
            cap_K = K;
        }
        if (KM > cap_KM) {
            release_km();
            if (!alloc_buf(d_rhs, KM, err_out) ||
                !alloc_buf(d_x, KM, err_out) ||
                !alloc_buf(d_r, KM, err_out) ||
                !alloc_buf(d_p, KM, err_out) ||
                !alloc_buf(d_ap, KM, err_out) ||
                !alloc_buf(d_out_flw, KM, err_out)) {
                release();
                return false;
            }
            cap_KM = KM;
        }
        return true;
    }
};

struct WorkspacePool {
    std::mutex mu;
    CudaPhysarumWorkspace ws;
};

WorkspacePool& workspace_pool() {
    static WorkspacePool pool;
    return pool;
}

int emit_error(std::string_view msg, uint8_t** out_buf, size_t* out_len) noexcept {
    if (!out_buf || !out_len) return 1;
    size_t sz = 12 + msg.size();
    auto* buf = static_cast<uint8_t*>(std::malloc(sz));
    if (!buf) return 2;
    std::memcpy(buf, SLIME_MAGIC_PHR1, 4);
    uint32_t st = 1;
    float ms = 0.0f;
    std::memcpy(buf + 4, &st, 4);
    std::memcpy(buf + 8, &ms, 4);
    if (!msg.empty()) std::memcpy(buf + 12, msg.data(), msg.size());
    *out_buf = buf;
    *out_len = sz;
    return 1;
}

int physarum_solve_binary_impl(
    const uint8_t* req_buf, size_t req_len,
    uint8_t** out_buf, size_t* out_len
) {
    if (!req_buf || req_len < 40)
        return emit_error("truncated PH01 header", out_buf, out_len);
    if (req_len > SLIME_MAX_FRAME_BYTES)
        return emit_error("PH01 frame exceeds maximum size", out_buf, out_len);
    if (std::memcmp(req_buf, SLIME_MAGIC_PH01, 4) != 0)
        return emit_error("bad PH01 magic", out_buf, out_len);

    uint32_t nx, ny, nl, K, n_iters;
    float pitch_mm, gamma, dt, via_len_mm;
    std::memcpy(&nx, req_buf + 4, 4);
    std::memcpy(&ny, req_buf + 8, 4);
    std::memcpy(&nl, req_buf + 12, 4);
    std::memcpy(&K, req_buf + 16, 4);
    std::memcpy(&n_iters, req_buf + 20, 4);
    std::memcpy(&pitch_mm, req_buf + 24, 4);
    std::memcpy(&gamma, req_buf + 28, 4);
    std::memcpy(&dt, req_buf + 32, 4);
    std::memcpy(&via_len_mm, req_buf + 36, 4);

    if (nx < 2 || ny < 2 || nl < 1 || nl > 2 || K < 1 ||
        nx > kMaxGridDim || ny > kMaxGridDim || K > kMaxCommodities || n_iters > kMaxIters)
        return emit_error("invalid PH01 dimensions", out_buf, out_len);

    if (!std::isfinite(pitch_mm) || pitch_mm <= 0.0f ||
        !std::isfinite(via_len_mm) || via_len_mm <= 0.0f ||
        !std::isfinite(gamma) || gamma <= 0.0f || gamma > 4.0f ||
        !std::isfinite(dt) || dt <= 0.0f || dt > 1.0f)
        return emit_error("invalid PH01 float parameters", out_buf, out_len);

    size_t N = size_t(nx) * ny;
    size_t M = size_t(nl) * N;
    if (M == 0 || size_t(K) > kMaxPhysarumElements / M)
        return emit_error("PH01 grid*commodities exceeds limit", out_buf, out_len);

    size_t expected = 40 + M + M * 4 + size_t(K) * M * 4;
    if (expected > SLIME_MAX_FRAME_BYTES)
        return emit_error("PH01 frame exceeds maximum size", out_buf, out_len);
    if (req_len != expected)
        return emit_error("PH01 payload size mismatch", out_buf, out_len);

    size_t out_sz = 12 + (1 + size_t(K)) * M * 4;
    if (out_sz > SLIME_MAX_FRAME_BYTES)
        return emit_error("PHR1 response exceeds maximum size", out_buf, out_len);

    // Keep raw byte pointers to avoid misaligned const float* casts when M % 4 != 0.
    const uint8_t* h_valid = req_buf + 40;
    const uint8_t* h_resist_bytes = req_buf + 40 + M;
    const uint8_t* h_sources_bytes = req_buf + 40 + M + M * 4;

    // Validate local resistance multipliers on active cells and copy into aligned host buffer.
    std::vector<float> h_resist_checked(M);
    std::vector<float> h_sources_rebalanced(size_t(K) * M);
    std::memcpy(h_resist_checked.data(), h_resist_bytes, M * 4);
    for (size_t i = 0; i < M; ++i) {
        if (!h_valid[i]) {
            h_resist_checked[i] = 1.0f;
            continue;
        }
        if (!std::isfinite(h_resist_checked[i]) || h_resist_checked[i] <= 0.0f)
            return emit_error("invalid PH01 resist value", out_buf, out_len);
    }

    // Copy and rebalance per-commodity sources to exact zero-sum over active cells (matching SciPy).
    std::memcpy(h_sources_rebalanced.data(), h_sources_bytes, size_t(K) * M * 4);
    for (uint32_t k = 0; k < K; ++k) {
        float* sk = h_sources_rebalanced.data() + size_t(k) * M;
        double sum = 0.0;
        size_t last_nz = 0;
        size_t count_nz = 0;
        for (size_t i = 0; i < M; ++i) {
            if (!h_valid[i]) {
                sk[i] = 0.0f;
                continue;
            }
            if (!std::isfinite(sk[i]))
                return emit_error("non-finite PH01 source value", out_buf, out_len);
            if (sk[i] != 0.0f) {
                sum += static_cast<double>(sk[i]);
                last_nz = i;
                ++count_nz;
            }
        }
        if (count_nz >= 2) {
            sk[last_nz] = static_cast<float>(static_cast<double>(sk[last_nz]) - sum);
        } else if (count_nz == 1) {
            sk[last_nz] = 0.0f;
        }
    }

    const float inv_edge_cap_gamma = std::pow(kEdgeCap, -gamma);
    const float inv_via_cap_gamma = std::pow(kViaCap, -gamma);

    std::string err_out;
    std::unique_ptr<uint8_t, decltype(&std::free)> out_owned(nullptr, &std::free);
    size_t KM = size_t(K) * M;
    float gpu_ms = 0.0f;

    int blk = 256;
    int grid_m = int((M + blk - 1) / blk);
    int blk_k = 32;
    int grid_k = int((K + blk_k - 1) / blk_k);
    // Use 4-way K-tiling only when enough spatial*commodity blocks exist to saturate SMs;
    // small grids / small K keep 1-way K for maximum SM occupancy.
    const bool use_tile4 = (K >= 16) && (size_t(grid_m) * ((K + 3) / 4) >= 128);
    int k_groups = use_tile4 ? int((K + 3) / 4) : int(K);
    dim3 grid_km(grid_m, K, 1);
    dim3 grid_km_t(grid_m, k_groups, 1);
    dim3 blk_ap(32, 8, 1);
    dim3 grid_ap((nx + 31) / 32, (ny + 7) / 8, nl * k_groups);

    WorkspacePool& pool = workspace_pool();
    std::unique_lock<std::mutex> lock(pool.mu);
    CudaPhysarumWorkspace& ws = pool.ws;

    uint8_t* d_valid = nullptr;
    float *d_resist = nullptr, *d_rhs = nullptr;
    float *d_lx = nullptr, *d_ly = nullptr, *d_ld1 = nullptr, *d_ld2 = nullptr, *d_lv = nullptr;
    float *d_dx = nullptr, *d_dy = nullptr, *d_dd1 = nullptr, *d_dd2 = nullptr, *d_dv = nullptr;
    float *d_wx = nullptr, *d_wy = nullptr, *d_wd1 = nullptr, *d_wd2 = nullptr, *d_wv = nullptr;
    float *d_invd = nullptr;
    float *d_x = nullptr, *d_r = nullptr, *d_p = nullptr, *d_ap = nullptr;
    float *d_rz0 = nullptr, *d_rz1 = nullptr, *d_pap = nullptr, *d_bz = nullptr;
    float *d_out_tot = nullptr, *d_out_flw = nullptr;
    int *d_unconverged = nullptr, *h_unconverged = nullptr;
    cudaEvent_t ev_s = nullptr, ev_e = nullptr;

    if (!ws.ensure(N, M, size_t(K), err_out)) {
        goto cleanup;
    }

    d_valid = ws.d_valid;
    d_resist = ws.d_resist;
    d_rhs = ws.d_rhs;
    d_lx = ws.d_lx; d_ly = ws.d_ly; d_ld1 = ws.d_ld1; d_ld2 = ws.d_ld2; d_lv = ws.d_lv;
    d_dx = ws.d_dx; d_dy = ws.d_dy; d_dd1 = ws.d_dd1; d_dd2 = ws.d_dd2; d_dv = ws.d_dv;
    d_wx = ws.d_wx; d_wy = ws.d_wy; d_wd1 = ws.d_wd1; d_wd2 = ws.d_wd2; d_wv = ws.d_wv;
    d_invd = ws.d_invd;
    d_x = ws.d_x; d_r = ws.d_r; d_p = ws.d_p; d_ap = ws.d_ap;
    d_rz0 = ws.d_rz0; d_rz1 = ws.d_rz1; d_pap = ws.d_pap; d_bz = ws.d_bz;
    d_out_tot = ws.d_out_tot; d_out_flw = ws.d_out_flw;
    d_unconverged = ws.d_unconverged; h_unconverged = ws.h_unconverged;
    ev_s = ws.ev_s; ev_e = ws.ev_e;

    CUDA_OK(cudaEventRecord(ev_s));

    CUDA_OK(cudaMemcpy(d_valid, h_valid, M, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_resist, h_resist_checked.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_rhs, h_sources_rebalanced.data(), KM * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemsetAsync(d_x, 0, KM * 4, 0));

    k_init_lengths<<<grid_m, blk>>>(nx, ny, nl, pitch_mm, via_len_mm, d_valid, d_resist,
                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                    d_dx, d_dy, d_dd1, d_dd2, d_dv);
    CUDA_OK(cudaGetLastError());

    for (uint32_t it = 0; it < n_iters; ++it) {
        k_compute_weights_and_diag<<<grid_m, blk>>>(nx, ny, nl,
                                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                                    d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                                    d_wx, d_wy, d_wd1, d_wd2, d_wv);
        CUDA_OK(cudaGetLastError());
        k_build_inv_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd);
        CUDA_OK(cudaGetLastError());

        // Warm-started 4-way K-tiled Jacobi-PCG with periodic relative-residual convergence checks
        // and per-commodity freeze. Intermediate ODE iterations use a relaxed relative tolerance
        // while tightening to 1e-3 on the final two iterations for high-accuracy extracted flows.
        const float rel_tol = (it + 2 >= n_iters) ? kPcgRelTolFinal : kPcgRelTolMid;
        const float tol_sq = rel_tol * rel_tol;
        const int max_pcg_steps = (it == 0) ? kPcgMaxStepsCold : kPcgMaxStepsWarm;

        k_zero_scalars<<<grid_k, blk_k>>>(int(K), d_rz0, d_pap, d_rz1, d_bz);
        CUDA_OK(cudaGetLastError());
        k_pcg_init<<<grid_km, blk>>>(nx, ny, nl, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd,
                                     d_rhs, d_x, d_r, d_p, d_rz0, d_bz);
        CUDA_OK(cudaGetLastError());
        for (int s = 0; s < max_pcg_steps; ++s) {
            if (use_tile4) {
                k_pcg_ap_tiled<4><<<grid_ap, blk_ap>>>(nx, ny, nl, int(K), d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv,
                                                       d_p, d_rz0, d_bz, tol_sq, d_ap, d_pap, d_rz1);
                CUDA_OK(cudaGetLastError());
                k_pcg_step_xr_tiled<4><<<grid_km_t, blk>>>(int(M), int(K), d_valid, d_invd, d_p, d_ap, d_rz0, d_pap,
                                                           d_bz, tol_sq, d_x, d_r, d_rz1);
                CUDA_OK(cudaGetLastError());
            } else {
                k_pcg_ap_tiled<1><<<grid_ap, blk_ap>>>(nx, ny, nl, int(K), d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv,
                                                       d_p, d_rz0, d_bz, tol_sq, d_ap, d_pap, d_rz1);
                CUDA_OK(cudaGetLastError());
                k_pcg_step_xr_tiled<1><<<grid_km_t, blk>>>(int(M), int(K), d_valid, d_invd, d_p, d_ap, d_rz0, d_pap,
                                                           d_bz, tol_sq, d_x, d_r, d_rz1);
                CUDA_OK(cudaGetLastError());
            }
            const bool last_step = (s + 1 == max_pcg_steps);
            if (!last_step && ((s + 1) % kPcgCheckInterval == 0)) {
                k_check_converged<<<1, 256>>>(int(K), d_rz1, d_bz, tol_sq, d_unconverged);
                CUDA_OK(cudaGetLastError());
                CUDA_OK(cudaMemcpyAsync(h_unconverged, d_unconverged, sizeof(int),
                                        cudaMemcpyDeviceToHost, 0));
                CUDA_OK(cudaStreamSynchronize(0));
                if (*h_unconverged == 0) break;
            }
            if (!last_step) {
                if (use_tile4) {
                    k_pcg_update_p_tiled<4><<<grid_km_t, blk>>>(int(M), int(K), d_invd, d_r, d_rz0, d_rz1,
                                                                d_bz, tol_sq, d_p, d_pap);
                } else {
                    k_pcg_update_p_tiled<1><<<grid_km_t, blk>>>(int(M), int(K), d_invd, d_r, d_rz0, d_rz1,
                                                                d_bz, tol_sq, d_p, d_pap);
                }
                CUDA_OK(cudaGetLastError());
                std::swap(d_rz0, d_rz1);
            }
        }
        k_update_conductance<<<grid_m, blk>>>(nx, ny, nl, K, gamma, dt,
                                              inv_edge_cap_gamma, inv_via_cap_gamma,
                                              d_wx, d_wy, d_wd1, d_wd2, d_wv, d_x,
                                              d_dx, d_dy, d_dd1, d_dd2, d_dv);
        CUDA_OK(cudaGetLastError());
    }

    // Extract fields: total vein uses updated conductances (d_dx..d_dv), while per-net flows
    // retain the last-iteration weights (d_wx..d_wv) against which d_x was solved, preserving
    // Kirchhoff current conservation and matching SciPy's Q_comm exactly.
    if (n_iters == 0) {
        k_compute_weights_and_diag<<<grid_m, blk>>>(nx, ny, nl,
                                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                                    d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                                    d_wx, d_wy, d_wd1, d_wd2, d_wv);
        CUDA_OK(cudaGetLastError());
    }
    k_extract_total<<<grid_m, blk>>>(nx, ny, nl, d_valid,
                                     d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                     d_out_tot);
    CUDA_OK(cudaGetLastError());
    k_extract_flows<<<grid_km, blk>>>(nx, ny, nl, d_valid,
                                      d_wx, d_wy, d_wd1, d_wd2, d_wv, d_x,
                                      d_out_flw);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaEventRecord(ev_e));
    CUDA_OK(cudaEventSynchronize(ev_e));
    CUDA_OK(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));

    out_owned.reset(static_cast<uint8_t*>(std::malloc(out_sz)));
    if (!out_owned) {
        lock.unlock();
        return 2;
    }
    {
        uint8_t* raw = out_owned.get();
        std::memcpy(raw, SLIME_MAGIC_PHR1, 4);
        uint32_t st = 0;
        std::memcpy(raw + 4, &st, 4);
        std::memcpy(raw + 8, &gpu_ms, 4);
        CUDA_OK(cudaMemcpy(raw + 12, d_out_tot, M * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(raw + 12 + M * 4, d_out_flw, KM * 4, cudaMemcpyDeviceToHost));
    }

    lock.unlock();

    {
        uint8_t* raw = out_owned.get();
        float* h_tot = reinterpret_cast<float*>(raw + 12);
        float* h_flw = h_tot + M;
        std::vector<float> pos_scratch;
        pos_scratch.reserve(M);
        normalize_percentile(h_tot, int(M), kNormPctTotal, pos_scratch);
        for (uint32_t k = 0; k < K; ++k) {
            normalize_percentile(h_flw + size_t(k) * M, int(M), kNormPctNet, pos_scratch);
        }
        *out_buf = out_owned.release();
        *out_len = out_sz;
    }

cleanup:
    if (!err_out.empty()) {
        if (!lock.owns_lock()) lock.lock();
        ws.release();
        lock.unlock();
        return emit_error(err_out, out_buf, out_len);
    }
    return 0;
}

} // namespace

extern "C" int slime_has_cuda(void) {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) ? 1 : 0;
}

extern "C" int slime_physarum_solve_binary(
    const uint8_t* req_buf, size_t req_len,
    uint8_t** out_buf, size_t* out_len
) {
    if (out_buf) *out_buf = nullptr;
    if (out_len) *out_len = 0;
    if (!out_buf || !out_len) return 1;
    try {
        return physarum_solve_binary_impl(req_buf, req_len, out_buf, out_len);
    } catch (const std::bad_alloc&) {
        *out_buf = nullptr;
        *out_len = 0;
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "slime_physarum_solve_binary: unexpected exception: %s\n", e.what());
        *out_buf = nullptr;
        *out_len = 0;
        return 2;
    } catch (...) {
        std::fprintf(stderr, "slime_physarum_solve_binary: unknown exception\n");
        *out_buf = nullptr;
        *out_len = 0;
        return 2;
    }
}
