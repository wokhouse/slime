// CUDA GPU-accelerated 2-layer multi-commodity Physarum solver (PH01/PHR1).
// Uses warm-started batched Jacobi-Preconditioned Conjugate Gradient across all K commodities
// simultaneously with zero host synchronization inside the inner PCG loop.
#include "slime_capi.h"
#include "slime_proto.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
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
    const uint8_t* __restrict__ valid,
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
    if (x > 0) d += wd2[idx - 1];
    if (y > 0) d += wd2[idx - nx];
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
    int nx, int ny, int nl, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv, const float* __restrict__ inv_diag,
    const float* __restrict__ rhs,
    const float* __restrict__ x_vec,
    float* __restrict__ r_vec, float* __restrict__ p_vec,
    float* __restrict__ rz_sum
) {
    int N = nx * ny;
    int M = nl * N;
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_rz = 0.0f;
    if (idx < M && valid[idx]) {
        int l = idx / N;
        int rem = idx - l * N;
        int y = rem / nx;
        int x = rem - y * nx;
        int k_off = k * M;
        float ax = apply_laplacian_at(k_off, idx, l, rem, x, y, nx, ny, nl, N, x_vec, wx, wy, wd1, wd2, wv);
        float r = rhs[k_off + idx] - ax;
        float z = inv_diag[idx] * r;
        r_vec[k_off + idx] = r;
        p_vec[k_off + idx] = z;
        local_rz = r * z;
    } else if (idx < M) {
        int k_off = k * M;
        r_vec[k_off + idx] = 0.0f;
        p_vec[k_off + idx] = 0.0f;
    }
    // Warp + block reduction into rz_sum[k]
    for (int offset = 16; offset > 0; offset >>= 1)
        local_rz += __shfl_down_sync(0xffffffff, local_rz, offset);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_rz;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0 && v != 0.0f) atomicAdd(&rz_sum[k], v);
    }
}

__global__ void k_zero_scalars(
    int K,
    float* __restrict__ a,
    float* __restrict__ b,
    float* __restrict__ c
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    if (a) a[k] = 0.0f;
    if (b) b[k] = 0.0f;
    if (c) c[k] = 0.0f;
}

__global__ void k_pcg_ap(
    int nx, int ny, int nl, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    const float* __restrict__ p_vec,
    float* __restrict__ ap_vec,
    float* __restrict__ pap_sum,
    float* __restrict__ rz_clear
) {
    int N = nx * ny;
    int M = nl * N;
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // rz_clear points to the stale rz slot not read by k_pcg_ap; clearing it here
    // avoids a per-iteration cudaMemset before k_pcg_step_xr accumulates into it.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        rz_clear[k] = 0.0f;
    }
    float local_pap = 0.0f;
    if (idx < M && valid[idx]) {
        int l = idx / N;
        int rem = idx - l * N;
        int y = rem / nx;
        int x = rem - y * nx;
        int k_off = k * M;
        float ap = apply_laplacian_at(k_off, idx, l, rem, x, y, nx, ny, nl, N, p_vec, wx, wy, wd1, wd2, wv);
        ap_vec[k_off + idx] = ap;
        local_pap = p_vec[k_off + idx] * ap;
    } else if (idx < M) {
        ap_vec[k * M + idx] = 0.0f;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_pap += __shfl_down_sync(0xffffffff, local_pap, offset);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_pap;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0 && v != 0.0f) atomicAdd(&pap_sum[k], v);
    }
}

__global__ void k_pcg_step_xr(
    int M, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ inv_diag,
    const float* __restrict__ p_vec,
    const float* __restrict__ ap_vec,
    const float* __restrict__ rz_old,
    const float* __restrict__ pap,
    float* __restrict__ x_vec,
    float* __restrict__ r_vec,
    float* __restrict__ z_vec,
    float* __restrict__ rz_new
) {
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float denom = pap[k];
    float alpha = (denom > 1e-20f) ? (rz_old[k] / denom) : 0.0f;
    float local_rz = 0.0f;
    if (idx < M && valid[idx]) {
        int pos = k * M + idx;
        x_vec[pos] += alpha * p_vec[pos];
        float r = r_vec[pos] - alpha * ap_vec[pos];
        float z = inv_diag[idx] * r;
        r_vec[pos] = r;
        z_vec[pos] = z;
        local_rz = r * z;
    } else if (idx < M) {
        z_vec[k * M + idx] = 0.0f;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_rz += __shfl_down_sync(0xffffffff, local_rz, offset);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_rz;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0 && v != 0.0f) atomicAdd(&rz_new[k], v);
    }
}

__global__ void k_pcg_update_p(
    int M, int K,
    const float* __restrict__ z_vec,
    const float* __restrict__ rz_old,
    const float* __restrict__ rz_new,
    float* __restrict__ p_vec,
    float* __restrict__ pap_clear
) {
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // pap_clear is not read by k_pcg_update_p; clearing it here avoids a per-iteration
    // cudaMemset before the next step's k_pcg_ap accumulates into it.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        pap_clear[k] = 0.0f;
    }
    if (idx >= M) return;
    float ro = rz_old[k];
    float beta = (ro > 1e-20f) ? (rz_new[k] / ro) : 0.0f;
    int pos = k * M + idx;
    p_vec[pos] = z_vec[pos] + beta * p_vec[pos];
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

    auto update_one = [&](float w, float& d_val, int n1, int n2, float inv_cap_gamma) {
        if (w <= 0.0f) return;
        float q2 = 0.0f;
        for (int k = 0; k < K; ++k) {
            float q = w * (x_vec[k * M + n1] - x_vec[k * M + n2]);
            q2 += q * q;
        }
        float qm = sqrtf(q2);
        float qg = powf(qm, gamma);
        float fq = qg / (1.0f + kSatK * qg * inv_cap_gamma);
        float nd = (1.0f - dt) * d_val + dt * fq;
        d_val = fminf(kConductanceMax, fmaxf(kConductanceMin, nd));
    };

    if (wx[idx] > 0.0f) update_one(wx[idx], dx[idx], idx, idx + 1, inv_edge_cap_gamma);
    if (wy[idx] > 0.0f) update_one(wy[idx], dy[idx], idx, idx + nx, inv_edge_cap_gamma);
    if (wd1[idx] > 0.0f) update_one(wd1[idx], dd1[idx], idx, idx + nx + 1, inv_edge_cap_gamma);
    if (wd2[idx] > 0.0f) update_one(wd2[idx], dd2[idx], idx + nx, idx + 1, inv_edge_cap_gamma);
    if (idx < N && wv[idx] > 0.0f) update_one(wv[idx], dv[idx], idx, N + idx, inv_via_cap_gamma);
}

__global__ void k_extract_fields(
    int nx, int ny, int nl, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ dx, const float* __restrict__ dy,
    const float* __restrict__ dd1, const float* __restrict__ dd2,
    const float* __restrict__ dv,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    const float* __restrict__ x_vec,
    float* __restrict__ out_total,
    float* __restrict__ out_flows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = nx * ny;
    int M = nl * N;
    if (idx >= M) return;
    if (!valid[idx]) {
        out_total[idx] = 0.0f;
        for (int k = 0; k < K; ++k) out_flows[k * M + idx] = 0.0f;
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

    for (int k = 0; k < K; ++k) {
        int k_off = k * M;
        float vc = x_vec[k_off + idx];
        float f = 0.0f;
        if (wx[idx] > 0.0f) f += fabsf(wx[idx] * (vc - x_vec[k_off + idx + 1]));
        if (x > 0 && wx[idx - 1] > 0.0f) f += fabsf(wx[idx - 1] * (vc - x_vec[k_off + idx - 1]));
        if (wy[idx] > 0.0f) f += fabsf(wy[idx] * (vc - x_vec[k_off + idx + nx]));
        if (y > 0 && wy[idx - nx] > 0.0f) f += fabsf(wy[idx - nx] * (vc - x_vec[k_off + idx - nx]));
        if (wd1[idx] > 0.0f) f += fabsf(wd1[idx] * (vc - x_vec[k_off + idx + nx + 1]));
        if (x > 0 && y > 0 && wd1[idx - nx - 1] > 0.0f) f += fabsf(wd1[idx - nx - 1] * (vc - x_vec[k_off + idx - nx - 1]));
        if (x > 0 && y + 1 < ny && wd2[idx - 1] > 0.0f) f += fabsf(wd2[idx - 1] * (vc - x_vec[k_off + idx + nx - 1]));
        if (y > 0 && x + 1 < nx && wd2[idx - nx] > 0.0f) f += fabsf(wd2[idx - nx] * (vc - x_vec[k_off + idx - nx + 1]));
        if (nl >= 2 && wv[rem] > 0.0f) f += fabsf(wv[rem] * (vc - x_vec[k_off + (1 - l) * N + rem]));
        out_flows[k_off + idx] = 0.5f * f;
    }
}

void normalize_percentile(float* data, int n, float pct, std::vector<float>& pos) {
    pos.clear();
    for (int i = 0; i < n; ++i) {
        if (data[i] > 0.0f) pos.push_back(data[i]);
    }
    if (pos.empty()) return;
    size_t idx = std::min(pos.size() - 1,
                          static_cast<size_t>(static_cast<double>(pos.size()) * static_cast<double>(pct)));
    std::nth_element(pos.begin(), pos.begin() + static_cast<std::ptrdiff_t>(idx), pos.end());
    float denom = std::max(pos[idx], 1e-6f);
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
    float *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr;
    float *d_rz0 = nullptr, *d_rz1 = nullptr, *d_pap = nullptr;
    float *d_out_tot = nullptr, *d_out_flw = nullptr;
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
        cap_K = 0;
    }

    void release_km() {
        free_ptr(d_rhs);
        free_ptr(d_x);
        free_ptr(d_r);
        free_ptr(d_z);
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
                !alloc_buf(d_pap, K, err_out)) {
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
                !alloc_buf(d_z, KM, err_out) ||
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

int emit_error(const std::string& msg, uint8_t** out_buf, size_t* out_len) {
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
    if (!req_buf || req_len < 40)
        return emit_error("truncated PH01 header", out_buf, out_len);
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
    if (req_len != expected)
        return emit_error("PH01 payload size mismatch", out_buf, out_len);

    // Keep raw byte pointers to avoid misaligned const float* casts when M % 4 != 0.
    const uint8_t* h_valid = req_buf + 40;
    const uint8_t* h_resist_bytes = req_buf + 40 + M;
    const uint8_t* h_sources_bytes = req_buf + 40 + M + M * 4;

    // Copy and rebalance per-commodity sources to exact zero-sum over active cells (matching SciPy).
    std::vector<float> h_sources_rebalanced;
    try {
        h_sources_rebalanced.resize(size_t(K) * M);
    } catch (...) {
        return 2;
    }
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
        }
    }

    const float inv_edge_cap_gamma = std::pow(kEdgeCap, -gamma);
    const float inv_via_cap_gamma = std::pow(kViaCap, -gamma);

    std::string err_out;
    std::unique_ptr<uint8_t, decltype(&std::free)> out_owned(nullptr, &std::free);
    size_t KM = size_t(K) * M;
    size_t out_sz = 12 + (1 + size_t(K)) * M * 4;
    float gpu_ms = 0.0f;

    int blk = 256;
    int grid_m = int((M + blk - 1) / blk);
    int blk_k = 32;
    int grid_k = int((K + blk_k - 1) / blk_k);
    dim3 grid_km(grid_m, K, 1);

    WorkspacePool& pool = workspace_pool();
    std::unique_lock<std::mutex> lock(pool.mu);
    CudaPhysarumWorkspace& ws = pool.ws;

    uint8_t* d_valid = nullptr;
    float *d_resist = nullptr, *d_rhs = nullptr;
    float *d_lx = nullptr, *d_ly = nullptr, *d_ld1 = nullptr, *d_ld2 = nullptr, *d_lv = nullptr;
    float *d_dx = nullptr, *d_dy = nullptr, *d_dd1 = nullptr, *d_dd2 = nullptr, *d_dv = nullptr;
    float *d_wx = nullptr, *d_wy = nullptr, *d_wd1 = nullptr, *d_wd2 = nullptr, *d_wv = nullptr;
    float *d_invd = nullptr;
    float *d_x = nullptr, *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_ap = nullptr;
    float *d_rz0 = nullptr, *d_rz1 = nullptr, *d_pap = nullptr;
    float *d_out_tot = nullptr, *d_out_flw = nullptr;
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
    d_x = ws.d_x; d_r = ws.d_r; d_z = ws.d_z; d_p = ws.d_p; d_ap = ws.d_ap;
    d_rz0 = ws.d_rz0; d_rz1 = ws.d_rz1; d_pap = ws.d_pap;
    d_out_tot = ws.d_out_tot; d_out_flw = ws.d_out_flw;
    ev_s = ws.ev_s; ev_e = ws.ev_e;

    CUDA_OK(cudaEventRecord(ev_s));

    CUDA_OK(cudaMemcpy(d_valid, h_valid, M, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_resist, h_resist_bytes, M * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_rhs, h_sources_rebalanced.data(), KM * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemsetAsync(d_x, 0, KM * 4, 0));

    k_init_lengths<<<grid_m, blk>>>(nx, ny, nl, pitch_mm, via_len_mm, d_valid, d_resist,
                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                    d_dx, d_dy, d_dd1, d_dd2, d_dv);
    CUDA_OK(cudaGetLastError());

    for (uint32_t it = 0; it < n_iters; ++it) {
        k_compute_weights_and_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid,
                                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                                    d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                                    d_wx, d_wy, d_wd1, d_wd2, d_wv);
        CUDA_OK(cudaGetLastError());
        k_build_inv_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd);
        CUDA_OK(cudaGetLastError());

        // Warm-started Jacobi-PCG: more steps on iter 0 from zero, fewer warm-started steps after.
        // Zero scalars once per outer iteration; inner loop clears each stale scalar inside a
        // kernel that does not read it, eliminating per-step cudaMemset launches without races.
        int pcg_steps = (it == 0) ? 140 : 72;
        k_zero_scalars<<<grid_k, blk_k>>>(int(K), d_rz0, d_pap, d_rz1);
        CUDA_OK(cudaGetLastError());
        k_pcg_init<<<grid_km, blk>>>(nx, ny, nl, K, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd,
                                     d_rhs, d_x, d_r, d_p, d_rz0);
        CUDA_OK(cudaGetLastError());
        for (int s = 0; s < pcg_steps; ++s) {
            k_pcg_ap<<<grid_km, blk>>>(nx, ny, nl, K, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_p, d_ap, d_pap, d_rz1);
            CUDA_OK(cudaGetLastError());
            k_pcg_step_xr<<<grid_km, blk>>>(int(M), int(K), d_valid, d_invd, d_p, d_ap, d_rz0, d_pap, d_x, d_r, d_z, d_rz1);
            CUDA_OK(cudaGetLastError());
            k_pcg_update_p<<<grid_km, blk>>>(int(M), int(K), d_z, d_rz0, d_rz1, d_p, d_pap);
            CUDA_OK(cudaGetLastError());
            std::swap(d_rz0, d_rz1);
        }
        k_update_conductance<<<grid_m, blk>>>(nx, ny, nl, K, gamma, dt,
                                              inv_edge_cap_gamma, inv_via_cap_gamma,
                                              d_wx, d_wy, d_wd1, d_wd2, d_wv, d_x,
                                              d_dx, d_dy, d_dd1, d_dd2, d_dv);
        CUDA_OK(cudaGetLastError());
    }

    // Final weights & field extraction
    k_compute_weights_and_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid,
                                                d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                                d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                                d_wx, d_wy, d_wd1, d_wd2, d_wv);
    CUDA_OK(cudaGetLastError());
    k_extract_fields<<<grid_m, blk>>>(nx, ny, nl, K, d_valid,
                                      d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                      d_wx, d_wy, d_wd1, d_wd2, d_wv, d_x,
                                      d_out_tot, d_out_flw);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaEventRecord(ev_e));
    CUDA_OK(cudaEventSynchronize(ev_e));
    CUDA_OK(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));

    out_owned.reset(static_cast<uint8_t*>(std::malloc(out_sz)));
    if (!out_owned) {
        err_out = "host malloc failed";
        goto cleanup;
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
