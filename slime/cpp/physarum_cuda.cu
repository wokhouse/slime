// RTX 4090 (sm_89) GPU-accelerated 2-layer multi-commodity Physarum solver (PH01/PHR1).
// Uses warm-started batched Jacobi-Preconditioned Conjugate Gradient across all K commodities
// simultaneously with zero host synchronization inside the inner PCG loop.
#include "slime_capi.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr float kDiagLen = 1.41421356f * 1.06f;
constexpr float kEdgeCap = 0.75f;
constexpr float kViaCap = 0.55f;
constexpr float kPinEps = 1e-5f;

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
        len_d1[idx] = pitch_mm * kDiagLen * 0.5f * (r0 + resist[idx + nx + 1]);
        dd1[idx] = 1.0f;
    } else {
        len_d1[idx] = 0.0f;
        dd1[idx] = 0.0f;
    }
    // (x,y+1) <-> (x+1,y)
    if (x + 1 < nx && y + 1 < ny && valid[idx + nx] && valid[idx + 1]) {
        len_d2[idx] = pitch_mm * kDiagLen * 0.5f * (resist[idx + nx] + resist[idx + 1]);
        dd2[idx] = 1.0f;
    } else {
        len_d2[idx] = 0.0f;
        dd2[idx] = 0.0f;
    }
    // Via edge (layer 0 -> layer 1)
    if (l == 0) {
        if (nl >= 2 && v0 && valid[N + rem] && r0 < 2.5f) {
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
    float* __restrict__ wv,
    float* __restrict__ inv_diag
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

__global__ void k_pcg_ap(
    int nx, int ny, int nl, int K,
    const uint8_t* __restrict__ valid,
    const float* __restrict__ wx, const float* __restrict__ wy,
    const float* __restrict__ wd1, const float* __restrict__ wd2,
    const float* __restrict__ wv,
    const float* __restrict__ p_vec,
    float* __restrict__ ap_vec,
    float* __restrict__ pap_sum
) {
    int N = nx * ny;
    int M = nl * N;
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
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
    float* __restrict__ p_vec
) {
    int k = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    float ro = rz_old[k];
    float beta = (ro > 1e-20f) ? (rz_new[k] / ro) : 0.0f;
    int pos = k * M + idx;
    p_vec[pos] = z_vec[pos] + beta * p_vec[pos];
}

__global__ void k_update_conductance(
    int nx, int ny, int nl, int K, float gamma, float dt,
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

    auto update_one = [&](float w, float& d_val, int n1, int n2, float cap) {
        if (w <= 0.0f) return;
        float q2 = 0.0f;
        for (int k = 0; k < K; ++k) {
            float q = w * (x_vec[k * M + n1] - x_vec[k * M + n2]);
            q2 += q * q;
        }
        float qm = sqrtf(q2);
        float fq = powf(qm, gamma) / (1.0f + 0.55f * powf(qm / cap, gamma));
        float nd = (1.0f - dt) * d_val + dt * fq;
        d_val = fminf(6.0f, fmaxf(1e-3f, nd));
    };

    if (wx[idx] > 0.0f) update_one(wx[idx], dx[idx], idx, idx + 1, kEdgeCap);
    if (wy[idx] > 0.0f) update_one(wy[idx], dy[idx], idx, idx + nx, kEdgeCap);
    if (wd1[idx] > 0.0f) update_one(wd1[idx], dd1[idx], idx, idx + nx + 1, kEdgeCap);
    if (wd2[idx] > 0.0f) update_one(wd2[idx], dd2[idx], idx + nx, idx + 1, kEdgeCap);
    if (idx < N && wv[idx] > 0.0f) update_one(wv[idx], dv[idx], idx, N + idx, kViaCap);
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

void normalize_percentile(float* data, int n, float pct) {
    std::vector<float> pos;
    pos.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (data[i] > 0.0f) pos.push_back(data[i]);
    }
    if (pos.empty()) return;
    size_t idx = std::min(pos.size() - 1, static_cast<size_t>(pos.size() * pct));
    std::nth_element(pos.begin(), pos.begin() + idx, pos.end());
    float denom = std::max(pos[idx], 1e-6f);
    for (int i = 0; i < n; ++i) {
        data[i] = std::min(1.0f, std::max(0.0f, data[i] / denom));
    }
}

int emit_error(const std::string& msg, uint8_t** out_buf, size_t* out_len) {
    size_t sz = 12 + msg.size();
    auto* buf = static_cast<uint8_t*>(std::malloc(sz));
    if (!buf) return 2;
    std::memcpy(buf, "PHR1", 4);
    uint32_t st = 1;
    float ms = 0.0f;
    std::memcpy(buf + 4, &st, 4);
    std::memcpy(buf + 8, &ms, 4);
    std::memcpy(buf + 12, msg.data(), msg.size());
    if (out_buf) *out_buf = buf;
    else std::free(buf);
    if (out_len) *out_len = sz;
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
    if (!req_buf || !out_buf || !out_len || req_len < 40)
        return emit_error("truncated PH01 header", out_buf, out_len);
    if (std::memcmp(req_buf, "PH01", 4) != 0)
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

    if (nx < 2 || ny < 2 || nl < 1 || nl > 2 || K < 1 || K > 512 || nx > 512 || ny > 512 || n_iters > 200)
        return emit_error("invalid PH01 dimensions", out_buf, out_len);

    size_t N = size_t(nx) * ny;
    size_t M = size_t(nl) * N;
    size_t expected = 40 + M + M * 4 + size_t(K) * M * 4;
    if (req_len != expected)
        return emit_error("PH01 payload size mismatch", out_buf, out_len);

    const uint8_t* h_valid = req_buf + 40;
    const void* h_resist = req_buf + 40 + M;
    const void* h_sources = req_buf + 40 + M + M * 4;

    std::string err_out;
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
    float gpu_ms = 0.0f;

    int blk = 256;
    int grid_m = int((M + blk - 1) / blk);
    dim3 grid_km(grid_m, K, 1);

    CUDA_OK(cudaEventCreate(&ev_s));
    CUDA_OK(cudaEventCreate(&ev_e));
    CUDA_OK(cudaEventRecord(ev_s));

    CUDA_OK(cudaMalloc(&d_valid, M));
    CUDA_OK(cudaMalloc(&d_resist, M * 4));
    CUDA_OK(cudaMalloc(&d_rhs, K * M * 4));
    CUDA_OK(cudaMalloc(&d_lx, M * 4)); CUDA_OK(cudaMalloc(&d_ly, M * 4));
    CUDA_OK(cudaMalloc(&d_ld1, M * 4)); CUDA_OK(cudaMalloc(&d_ld2, M * 4)); CUDA_OK(cudaMalloc(&d_lv, N * 4));
    CUDA_OK(cudaMalloc(&d_dx, M * 4)); CUDA_OK(cudaMalloc(&d_dy, M * 4));
    CUDA_OK(cudaMalloc(&d_dd1, M * 4)); CUDA_OK(cudaMalloc(&d_dd2, M * 4)); CUDA_OK(cudaMalloc(&d_dv, N * 4));
    CUDA_OK(cudaMalloc(&d_wx, M * 4)); CUDA_OK(cudaMalloc(&d_wy, M * 4));
    CUDA_OK(cudaMalloc(&d_wd1, M * 4)); CUDA_OK(cudaMalloc(&d_wd2, M * 4)); CUDA_OK(cudaMalloc(&d_wv, N * 4));
    CUDA_OK(cudaMalloc(&d_invd, M * 4));
    CUDA_OK(cudaMalloc(&d_x, K * M * 4));
    CUDA_OK(cudaMalloc(&d_r, K * M * 4));
    CUDA_OK(cudaMalloc(&d_z, K * M * 4));
    CUDA_OK(cudaMalloc(&d_p, K * M * 4));
    CUDA_OK(cudaMalloc(&d_ap, K * M * 4));
    CUDA_OK(cudaMalloc(&d_rz0, K * 4));
    CUDA_OK(cudaMalloc(&d_rz1, K * 4));
    CUDA_OK(cudaMalloc(&d_pap, K * 4));
    CUDA_OK(cudaMalloc(&d_out_tot, M * 4));
    CUDA_OK(cudaMalloc(&d_out_flw, K * M * 4));

    CUDA_OK(cudaMemcpy(d_valid, h_valid, M, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_resist, h_resist, M * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_rhs, h_sources, K * M * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_x, 0, K * M * 4));

    k_init_lengths<<<grid_m, blk>>>(nx, ny, nl, pitch_mm, via_len_mm, d_valid, d_resist,
                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                    d_dx, d_dy, d_dd1, d_dd2, d_dv);

    for (uint32_t it = 0; it < n_iters; ++it) {
        k_compute_weights_and_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid,
                                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                                    d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                                    d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd);
        k_build_inv_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd);

        // Warm-started Jacobi-PCG: more steps on iter 0 from zero, fewer warm-started steps after
        int pcg_steps = (it == 0) ? 140 : 72;
        CUDA_OK(cudaMemset(d_rz0, 0, K * 4));
        k_pcg_init<<<grid_km, blk>>>(nx, ny, nl, K, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd,
                                     d_rhs, d_x, d_r, d_p, d_rz0);
        for (int s = 0; s < pcg_steps; ++s) {
            CUDA_OK(cudaMemset(d_pap, 0, K * 4));
            k_pcg_ap<<<grid_km, blk>>>(nx, ny, nl, K, d_valid, d_wx, d_wy, d_wd1, d_wd2, d_wv, d_p, d_ap, d_pap);
            CUDA_OK(cudaMemset(d_rz1, 0, K * 4));
            k_pcg_step_xr<<<grid_km, blk>>>(int(M), int(K), d_valid, d_invd, d_p, d_ap, d_rz0, d_pap, d_x, d_r, d_z, d_rz1);
            k_pcg_update_p<<<grid_km, blk>>>(int(M), int(K), d_z, d_rz0, d_rz1, d_p);
            std::swap(d_rz0, d_rz1);
        }
        k_update_conductance<<<grid_m, blk>>>(nx, ny, nl, K, gamma, dt,
                                              d_wx, d_wy, d_wd1, d_wd2, d_wv, d_x,
                                              d_dx, d_dy, d_dd1, d_dd2, d_dv);
    }

    // Final field extraction (only compute weights when n_iters == 0 so Q uses w_old matching x_old)
    if (n_iters == 0) {
        k_compute_weights_and_diag<<<grid_m, blk>>>(nx, ny, nl, d_valid,
                                                    d_lx, d_ly, d_ld1, d_ld2, d_lv,
                                                    d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                                    d_wx, d_wy, d_wd1, d_wd2, d_wv, d_invd);
    }
    k_extract_fields<<<grid_m, blk>>>(nx, ny, nl, K, d_valid,
                                      d_dx, d_dy, d_dd1, d_dd2, d_dv,
                                      d_wx, d_wy, d_wd1, d_wd2, d_wv, d_x,
                                      d_out_tot, d_out_flw);
    CUDA_OK(cudaEventRecord(ev_e));
    CUDA_OK(cudaEventSynchronize(ev_e));
    CUDA_OK(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));

    {
        size_t out_sz = 12 + (1 + size_t(K)) * M * 4;
        auto* buf = static_cast<uint8_t*>(std::malloc(out_sz));
        if (!buf) {
            err_out = "host malloc failed";
            goto cleanup;
        }
        std::memcpy(buf, "PHR1", 4);
        uint32_t st = 0;
        std::memcpy(buf + 4, &st, 4);
        std::memcpy(buf + 8, &gpu_ms, 4);
        float* h_tot = reinterpret_cast<float*>(buf + 12);
        float* h_flw = h_tot + M;
        CUDA_OK(cudaMemcpy(h_tot, d_out_tot, M * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_flw, d_out_flw, K * M * 4, cudaMemcpyDeviceToHost));

        normalize_percentile(h_tot, int(M), 0.985f);
        for (uint32_t k = 0; k < K; ++k) {
            normalize_percentile(h_flw + size_t(k) * M, int(M), 0.990f);
        }
        *out_buf = buf;
        *out_len = out_sz;
    }

cleanup:
    if (ev_s) cudaEventDestroy(ev_s);
    if (ev_e) cudaEventDestroy(ev_e);
    cudaFree(d_valid); cudaFree(d_resist); cudaFree(d_rhs);
    cudaFree(d_lx); cudaFree(d_ly); cudaFree(d_ld1); cudaFree(d_ld2); cudaFree(d_lv);
    cudaFree(d_dx); cudaFree(d_dy); cudaFree(d_dd1); cudaFree(d_dd2); cudaFree(d_dv);
    cudaFree(d_wx); cudaFree(d_wy); cudaFree(d_wd1); cudaFree(d_wd2); cudaFree(d_wv);
    cudaFree(d_invd);
    cudaFree(d_x); cudaFree(d_r); cudaFree(d_z); cudaFree(d_p); cudaFree(d_ap);
    cudaFree(d_rz0); cudaFree(d_rz1); cudaFree(d_pap);
    cudaFree(d_out_tot); cudaFree(d_out_flw);
    if (!err_out.empty()) return emit_error(err_out, out_buf, out_len);
    return 0;
}
