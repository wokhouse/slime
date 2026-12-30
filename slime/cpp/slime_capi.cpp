#include "slime_capi.h"
#include "slime_wire.hpp"

#include <cstdlib>
#include <exception>

namespace {
int emit(const std::vector<uint8_t>& bytes, int status, uint8_t** out, size_t* len) noexcept {
    if (bytes.empty()) return 2;
    auto* buf = static_cast<uint8_t*>(std::malloc(bytes.size()));
    if (!buf) return 2;
    std::memcpy(buf, bytes.data(), bytes.size());
    *out = buf;
    *len = bytes.size();
    return status;
}

int failure(const char* msg, uint8_t** out, size_t* len) noexcept {
    try {
        return emit(slime::encode_error_response(msg), 1, out, len);
    } catch (...) { // even encoding an allocation failure may fail
        return 2;
    }
}
} // namespace

extern "C" int slime_solve_binary(const uint8_t* req_buf, size_t req_len,
                               uint8_t** out_buf, size_t* out_len) {
    if (out_buf) *out_buf = nullptr;
    if (out_len) *out_len = 0;
    if (!out_buf || !out_len) return 1;
    try {
        slime::BoardData b;
        slime::SolverConfig cfg;
        uint32_t mode = 0;
        std::string error;
        if (!slime::decode_solve_request_with_mode(req_buf, req_len, mode, b, cfg, error))
            return failure(error.c_str(), out_buf, out_len);
        slime::SolveResult result;
        switch (mode) {
            case 0: result = slime::solve_portfolio(b, cfg); break;
            case 1: result = slime::solve_single_seed(b, cfg, cfg.seeds.empty() ? 42 : cfg.seeds.front()); break;
            case 2: result = slime::solve_incremental(b, cfg); break;
            default: return failure("unknown solve mode", out_buf, out_len);
        }
        return emit(slime::encode_solve_response(result), 0, out_buf, out_len);
    } catch (const std::exception& e) {
        return failure(e.what(), out_buf, out_len);
    } catch (...) {
        return failure("unknown Slime failure", out_buf, out_len);
    }
}

extern "C" void slime_free_buffer(uint8_t* buf) { std::free(buf); }

extern "C" const char* slime_version_string(void) {
#ifdef _OPENMP
    return "Slime 3 (SL01/SL02/SLR1/PH01/PH02, Pin-Relations, C++20, OpenMP)";
#else
    return "Slime 3 (SL01/SL02/SLR1/PH01/PH02, Pin-Relations, C++20)";
#endif
}

#ifndef SLIME_HAS_CUDA
extern "C" int slime_has_cuda(void) { return 0; }

extern "C" int slime_physarum_solve_binary(const uint8_t* req_buf, size_t req_len,
                                           uint8_t** out_buf, size_t* out_len) {
    if (out_buf) *out_buf = nullptr;
    if (out_len) *out_len = 0;
    if (!out_buf || !out_len) return 1;
    const bool is_v2 = (req_buf && req_len >= 4 && std::memcmp(req_buf, SLIME_MAGIC_PH02, 4) == 0);
    const char* msg = "CUDA Physarum not built in this binary";
    const size_t msg_len = std::strlen(msg);
    const size_t hdr_sz = is_v2 ? 16 : 12;
    const size_t sz = hdr_sz + msg_len;
    auto* buf = static_cast<uint8_t*>(std::malloc(sz));
    if (!buf) return 2;
    std::memcpy(buf, is_v2 ? SLIME_MAGIC_PHR2 : SLIME_MAGIC_PHR1, 4);
    uint32_t st = 1;
    float ms = 0.0f;
    std::memcpy(buf + 4, &st, 4);
    std::memcpy(buf + 8, &ms, 4);
    if (is_v2) {
        uint32_t fl = 0;
        std::memcpy(buf + 12, &fl, 4);
    }
    std::memcpy(buf + hdr_sz, msg, msg_len);
    *out_buf = buf;
    *out_len = sz;
    return 1;
}
#endif
