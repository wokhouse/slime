#include "slime_capi.h"
#include "slime_wire.hpp"

#include <cstdlib>
#include <exception>
#include <stdexcept>

namespace {
// SL01's shared decoder resizes vectors before reading their elements. Walk
// lengths without allocating first, so even a corrupt count in a short frame
// cannot request gigabytes or run a multi-billion-iteration decode loop.
void check_frame(const uint8_t* data, size_t len) {
    if (!data || len < 8) throw std::invalid_argument("truncated header");
    if (std::memcmp(data, "SL01", 4)) throw std::invalid_argument("bad magic (expected SL01)");
    slime::wire::Reader r{data, len, 4, true};
    if (r.u32() > 2) throw std::invalid_argument("unknown solve mode");
    auto skip = [&](size_t bytes) {
        if (!r.ok || bytes > len - r.pos) throw std::invalid_argument("truncated SL01 request");
        r.pos += bytes;
    };
    auto array = [&](size_t stride) { skip(size_t(r.u32()) * stride); };
    auto each = [&](auto read) {
        uint32_t n = r.u32();
        for (uint32_t i = 0; i < n; ++i) read();
    };
    auto poly = [&] { array(16); each([&] { array(16); }); };
    array(1); skip(1 + 4*8 + 1 + 2*8); // board name, face, gaps, circle
    array(8); array(8); each(poly); each(poly); each(poly);
    each([&] { // parts
        skip(4); array(1); const auto flags = r.u8();
        skip(24); array(1); poly(); if (flags & 8) poly();
        array(8);
        each([&] { array(1); skip(4); array(1); skip(20); poly(); }); // pads
    });
    each([&] { array(1); array(1); skip(8); poly(); }); // obstacles
    each([&] { array(1); skip(9); array(4); poly(); }); // rules
    each([&] { skip(4); array(1); skip(20); array(8); }); // nets
    each([&] { array(1); skip(4); array(1); skip(4*4 + 2*8 + 1); }); // branches
    array(4); skip(4 + 8 + 8 + 1 + 8 + 4 + 4 + 8 + 4); // seeds and scalar options
    array(4); each([&] { array(4); }); skip(1); array(24); array(4);
    if (!r.ok || r.pos != len) throw std::invalid_argument("malformed SL01 request");
}

int emit(const std::vector<uint8_t>& bytes, int status, uint8_t** out, size_t* len) noexcept {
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
        check_frame(req_buf, req_len);
        slime::BoardData b;
        slime::SolverConfig cfg;
        uint32_t mode;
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
    return "Slime 2 (SL01/SLR1/PH01, C++20, OpenMP)";
#else
    return "Slime 2 (SL01/SLR1/PH01, C++20)";
#endif
}

#ifndef SLIME_HAS_CUDA
extern "C" int slime_has_cuda(void) { return 0; }

extern "C" int slime_physarum_solve_binary(const uint8_t*, size_t,
                                           uint8_t** out_buf, size_t* out_len) {
    if (out_buf) *out_buf = nullptr;
    if (out_len) *out_len = 0;
    const char* msg = "CUDA Physarum not built in this binary";
    const size_t sz = 12 + std::strlen(msg);
    auto* buf = static_cast<uint8_t*>(std::malloc(sz));
    if (!buf) return 2;
    std::memcpy(buf, "PHR1", 4);
    uint32_t st = 1;
    float ms = 0.0f;
    std::memcpy(buf + 4, &st, 4);
    std::memcpy(buf + 8, &ms, 4);
    std::memcpy(buf + 12, msg, std::strlen(msg));
    *out_buf = buf;
    *out_len = sz;
    return 1;
}
#endif
