#ifndef SLIME_CAPI_H
#define SLIME_CAPI_H

#include "slime_proto.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Little-endian binary framing:
//   Request:  magic[4]="SL01", uint32 mode (0=portfolio, 1=single, 2=incremental), payload...
//   Response: magic[4]="SLR1", uint32 status (0=ok, nonzero=err), payload...
//
// Return codes for slime_solve_binary and slime_physarum_solve_binary:
//   0 = success (*out_buf holds an allocated SLR1/PHR1 response; free with slime_free_buffer)
//   1 = encoded error (*out_buf holds an allocated SLR1/PHR1 error response when out_buf/out_len
//       are non-null; if either pointer is null, nothing is allocated)
//   2 = allocation or null-state failure (*out_buf is null, *out_len is 0 if non-null)

// Solve a Slime request encoded in SL01 binary format.
// Allocates *out_buf (caller frees with slime_free_buffer).
int slime_solve_binary(const uint8_t* req_buf, size_t req_len,
                    uint8_t** out_buf, size_t* out_len);

// Free a buffer allocated by slime_solve_binary or slime_physarum_solve_binary.
void slime_free_buffer(uint8_t* buf);

// Return engine version / build info string (static storage, do not free).
const char* slime_version_string(void);

// Solve a 2-layer multi-commodity Physarum PH01 request (CUDA-accelerated when compiled with nvcc).
// Allocates *out_buf (caller frees with slime_free_buffer).
int slime_physarum_solve_binary(const uint8_t* req_buf, size_t req_len,
                                uint8_t** out_buf, size_t* out_len);

// Returns 1 if CUDA GPU acceleration is available, 0 otherwise.
int slime_has_cuda(void);

#ifdef __cplusplus
}
#endif

#endif // SLIME_CAPI_H
