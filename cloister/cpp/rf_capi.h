#ifndef RF_CAPI_H
#define RF_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Wire format magic & version (shared between Python client, ctypes C API, and Bing Bong TCP server)
// Little-endian binary framing:
//   Request:  magic[4]="RF01", uint32 mode (0=portfolio, 1=single, 2=incremental), payload...
//   Response: magic[4]="RFR1", uint32 status (0=ok, nonzero=err), payload...
#define RF_WIRE_VERSION 1

// Solve a RouteFlow request encoded in binary format.
// Allocates *out_buf (caller frees with rf_free_buffer). Returns 0 on success.
int rf_solve_binary(const uint8_t* req_buf, size_t req_len,
                    uint8_t** out_buf, size_t* out_len);

// Free a buffer allocated by rf_solve_binary.
void rf_free_buffer(uint8_t* buf);

// Return engine version / build info string (static storage, do not free).
const char* rf_version_string(void);

#ifdef __cplusplus
}
#endif

#endif // RF_CAPI_H
