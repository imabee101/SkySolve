#ifndef SKYSOLVE_H
#define SKYSOLVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Resizes and returns the thread-local request/response byte buffer (`header_json || raw_sensor_bytes`).
uint8_t* buffer(size_t n);

/// Returns the byte length of the JSON response written by `process(header_len)`.
size_t size(void);

/// Executes a SkySolve PNT operation where the first `header_len` bytes in `buffer` are UTF-8 JSON
/// and any remaining bytes are raw sensor pixels/depth/burst payloads. Returns pointer to UTF-8 JSON reply.
const uint8_t* process(size_t header_len);

#ifdef __cplusplus
}
#endif

#endif /* SKYSOLVE_H */
