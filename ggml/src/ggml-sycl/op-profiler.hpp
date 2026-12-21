//
// SYCL op-level GPU profiler (opt-in, GGML_SYCL_OP_PROFILE=1).
//
// Times every executed graph node with SYCL events on the in-order queue and
// accumulates per-op statistics. The timestamps are SYCL event profiling
// timestamps (GPU command start/end), not host submission time.
//
// Env:
//   GGML_SYCL_OP_PROFILE=1        enable
//   GGML_SYCL_OP_PROFILE_OUT=f    write JSON stats at process exit (default stdout)
//

#ifndef GGML_SYCL_OP_PROFILER_HPP
#define GGML_SYCL_OP_PROFILER_HPP

#include <cstdint>

namespace ggml_sycl_op_prof {

// true when GGML_SYCL_OP_PROFILE is set to a non-zero value
bool enabled();

// record one op observation: GPU time in nanoseconds between two event
// timestamps, with a group label (op name + batch signature) and the op code
void record(const char * op_name, int op_code, int64_t ne1, int64_t ns);

void dump_and_reset();

// RAII scope: creates the begin/end SYCL marker events around a node
struct scope;

} // namespace ggml_sycl_op_prof

#endif // GGML_SYCL_OP_PROFILER_HPP
