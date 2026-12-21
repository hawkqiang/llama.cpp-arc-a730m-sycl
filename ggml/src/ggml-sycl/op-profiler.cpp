//
// SYCL op-level GPU profiler (opt-in, GGML_SYCL_OP_PROFILE=1).
//

#include "op-profiler.hpp"

#include <sycl/sycl.hpp>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>

namespace ggml_sycl_op_prof {

struct entry {
    int64_t count    = 0;
    int64_t total_ns = 0;
    int64_t min_ns   = 0;
    int64_t max_ns   = 0;
};

struct key_t {
    std::string op;
    int         op_code;
    int64_t     ne1;
    bool operator<(const key_t & o) const { return std::tie(op, op_code, ne1) < std::tie(o.op, o.op_code, o.ne1); }
};

static std::mutex                    g_mutex;
static std::map<key_t, entry>       g_stats;
static int                           g_enabled = -1;
static bool                          g_atexit_registered = false;

bool enabled() {
    if (g_enabled < 0) {
        const char * e = getenv("GGML_SYCL_OP_PROFILE");
        g_enabled = (e != nullptr && atoi(e) != 0) ? 1 : 0;
    }
    return g_enabled != 0;
}

void record(const char * op_name, int op_code, int64_t ne1, int64_t ns) {
    std::lock_guard<std::mutex> lk(g_mutex);
    key_t k{ std::string(op_name ? op_name : "?"), op_code, ne1 };
    entry & e = g_stats[k];
    e.count++;
    e.total_ns += ns;
    if (e.count == 1) { e.min_ns = ns; e.max_ns = ns; }
    else { if (ns < e.min_ns) e.min_ns = ns; if (ns > e.max_ns) e.max_ns = ns; }
}

static void write_stats() {
    std::lock_guard<std::mutex> lk(g_mutex);
    const char * out = getenv("GGML_SYCL_OP_PROFILE_OUT");
    FILE * f = out ? fopen(out, "w") : stdout;
    if (!f) return;
// JSON-ish (hand-written to avoid extra deps)
    fprintf(f, "{\n");
    bool first = true;
    for (const auto & kv : g_stats) {
        const key_t & k = kv.first;
        const entry & e = kv.second;
        if (!first) fprintf(f, ",\n");
        first = false;
        fprintf(f, "  \"%s|ne1=%" PRId64 "\": {\"op\":\"%s\",\"op_code\":%d,\"ne1\":%" PRId64
                   ",\"count\":%" PRId64 ",\"total_ms\":%.3f,\"mean_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f}",
                k.op.c_str(), k.ne1, k.op.c_str(), k.op_code, k.ne1, e.count,
                e.total_ns / 1e6,
                e.count ? (e.total_ns / 1e6 / (double) e.count) : 0.0,
                e.min_ns / 1e6, e.max_ns / 1e6);
    }
    fprintf(f, "\n}\n");
    if (out) fclose(f);
}

void dump_and_reset() {
    write_stats();
    std::lock_guard<std::mutex> lk(g_mutex);
    g_stats.clear();
}

namespace {
struct at_exit_dumper {
    ~at_exit_dumper() {
        if (enabled()) { write_stats(); }
    }
};
static at_exit_dumper g_dumper;
} // namespace

} // namespace ggml_sycl_op_prof
