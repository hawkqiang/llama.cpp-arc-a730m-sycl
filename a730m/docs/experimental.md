# a730m-experimental

Branch: a730m-experimental  = a730m-stable + experimental changes.

## Contents

1. (`experimental: default SYCL graph ON`) ggml/src/ggml-sycl/ggml-sycl.cpp:
   g_ggml_sycl_enable_graph default 0 -> 1. GGML_SYCL_ENABLE_GRAPH=0 still turns it off.
   Rationale: the A770 patch recommends GGML_SYCL_ENABLE_GRAPH=1 (together with
   SYCL_CACHE_PERSISTENT=1). With the a730m-stable graph-key + oneDNN small-batch bypass
   the graph path can replay for draft/verify shapes. NOT validated on hardware yet:
   the local GPU's Level Zero driver started aborting (ze_intel_gpu64.dll 0xC0000409)
   before any benchmark could run - see results/incidents.

## Status

Experimental = candidate only. Treat perf/quality claims as unverified until a local
A730M run is possible. baseline (upstream-base) is the reference.
