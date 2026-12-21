# Port log (closed loop record)

All commits on the private repo hawkqiang/llama.cpp-arc-a730m-sycl.
Upstream base: ggml-org/llama.cpp 6a72ead8115d17ffe8d37bd32d49cd1135548f96 (b13559, 2026-12-20).

## Branches

| branch | content |
|---|---|
| upstream-base | upstream 6a72ead8 + build tooling only (`a730m/build/*`, `.github/workflows/build-a730m-sycl.yml`, docs) - **no llama.cpp source change** (= baseline) |
| a730m-stable | upstream-base + ported, generally-applicable optimizations |
| a730m-experimental | a730m-stable + experimental optimizations |

## Round 1 - baseline build attempt (run 50731475064 on e7571ed0a)

- Changes: workflow + package.ps1 + smoke-test.ps1 added (build tooling); first push registered only partially.
- Result: CMake configure OK; **CMake build failed** at `ggml/src/ggml-cpu/tiled/tiled-kernel.cpp(157,28)`:
  `always_inline function '_mm512_dpbusd_epi32' requires target feature 'avx512vnni'...`
- Cause: `GGML_CPU_ALL_VARIANTS=ON` + `icx` CXX. ggml-cpu/CMakeLists.txt only adds `-mavx512vnni` when
  `CMAKE_C_COMPILER_ID STREQUAL "Clang"`; with icx the id is IntelLLVM so the flag is missing.
  (upstream windows-cpu release uses a clang toolchain file, which is why it works there.)
- Fix (e137f773a): drop `GGML_CPU_ALL_VARIANTS` -> one portable ggml-cpu (GGML_NATIVE=OFF).
  CPU fallback stays (single `ggml-cpu.dll`), no host-CPU-specific ISA is required.
  Also bump BUILD_RECIPE_VERSION v1 -> v2; add the reference-project audit docs.
- Related: bash `$tag:` interpolation parse error in the oneAPI install step (fixed e7571ed0a).

## Round 2 - baseline build attempt (run 50734014676 on e137f773a)

- CMake configure OK, **CMake build OK** (~34 min).
- Failed in packaging: PE dependency check: 16 unresolved imports `libcrypto-3-x64.dll`,
  `libssl-3-x64.dll` (llama.exe, llama-cli-impl.dll, llama-server-impl.dll, llama-common.dll, tests ...).
- Cause: runner has system OpenSSL 3.6.5 (`Found OpenSSL ... 3.6.5`); LLAMA_OPENSSL default ON makes
  llama binaries import it. These DLLs are not shipped with the ZIP and must not be.
- Fix (24335acd76): add `-DLLAMA_OPENSSL=OFF` (same as upstream win-build-sycl.bat "no-ssl").
  HTTPS (openssl) support in llama-server is off in this build.

## Round 3 - baseline build attempt (run 50741676268 on 24335acd76)

- CMake build OK, **package OK** (PE dependency closure passed, zip written, build-info + SHA256SUMS OK).
- Smoke test failed: `error while handling argument "--device": invalid device: CPU`
  (this llama.cpp takes `--device <registered device id>`; "none" = no offload; CPU is not a device id).
- Fix (a81024f617): smoke test uses `-ngl 0` for the CPU fallback (no --device).

## Round 4 - baseline build attempt (run 50749197539 on a81024f617)  -- in progress

- Expect: build -> package -> smoke -> upload artifact `llama-a730m-sycl-baseline-win-x64`.

## Port commits on a730m-stable (rebased onto a81024f617)

1. 6f5a7f4e8 `a730m: SYCL graph multi-graph structural key + bounded LRU cache`
   - source: NeusoftYNeoHuai/llama.cpp-arc-a770-sycl (MIT), common.hpp + ggml-sycl.cpp
   - files: ggml/src/ggml-sycl/common.hpp, ggml/src/ggml-sycl/ggml-sycl.cpp
   - switch: GGML_SYCL_GRAPH_MAX_CACHED (1..64, default 16); =1 single slot (old behaviour)
2. e33a4d122 `a730m: SYCL graph: bypass oneDNN for small batches when graph is enabled`
   - source: same, mul_mat_uses_onednn hunk
   - switch: GGML_SYCL_GRAPH_ONEDNN_MAX_COLS (default 16, 0=off)
   - only active when GGML_SYCL_ENABLE_GRAPH=1 (upstream default is 0)

## Not ported (see a770-patch-audit.md for reasoning)

- IQ2_XS/IQ2_S ESIMD XMX grouped GEMM (IQ2 only; 48 conflict hunks in fused-gemm-esimd.cpp)
- IQ2 SLM codebook MMVQ + branchless sign mask (IQ2 only; upstream mmvq.cpp changed a lot)
- MoE gate+up+SwiGLU SLM fusion (IQ2 only)
- DSV4_HC_POST fusion (Qwen4/DeepSeek-v4 only; cannot be tested here - no Qwen4 model)
- MMVQ token threshold env (upstream already has MMVQ_MAX_BATCH_SIZE=8 default)
- per-token MoE mmvq dims (already in upstream master)
- empty expert slot skip (already in upstream master: i02 == -1 skipped slot)
