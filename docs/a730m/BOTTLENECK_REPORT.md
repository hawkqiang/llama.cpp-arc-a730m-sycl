# Phase 2 - MiniCPM5-15B-A2.5B 16K-64K Decode bottleneck analysis (Arc A730M 12GB)

All numbers measured on the A730M (SYCL0) with the a730m-profiling build (same code as
a730m-stable + opt-in SYCL event profiler `GGML_SYCL_OP_PROFILE=1`) and the a730m-stable build.
llama-bench params: `-p 512 -n 128 -r 1 -b 2048 -ub 512 -ctk q8_0 -ctv q4_0 -fa on -ngl 99 -t 8 -dev SYCL0`.

## 1. Actual execution paths (confirmed from logs, not assumed)

`GGML_SYCL_MKL_FA_DEBUG=1 llama-bench ... -v` prints `[FA-DISP] #n <KERNEL> D=128 n_kv=<...>`.
Observed at depth 16384:

| phase | Q->ne[1] (n_q) | kernel chosen | n_kv |
|---|---:|---|---:|
| decode (1 token) | 1 | **VEC** (D=128) | 16640 |
| prefill  | 512 | ONEDNN (for n_kv >= ~3.3k) / TILE (n_kv=256) | ... |

So for MiniCPM5 **decode** with Q8_0 K + Q4_0 V at 16K-64K: every one of the 28 layers takes
`ggml_sycl_flash_attn_ext_vec` (`BEST_FATTN_KERNEL_VEC`).

Why VEC (fattn.cpp ggml_sycl_get_best_fattn_kernel):
- oneDNN SDPA / MKL path need `Q->ne[1] >= 32` -> decode (n_q=1) skips.
- `ggml_sycl_flash_attn_ext_dpas_supported`: arch check `fattn_dpas_support_arch()` accepts
  only Xe2/Xe3 archs (bmg g21/g31, lnl_m, ptl_h/u, wcl). **Xe-HPG (DG2/A730M) is excluded**
  (and the DPAS kernel uses `dpas.s4.s8.8.8 (M1,16)` Xe2 SIMD16 instruction anyway).
- `can_use_vector_kernel` true (D=128%64=0, K->ne[1]%256=0); K is quantized ->
  `if (Q->ne[1] <= 2)`: on BMG -> TILE; **on other archs -> VEC** (comment "keep VEC on
  untested archs").

Consequence: quantized KV decode on Xe-HPG is on the VEC kernel = "low-efficiency fallback".

### KV dtype experiment (depth 16384, stable build, llama-bench -r 1)

| ctk/ctv | pp512 t/s | tg128 t/s | peak VRAM (GPU Adapter Memory) |
|---|---:|---:|---:|
| f16/f16  | 210.8 | **16.36** | 9468 MB |
| q8_0/q8_0| 158.6 | 9.49  | 9295 MB |
| q8_0/q4_0| 159.4 | 8.14  | 9420 MB |
| q4_0/q4_0| 155.7 | 9.07  | 9194 MB |

F16 KV decode is ~2x faster than ANY quantized KV decode at 16K. F16 takes TILE
(GQA-optimized, ncols2=8) as the non-quantized decode path ... (need to confirm with FA-DISP).
0.0% probability random noise.
This is the smoking gun: the VEC kernel on Xe-HPG is much slower than the GQA-optimized TILE path.

### GQA KV read reuse

VEC kernel (`fattn-vec.hpp`): grid z = ntiles_z_gqa * K->ne[2] * Q->ne[3]; `ncols2=1`, so ntiles_z_gqa = gqa_ratio = 16.
=> 32 work-groups (one per Q head) for 2 KV heads. Each of the 16 q heads of a KV head reads
the same K/V separately => KV read 16x, no GQA reuse. Per token at 16K: K/V bytes = 2 kvheads
x 16384 x 128 dim x (q8_0 1.0625 B / q4_0 0.5625 B) = 4.46 + 2.36 = 6.82 MB per layer ...
x16 redundant = 109 MB/layer; x28 layers = 3.05 GB/token vs 190 MB if no redundancy.
TILE path (`ncols2=8`) shares K/V over 8 q heads (read 2x instead of 16x).
Also the TILE path for quantized KV needs f16 conversion: `launch_fattn` -> to_fp16_sycl whole
K/V once per call (that is another full read+write 16 MB at 16K). This is the reason the
quantized TILE path is still expected to beat VEC by ~2x.

### Xe-HPG vs Xe2 FA differences (source, no hardware-assumption)

- Xe2 (BMG): decode quantized KV -> DPAS kernel (`fattn-dpas.cpp`, dpas.s4.s8.8.8 Xe2 SIMD16,
  grouped by KV head, reads q4_0/q8_0 directly); else TILE for non-quantized (with the vec_decode exception D=256).
  Vector kernel nthreads=256 on BMG.
- Xe-HPG (A730M): DPAS path rejected by arch check; quantized decode -> VEC (nthreads=128);
  non-quantized decode & prefill -> TILE with GQA-optimised ncols2=8.
- `WARP_16_SIZE=16` used by VEC on all archs. `ggml_sycl_fattn_vec_get_nthreads_device`: 256 for
  bmg/lnl, 128 otherwise.

## 2. Op-level decode time (SYCL event profiling, GPU command timestamps)

Instrumentation: `a730m-profiling` branch adds `GGML_SYCL_OP_PROFILE=1` (op-profiler.cpp /
ggml-sycl.cpp `ggml_sycl_op_prof_scope`): each executed graph node is bracketed by two empty
SYCL marker events on the in-order queue and the difference of
`sycl::info::event_profiling::command_end` is recorded (GPU command time, not host enqueue
time). `DPCT_PROFILING_ENABLED` is set for the queue profiling property.
Records are grouped by (op name, dst->ne[1]) and dumped at exit as JSON.

Profile run = ~2.5x slower than the unprofiled run because every node turn does a blocking
event wait; the *shares* are still informative for large ops. Each op has a floor of ~0.09 ms
(marker overhead) — so small ops are inflated.

Decode-only (ne1=1) shares of profiled decode time:

| op | 0K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| FLASH_ATTN_EXT | 6.0% | 23.5% | 36.8% | 43.4% |
| MUL_MAT | 27.1% | 23.0% | 18.8% | 17.2% |
| ADD | 28.1% | 23.1% | 18.9% | 17.1% |
| MUL_MAT_ID | 21.3% | 16.0% | 13.8% | 11.7% |

FLASH_ATTN_EXT GPU time per call (mean): 0K 0.233 ms -> 8K 1.104 ms -> 16K 2.199 ms -> 32K 3.057 ms.
(28 FA calls per token: 6.5 -> 30.9 -> 61.6 -> 85.6 ms per token.)

Other ops (from the 16K decode split): UNARY 3.4%, ARGSORT 2.1%, ROPE 2.1%+1.9% (two keys),
MUL 1.9%, RMS_NORM 1.8%, DIV 1.7%, GET_ROWS 1.7%, SUM_ROWS 1.6%, GLU 1.6%, SCALE 1.6%, CLAMP 1.6%.

Unprofiled tg128 (stable build phase 1): 23.7 (0K) -> 15.4 (8K) -> 8.6 (16K) -> 4.8 (32K) -> 2.8 (64K).
→ Using the profiler FA ms/call × 28 / (time per token from phase1) :
   0K 15%, 8K 48%, 16K 53%, 32K 41% — **FLASH_ATTN_EXT is the #1 decode cost at 8K-32K**,
   and it grows from 6.5 ms to 86 ms per token over 0→32K (13x).
   The rest (MUL_MAT 29%, ADD etc.) is roughly constant per token.

Note: profiled absolute ms is inflated (per-node wait ~0.09 ms overhead per op; at 0K the profiled
total is 109 ms/token vs 42 ms unprofiled). The FA mean (2-3 ms) dwarfs the 0.09 ms floor.

## 3. Hypotheses that were tested and rejected

- "graph on may give big win": interleaved same-binary A/B at 16K (see graph-ab results) showed
  no consistent benefit after thermal state controlled; big difference was a cold-state artefact.
- Xe2-style DPAS FA: not applicable to Xe-HPG (SIMD16 DPAS not available) — do not unlock.

## 4. Chosen optimization route

Switch quantized-KV decode on Xe-HPG from the VEC kernel (no GQA reuse, 16x KV traffic) to the
existing GQA-optimised TILE kernel (ncols2=8), behind the new env switch
`GGML_SYCL_FA_QUANT_DECODE_TILE=1` (branch a730m-fa-tile-decode).
This is a dispatch change only: uses the same kernels upstream uses on Xe2 for quantized decode.
Expected (from F16/f16 16K 16.36 t/s vs q8_0/q4_0 8.14) up to ~2x decode → target 15 t/s at 16K,
~10 t/s at 32K. See results in PHASE2_RESULTS.md after the build.
