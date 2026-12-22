# Phase 2 results summary (2026-12-22)

## Artifacts / branches

| branch | what | run | artifact |
|---|---|---|---:|
| a730m-profiling (dc3f3c211) | stable + opt-in SYCL event op profiler (GGML_SYCL_OP_PROFILE=1) | 50826683662 | llama-a730m-sycl-profiling-win-x64 |
| a730m-fa-tile-decode (5311e190) | stable + GGML_SYCL_FA_QUANT_DECODE_TILE switch (default 0) | 50853899412 (dispatch build_profile=stable) | llama-a730m-sycl-stable-win-x64 (this run) |

Local dirs: ...\6a72ead8...\profiling, ...\fa-tile-decode; results: results\phase2\

## 1. Op-level decode time (SYCL event profiling) -- see BOTTLENECK_REPORT.md

Decode-only share of profiled decode time (GGML_SYCL_OP_PROFILE):

| op | 0K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| FLASH_ATTN_EXT | 6.0% | 23.5% | 36.8% | 43.4% |
| MUL_MAT | 27.1% | 23.0% | 18.8% | 17.2% |
| ADD | 28.1% | 23.1% | 18.9% | 17.1% |
| MUL_MAT_ID | 21.3% | 16.0% | 13.8% | 11.7% |

FA GPU time/call: 0.233 -> 1.104 -> 2.199 -> 3.057 ms (depth 0/8K/16K/32K), 28 calls/token.
Raw json: results/phase2/opprof-d<depth>.json (+ ...-pponly.json prefill-only split runs),
split tables: opprof-decode-split.json.

Path (FA-DISP logs, 16K): decode -> VEC (D=128, n_kv=16640); prefill -> ONEDNN/TILE.
Xe-HPG has no DPAS FA path (arch check; dpas is Xe2 SIMD16).

## 2. KV cache dtype matrix (16K, stable build, llama-bench -r 1)

| ctk/ctv | pp512 | tg128 | peak VRAM |
|---|---:|---:|---:|
| f16/f16   | 210.8 (first, cold) -> 183.4 (re-run warm) | 16.36 (cold) -> 13.11 (warm) | 9468 MB |
| q8_0/q8_0 | 158.6 | 9.49 | 9295 MB |
| q8_0/q4_0 | 159.4 | 8.14 | 9420 MB |
| q4_0/q4_0 | 155.7 | 9.07 | 9194 MB |

F16/F16 KV also at 32K and 64K (stable build):
| depth | pp512 | tg128 | peak VRAM |
|---|---:|---:|---:|
| 32768 | 183.4 | 10.21 | 9866 MB |
| 65536 | 113.4 | 4.93  | 10808 MB |

=> f16/f16 KV (same weights, same context, higher precision) gives:
16K 13.1-16.4 t/s (q8/q4: 8.6), 32K 10.2 (4.8), 64K 4.93 (2.8).
It meets 16K (>=15 when cold state, ~13 warm) and 32K(>=10) target; 64K 4.93 < 6.

## 3. Graph A/B -- see GRAPH_AB.md
No consistent large win; round-2 (same thermal state) G1/G1-nobyp/G1-1cache all ~8.9-9.0 vs G0 8.19
=> graph on ~+9% only; sub-features not separable (noise). Big "win" was thermal artefact.

## 4. FA quantized decode -> TILE kernel switch (a730m-fa-tile-decode build),
interleaved off/on pairs at 16K (same binary, env GGML_SYCL_FA_QUANT_DECODE_TILE):

| pair | off tg | on tg | change |
|---|---:|---:|---:|
| r1 (off cold first) | 10.91 | 9.78 | (cold bias) |
| r2 | 8.87 | 9.67 | +9.0% |
| r3 | 9.27 | 9.59 | +3.5% |
| r4 | 8.33 | 9.27 | +11.3% |
| r5 | 8.37 | 9.14 | +9.2% |

pp roughly unchanged (~160-165). Median 16K tg: off ~8.6-8.9 -> on ~9.3-9.7 => ~ +9%.
A cold-state "on" run gave 12.66 (like off cold 10.56-10.9, so not proof of bonus).
Does not reach the 15 t/s target; a modest, correct win. NOT made default (switch default 0).

## Conclusion / recommendation

1. The top decode bottleneck at 16K-32K is FLASH_ATTN_EXT VEC kernel: no GQA reuse (32 query-head
   workgroups read the same 2 KV heads 16x) and per-element quantized dot; at 16K it is ~53% of
   decode time (61.6 of 116 ms/token).
2. Big practical win: use F16/F16 KV cache (same weights/context). 16K: 13-16 t/s vs 8.6;
   32K: 10.2 vs 4.8; 64K: 4.93 vs 2.8, at +~0.5-1.4GB VRAM (fits 12GB).
3. Code switch GGML_SYCL_FA_QUANT_DECODE_TILE=1 (TILE GQA-optimized path for quantized decode)
   gives ~+9% at 16K for those who must keep quantized KV. Default off in the branch.
4. Graph flag gives no reliable win (~+9% in warm state once). Not default.
5. 64K target (6 t/s) not reached by anything tried: f16 KV gives 4.93; FA AT 64K f16 ...
   64K is likely bandwidth-bound with the remaining gqa-reuse / conversion costs.
