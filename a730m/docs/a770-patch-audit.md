# Arc A770 SYCL patch audit (NeusoftYNeoHuai/llama.cpp-arc-a770-sycl)

Audit date: 2026-12-21. Source: https://github.com/NeusoftYNeoHuai/llama.cpp-arc-a770-sycl
(license MIT, README claims: 1,080+ t/s prefill, 44.5 t/s decode, 42.9 t/s MTP on A770 16GB).

## Repository facts

| item | value |
|---|---|
| repo | NeusoftYNeoHuai/llama.cpp-arc-a770-sycl |
| license | MIT (LICENSE in repo root) |
| default branch | main, head 4f8d5fb44f (2026-12-08) |
| claimed upstream base | ggml-org/llama.cpp c0bdc415b (b13046+) |
| base verified | yes: `git apply --stat` against c0bdc415b applies exactly |
| patch size | 10 files under ggml/src/ggml-sycl/, +1192 / -260 |
| unverified claims | all benchmark numbers are author-reported on an A770 16GB (32 Xe cores); not tested here |

## Files changed (patch: patches/arc-a770-sycl-all.patch)

| file | +lines | what it changes |
|---|---:|---|
| ggml-sycl/common.hpp | 52 | structured graph key struct + hash, sycl_graph(key) lookup, `GGML_SYCL_GRAPH_MAX_CACHED` bounded LRU (default 16, 1..64) |
| ggml-sycl/dsv4-hc.cpp | 35 | DSV4_HC_POST operand fusion (pass extra tensors so scale/sigmoid folded) |
| ggml-sycl/dsv4-hc.hpp | 4 | new signature for the fused call |
| ggml-sycl/fused-gemm-esimd.cpp | 180 | IQ2_XS / IQ2_S ESIMD XMX grouped GEMM specialisations |
| ggml-sycl/fused-gemm-esimd.hpp | 2 | declares IQ2_XS/IQ2_S esimd supported |
| ggml-sycl/fusion.cpp | 92 | fusion recognisers: MoE gate+up+GLU fusion, scale/sigmoid/scale/dsv4_hc fusion |
| ggml-sycl/ggml-sycl.cpp | 159 | dispatch to MoE GLU fusion; graph key; oneDNN bypass for graph small-batch; threshold via env; early exit for expert_id<0; DSV4 fused call |
| ggml-sycl/mmvq.cpp | 848 | IQ2 SLM codebook MMVQ (ncols 1..8), MoE IQ2 SLM GLU fused kernel, n_tokens dim in MoE mmvq, empty-slot early exit |
| ggml-sycl/mmvq.hpp | 33 | signatures: n_tokens / token strides; ggml_sycl_mul_mat_vec_q_id_glu_slm |
| ggml-sycl/vecdotq.hpp | 47 | IQ2_XS / IQ2_S branchless sign mask + grid vecdot |

## Optimization inventory (A770 README claim -> applicability to A730M + MiniCPM5 Q4_K_M)

| # | optimization | env switch (added) | default | applies to | A730M relevance |
|---|---|---|---|---|---|
| 1 | IQ2_XS / IQ2_S ESIMD XMX grouped GEMM | (uses existing) | on | IQ2_XS, IQ2_S weights only | none for Q4_K_M; helps Qwen4 IQ2 series |
| 2 | IQ2 SLM codebook + branchless sign mask + multi-col MMVQ | `GGML_SYCL_IQ2_SLM` | 1 | IQ2_XS, IQ2_S | none for Q4_K_M |
| 3 | MoE MUL_MAT_ID(gate)+MUL_MAT_ID(up)+SwiGLU 3-in-1 SLM fusion | `GGML_SYCL_MOE_GLU_FUSE` | 1 | IQ2_XS, IQ2_S only (returns false otherwise) | none for Q4_K_M |
| 4 | `SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST` fusion | (no switch) | on | Qwen4 / DeepSeek-v4 HC4 layers only | none for MiniCPM5 |
| 5 | SYCL multi-graph LRU cache (structural key) | `GGML_SYCL_GRAPH_MAX_CACHED` | 16 | **all models** (only with GGML_SYCL_ENABLE_GRAPH=1) | yes: DSpark draft/verify graphs alternate |
| 6 | small-batch oneDNN bypass when graph enabled (src1_ncols <= 16) | (uses GGML_SYCL_ENABLE_GRAPH) | on | all models when graph on | only relevant when oneDNN does not support SYCL-graph recording (dnnl < 3.12.3) |
| 7 | MMVQ token threshold via env (default 8) | `GGML_SYCL_MMID_MMVQ_MAX_TOKENS` | 8 | all MoE | upstream already has MMVQ_MAX_BATCH_SIZE = 8 (same default) |
| 8 | empty expert slot early exit (`expert_id < 0`) | (no switch) | on | all MoE | yes, generic |
| 9 | `GGML_SYCL_IQ2_GROUPED_VERIFY` | `GGML_SYCL_IQ2_GROUPED_VERIFY` | 0 | IQ2 only | none for Q4_K_M |

## Conflicts with current upstream (master 6a72ead8, 484 commits after the patch base)

`git apply --check` fails on 4 files (fused-gemm-esimd.cpp, ggml-sycl.cpp, mmvq.cpp, mmvq.hpp).
3-way merge attempts (git merge-file with base c0bdc415b, ours master, theirs A770) gives
168 conflict hunks:

| file | conflict hunks |
|---|---:|
| common.hpp | 11 |
| dsv4-hc.cpp | 6 |
| dsv4-hc.hpp | 1 |
| fused-gemm-esimd.cpp | 48 |
| fused-gemm-esimd.hpp | 2 |
| fusion.cpp | 2 |
| ggml-sycl.cpp | 63 |
| mmvq.cpp | 22 |
| mmvq.hpp | 5 |
| vecdotq.hpp | 8 |

Conclusion: a blanket re-apply is not possible. Upstream has already absorbed several of the
ideas (e.g. MoE mmvq per-token strides are in master, MMVQ_MAX_BATCH_SIZE = 8 default).
The port is done as small, independently switchable commits on the a730m-stable branch; see
`a730m/docs/port-log.md` for the per-commit record.

## A770-hardcoded assumptions found

- No explicit "32 Xe core" constant in the patch.
- `GGML_SYCL_GRAPH_MAX_CACHED` default 16 (A770 has 16 MB L2); a value driven by the
  single constant; can be changed at runtime via env.
- `GGML_SYCL_MMID_MMVQ_MAX_TOKENS` default 8 was tuned on 256-expert MoE (A770 result);
  on A730M/24-core this needs re-measurement (do not assume transfer).
- `GGML_SYCL_IQ2_GROUPED_VERIFY` default 0 = A770's choice (16 MB L2); comment says small-L2
  iGPU devices may enable 1.
- The SLM codebook sizes (4 KB IQ2_XS / 8 KB IQ2_S) and work-group size 512 (IQ2_XS) /
  1024 (IQ2_S) are tuned to A770's SLM (64KB per workgroup?). Not re-measured for A730M.
- GRID_N etc. are template constants per type; not device-queried.
