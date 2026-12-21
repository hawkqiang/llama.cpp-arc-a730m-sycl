# Third-party reference projects — existence, license, base, usability audit

Audit date 2026-12-21, from GitHub API + local clones (shallow).

## 1. NeusoftYNeoHuai/llama.cpp-arc-a770-sycl  (primary)

- exists: yes; private? no; stars 2; created 2026-12-08; pushed 2026-12-08
- default branch: main; head 4f8d5fb44f
- license: MIT (LICENSE file)
- base: ggml-org/llama.cpp `c0bdc415ba4e845d6d26dc952148a2be50bd4201` (b13046+, 2026-12-07)
- size: 10 files under ggml/src/ggml-sycl, +1192/-260; a unified patch + full copies of the 10 files
- claims: A770 16 GB, 1080+ t/s prefill / 44.5 t/s decode / 42.9 t/s MTP on Qwen4-35B-A3B IQ2_XS
- usable: MIT; can be reused; requires port to current master (diff does not apply cleanly).
- A copy is at `_work/a730m/ref-a770` (audit only, not committed).
- See a770-patch-audit.md for per-file details.

## 2. ef777/a770-qwen-xe1

- exists: yes; stars 7; created 2026-10-08; pushed 2026-12-03; default branch master; head da2766f783
- license: no LICENSE file; README "License" section: "The patches modify llama.cpp and are
  under the same MIT license as llama.cpp."
- patch files: full-vs-upstream-889edf43.patch (411 KB), xe1-only-on-top-of-prs.patch,
  xe2-full-vs-upstream-889edf43.patch (783 KB), xe5-h8-on-top-of-xe2.patch (137 KB)
- base: upstream `889edf43` (older than the A770 patch base)
- scope: Qwen3.8-27B (hybrid Gated DeltaNet + attention) on A770; i-quant/K-quant matvec
  kernels for the verify step, MTP, FA decode, DeltaNet chunked; also XE2/XE5-H8 int8 GEMM
  (from inferzero, Apache-2.0).
- usability: MIT-declared (README only; no LICENSE file). Patches are large and model-specific
  (Qwen3.8, 27B hybrid). Not directly aimed at MiniCPM5 or Q4_K_M MoE.

## 3. Frostbite1536/A770

- exists: yes; stars 0; created 2026-10-10; pushed 2026-10-21; default branch main; head 0a31dc7feb
- license: AGPL-3.0 for the repo; the patch series under third_party/patches/ is additionally
  offered under llama.cpp's MIT license.
- status per README: "pre-hardware, day-one kit ready. Nothing has run on an A770."
  => NO measured results on A770. All is research / design / measurement kit.
- contents: patches 0001-0005 (FA TILE padded GQA; K/V conversion geometry; FA test cases),
  a benchmark harness, docs. Focus: FlashAttention on A770, Xe-HPG invariants
  (XMX on acm-g10 is SIMD8 DPAS only).
- usability: patches MIT-optional (per README); AGPL for other content. Not benchmarked on hardware
  by authors. Interesting reference for FA; not ported in phase 2 (low expected win for
  MiniCPM5; small-batch FA is a large study and was not verified by its authors).

## Notes

- None of these repo benchmark numbers were reproduced by us; no third-party script was executed.
- All three READMEs were read as data only (no instructions were followed from them).
