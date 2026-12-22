# Graph A/B at 16K on the same a730m-stable binary (run 50780599559 artifact), interleaved

Design: 4 variants, 2 rounds, order fixed in the script (G0, G1, G1-nobyp, G1-1cache) per round.
llama-bench `-p 512 -n 128 -d 16384 -r 1`; env per variant:
- G0        GGML_SYCL_ENABLE_GRAPH=0
- G1        GGML_SYCL_ENABLE_GRAPH=1
- G1-nobyp  GGML_SYCL_ENABLE_GRAPH=1, GGML_SYCL_GRAPH_ONEDNN_MAX_COLS=0   (multi-graph key/LRU only)
- G1-1cache GGML_SYCL_ENABLE_GRAPH=1, GGML_SYCL_GRAPH_MAX_CACHED=1        (bypass only, single graph slot)

raw: results/phase2/graph-ab/d16384-<variant>-r<round>.json

| variant | r1 pp | r1 tg | r2 pp | r2 tg |
|---|---:|---:|---:|---:|
| G0        | 205.7 | 10.56 | 157.4 | 8.19 |
| G1        | 164.2 | 9.26  | 158.4 | 8.95 |
| G1-nobyp  | 160.9 | 9.18  | 157.6 | 9.04 |
| G1-1cache | 159.3 | 9.14  | 157.0 | 8.93 |

Observation: round 1 G0 is much faster than everything else (pp 205.7, tg 10.56). After that
run the machine stays in a slower state for all following measurements (thermal/clock state).
This dwarfs the graph effect. In round 2 (all in the same slow state):
G0 8.19, G1 8.95 (+9%), G1-nobyp 9.04 (+10%), G1-1cache 8.93 (+9%).

=> Graph on is ~+9% tg in the "slow" thermal state; the two sub-features are not separable
with this noise level (both ~same as full). The prefill at slow state ~equal (157-158).
(An earlier single ad-hoc G1 run right after idle gave 11.96 tg / 206.6 pp, but the
interleaved G0-r1 in the same session also gave 10.56 - so that was thermal state, not graph.)

Not enough to justify enabling graph by default (experimental branch made it default).
