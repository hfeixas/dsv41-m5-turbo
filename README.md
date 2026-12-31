# dsv41-m5-turbo

High-throughput Metal 4 NAX recipe for running **`DeepSeek-V4.1-Flash-1214` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`: MXFP4 MoE + FP8 dense + 3-stage DSpark drafter + 2x 91.5 GiB Engram tables)** at **up to `284.2 tok/s` single-stream coding**, **`189.8 – 194.0 tok/s` 320-tok Python**, **`358.0 tok/s` wall (`383.1 tok/s` active sum) 4-stream concurrent aggregate**, **`476.8 tok/s` wall (`510.2 tok/s` active sum) 8-stream 512-tok aggregate**, **`607.1 – 639.9 tok/s` wall (`680.0 – 701.9 tok/s` active sum) 16-stream 512-tok aggregate**, **`410.9 tok/s` wall (`499.5 tok/s` active sum) 16-stream mixed aggregate**, and **`~12–18 s` cold boot** on a single **Apple M5 Ultra (512 GB unified memory)** with **512K–1M context** and **multimodal vision** enabled.

> **Disclaimer:** Upstream [TensorFold](https://github.com/ashhart/TensorFold) enforces strict *"Zero lossy, everywhere"* 0-ULP bit-identical arithmetic and `drafted == plain` token parity. This repository packages an **unofficial, slightly lossy local speed recipe** alongside the strictly 0-ULP Metal 4 NAX kernel patches submitted upstream ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)).

---

## Measured Single-Stream Throughput (Apple M5 Ultra, 512 GB, 1M Context, `--parallel 8 --vision`)

| Workload | Turbo Recipe (Lossy + 0-ULP) | Upstream 0-ULP (`#12644`) | Details |
| :--- | :---: | :---: | :--- |
| **Executable Python (`merge_intervals`, `DP`, `TopoSort`, `LRU`, `Dijkstra`, `T=0`)** | **`232.8 – 284.2 tok/s`** | — | Verified executable (`14/14` accuracy gate PASS solo & concurrent) |
| **320-tok Python (`LRU cache + tests`, `T=0`)** | **`185.5 – 194.0 tok/s`** | `83.7 tok/s` (`code_greedy`) | `75.8 – 81.0%` draft acceptance (`4.49 – 4.69 tok/round`) |
| **320-tok TypeScript (`TaskQueue + tests`, `T=0`)** | **`159.3 – 163.3 tok/s`** | — | `65.6 – 71.3%` draft acceptance (`3.80 – 3.99 tok/round`) |
| **Reasoning (`bat & ball`, `T=0`, `effort="high"`)** | **`146.3 – 155.6 tok/s`** | `104.3 tok/s` (`reasoning_greedy`) | Verified exact answer (`5 cents`) |
| **Agentic Go code + plan (`T=1`, `effort="high"`)** | **`141.2 – 153.7 tok/s`** | — | `64.1 – 70.3%` acceptance (`3.22 – 3.45 tok/round`) under sampled high-effort thinking |
| **Prose (`T=0`, 256 tok)** | **`124.6 – 125.4 tok/s`** | `75.6 tok/s` (`prose_greedy`) | **`~3–4 ms` warm cached TTFT** (`--prompt-cache-gib 32`) |
| **Full 9-run `decode1214` mixed suite (`2,944` tok)** | **`127.9 – 133.0 tok/s`** | — | **`21.61 – 21.75 ms/round`** average (`2.89 tok/round`, `63.0%` acceptance) |
| **Cold server boot to `/health` 200 OK** | **`12.1 – 16.0 s`** | `~275 s` (scalar UE5M3) | **`~20x` faster cold boot** via `@Vector(8, f32)` SIMD MXFP4 quantization |

---

## Multi-Stream Concurrent Scaling (`1 -> 2 -> 4 -> 8 -> 16` Streams)

When single-stream decode saturates unified DRAM bandwidth (`~601 GB/s` sustained at `6` verify rows, `~86%` of M5 Ultra real-world memory bandwidth), batching multiple concurrent drafted streams amortizes the `~1.8 GB` dense weights, `352 MB` LM head, and shared MXFP4 routed experts across up to **`128` rows per round** (full 7-token DSpark blocks on 8 lanes, or full 5-token DSpark blocks across all 16 lanes in a single launch):

| Concurrency | Workload | End-to-End Wall Aggregate | Sustained Active Sum | Acceptance / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **1 stream** (`--parallel 8 / 16`) | Code (`T=0`, 256 tok) | **`169.2 – 174.6 tok/s`** | **`170.4 – 175.5 tok/s`** | `~75%` acc (`~4.3 tok/round`) |
| **2 streams** (`--parallel 4 / 8`) | Code (`T=0`, 2x 256 tok) | **`230.9 – 244.6 tok/s`** | **`237.6 – 260.3 tok/s`** | `74.1 – 75.3%` acc (`4.11 – 4.36 t/r`) |
| **4 streams** (`--parallel 16`) | Code (`T=0`, 4x 256 tok) | **`358.0 tok/s`** | **`383.1 tok/s`** | `128`-row cap + compact router TGSM |
| **4 streams** (`--parallel 8`) | Mixed (`T=0` + `T=1`, 4x 256 tok) | **`216.1 – 233.8 tok/s`** | **`267.1 – 284.0 tok/s`** | `62.6 – 70.5%` acc (`2.75 – 2.77 t/r`) |
| **8 streams** (`--parallel 16`) | Code (`T=0`, 8x 512 tok) | **`476.8 tok/s`** | **`510.2 tok/s`** | `8.57 s` wall (`+17.3%` wall over unbatched Engram + greedy coalescing) |
| **8 streams** (`--parallel 8`) | Code (`T=0`, 8x 512 tok) | **`447.3 – 471.8 tok/s`** | **`507.1 – 515.6 tok/s`** | `76.1 – 81.1%` acc (`4.23 – 4.40 t/r`) |
| **8 streams** (`--parallel 8`) | Mixed (`T=0` + `T=1`, 8x 256 tok) | **`288.2 – 305.6 tok/s`** | **`354.9 – 371.4 tok/s`** | `65.6 – 69.0%` acc (`2.61 – 2.73 t/r`) |
| **16 streams** (`--parallel 16 --context 524288`) | Code (`T=0`, 16x 256 tok) | **`564.3 tok/s`** | **`632.9 tok/s`** | `7.23 s` wall (`+10.8%` over 64-row cap) |
| **16 streams** (`--parallel 16 --context 524288`) | Code (`T=0`, 16x 512 tok) | **`607.1 – 639.9 tok/s`** | **`680.0 – 701.9 tok/s`** | `12.78 s` wall (`81.0%` acc, `4.15 t/r/stream`, peak lane `53.6 tok/s`; `98/98` gate PASS) |
| **16 streams** (`--parallel 16 --context 524288`) | Mixed (`T=0` + `T=1`, 16x 256 tok) | **`410.9 tok/s`** | **`499.5 tok/s`** | `9.93 s` wall (`66.3%` acc, `2.54 t/r/stream`) |

Calibrated target verification latency across row counts (`TF_DSV41_CALIB=zig`, 8-slot auto-calibration up to `128` rows in `~2.1 s`):
- `1 / 2 / 4 / 6 / 8 / 16 / 17 / 24 / 32 / 48 / 64 / 96 / 128` rows: **`12.6 / 15.0 / 19.1 / 22.2 / 25.5 / 34.5 / 34.6 / 35.4 / 41.9 / 46.5 / 51.7 / 64.8 / 76.2 ms`** (`draft = 2.19 ms`; **`0.595 ms/row` at batch 128**, `0.675 ms/row` at batch 96, `0.808 ms/row` at batch 64)
- Marginal row slope drops from `~1.5 ms/row` (`2–16` rows) down to **`~0.49 ms/row`** (`17–32` rows), **`~0.31 ms/row`** (`33–64` rows), and **`~0.36 ms/row`** (`64–128` rows) thanks to the `128`-row launch window (`launch_rows.max_rows = 128`), batched multi-piece Engram `fillRows` / `prefetchRows` (eliminating `16x` serial reader barriers for a `-99.9%` GPU idle `gap` drop from `6.32 ms` to `0.004 ms`), per-CB `segs.declareRange` Metal resource scoping, bounded `window_cut.fitCopies` copy-draft bursts, compact/unioned `6.9 KiB` (`4 TGs/core`) single-pass `MT = 8/16/24/32/48/64/80/96` 2D-tiled `route_turbo_nax` router TGSM (`ushort` expert IDs + shared `tg_buf`), single-pass `MT = 8/16/24/32/48/64/80/96` dense MXFP4 (`nax16` / `ks4_ns2` / `dual_nax16` / `ks2_ns4_f32`) and DSpark FP8 (`fp8_nax16_wide`) NAX kernels (with `97..128` tiling cleanly on `2 x MT = 64` to avoid M5 register spilling), 0-mul shift-only MXFP4 unpack across all dense SIMT (`R = 1..2`), dense NAX, and MoE `xdec` kernels, peeled 1-ahead SW-pipelined `xdec` SIMT (`b1`/`b2`/`b34`), pre-stage weight prefetch in `KS=4` NAX `xdec_up_nax_direct` and `xdec_down_nax`, zero-spill scalar-register `10 KiB` `bfloat4` `combpost_prenorm_turbo`, adaptive CSA2 NAX Split-K + register-fused 0-ULP `segs_oq` for all `sp == 1` multi-slot launches, 4-bucket GPU-indirect `xdec` dispatch, and Top-2-locked Parallel Greedy Set-Cover Coalesced Top-P routing.
- **Accuracy gate**: Passes **`98/98`** hard checks (**`14/14` cold solo**, **`14/14` 8-stream concurrent**, and **`5 x 14/14 = 70/70` consecutive full 16-stream simultaneous trials** — covering exact 6- and 7-digit mental math, modular math, logic riddles, strict JSON schema, 5 executable Python benchmarks with `assert`s, multi-turn recall, and vision PNG; `0` refusals, `0` failures).

> **Concurrency vs. RAM Tip:** Default `./serve.sh` runs `--parallel 8 --context 1048576 --prompt-cache-gib 16` with `TF_DSV41_DEPTH_FAIR=1.5` (`~339 GiB` wired, `~431 GiB` of `470 GiB` budget — zero single-stream penalty, full 8-stream 1M scaling out of the box). For **16 concurrent streams** within the same `~339 GiB` wired KV budget, run `PARALLEL=16 CONTEXT=524288 ./serve.sh` (halving per-lane context to 512K unlocks **`~640 tok/s` wall / `~702 tok/s` active** aggregate on 16-stream code and **`~411 tok/s` wall / `~500 tok/s` active** on 16-stream mixed). For a larger prompt cache at 4 lanes, run `PARALLEL=4 PROMPT_CACHE_GIB=32 ./serve.sh`.

---

## Quick Start

### Prerequisites
- Apple M5 Ultra Mac Studio with **512 GB** unified memory (macOS 26+ / Metal 4 NAX)
- **Zig `0.17.0`** on `PATH` (or pass `ZIG=/path/to/zig`)
- Local **`DeepSeek-V4.1-Flash-1214`** checkpoint directory (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, with packed Engram shards)

### 1. Build
```bash
./build.sh
```
Clones TensorFold at pinned commit `3e4dc8924b6f2fba1441d9470ada1fa350e1b80e`, applies `patches/dsv41-m5-200toks.patch`, and builds `./bin/tensorfold-dsv41` and `./bin/tf-dsv41-token-map` (`-Doptimize=ReleaseFast`).

### 2. Serve
```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 ./serve.sh
```
Automatically generates `.build/dsv41-assets/engram-token-map.bin` on first start if missing, launches the macOS VM compressor watchdog (`guard.zsh`), and serves an OpenAI-compatible endpoint on `http://127.0.0.1:8300/v1`.

### 3. Benchmark & Verify
```bash
python3 bench/verify_server.py
python3 bench/bench_decode.py --out decode.jsonl
python3 bench/bench_multistream.py --mode all8     # 1/2/4/8-stream scaling + 14-check accuracy
python3 bench/bench_multistream.py --mode scale8   # 1/2/4/8-stream throughput only
```

---

## What's Inside

### Part A — Strictly 0-ULP Lossless Optimizations
- **256-Thread Coalesced CSA2 NAX Adaptive Split-K + Register-Fused `segs_oq` (All `sp == 1`)** ([#12532](https://github.com/ashhart/TensorFold/pull/12532)): Fuses 0-ULP E4M3 `act_quant` and `[G, R, 4096]` group transpose directly into the 256-thread Split-K attention merge (`sp > 1`) AND directly into the 4-lane NAX accumulator store (`tf_dsv41_attn_dec_nax_segs_oq_bf16`, zero TGSM/barriers, `0` byte diffs) for every `sp == 1` multi-slot launch (`R >= 25` and SWA `R >= 17`), keeping `rows = 1..8` invariant (`sp = 4/8` for single-stream `drafted == plain`), stepping compressed-KV splits down at `R = 13..24 -> sp = 2` to halve `parts` DRAM traffic, and eliminating `s.o` writes, separate `f.actq`, and 40 barriers across `R = 25..64` (`-0.79 ms` cold-DRAM at `R = 32`).
- **Batched Multi-Piece Engram (`fillRows` & `prefetchRows`) + RAM-Pinned Layer-1 Engram + `F_RDAHEAD=0` UBC Harmony**: Concatenates all concurrent streams' hashed Engram indices onto a zero-malloc stack buffer and issues a single batched `s.vtable.rows` / `s.vtable.issue` per layer (eliminating `16x` serial `pausePrefetch` / `drainUrgent` / `resumePrefetch` host barriers on 16-stream rounds, cutting `prepare` `8.5x` from `1.56 -> 0.18 ms`, `encode` from `18.3 -> 5.7 ms`, and GPU idle `gap` by **`-99.9%`** from `6.32 ms` mean / `22.44 ms` p95 down to `0.004 ms` mean / `0.015 ms` p95), layered on top of RAM-pinned Layer-1 Engram and `F_RDAHEAD=0` ([#12644](https://github.com/ashhart/TensorFold/pull/12644)).
- **Compact `6.9 KiB` (`4 TGs/core`) Single-Pass Metal 4 NAX Router `gate_plan_turbo_nax` (`MT = 8..96`, Up to `128` Rows, Target `R >= 8` + DSpark `R >= 4`)**: Replaces the multi-pass scalar BF16 router matmul with 2D `tg.y`-tiled direct-device `matmul2d(MT, 16, 32)` (`MT = 8/16/24/32/48/64/80/96`, tiling `97..128` via `2 x MT=64`, `KS = 8`) feeding the single-dispatch `SYNC` barrier, Coalesced Top-P pruner, and 4-bucket indirect `xdec` planner on both the 384-expert target (`-0.99` to `-4.70 ms` across `R = 16..64`, eliminating `2x` router weight reads at `65..96` rows) and the 128-expert DSpark drafter; compacting `Dsv41PlanTgTurbo.ids` from `uint` to `ushort` and aliasing the `4 KiB` reduction buffer onto the plan TGSM lifts occupancy from `2` to **`4 TGs/core`** (`6.94 KiB` for `E=384`, `4.00 KiB` for `E=128`) across all row counts `1..128` (`0` byte diffs verified at `72/80/96/128` rows).
- **0-Mul MXFP4 Unpack + Peeled SW-Pipelined `xdec` SIMT (`b1`/`b2`/`b34`) + Pre-Stage `KS=4` NAX MoE `xdec_up_nax_direct` & `xdec_down_nax` + Zero-Spill `10 KiB` `combpost_prenorm_turbo`**: Eliminates integer multiplies in MXFP4 nibble unpacking across all dense SIMT (`R = 1..2`), dense NAX, and MoE `xdec` kernels; upgrades `xdec_up_multi` and `xdec_down_multi` (`RP <= 4`) to peeled 1-ahead SW-pipelined weight prefetching with a combined `xdec_scaled_fma_dual` fast path (100% 0-ULP across all E8M0 scales `0..255`) paired with dedicated lean indirect bucket entry points (`b1`/`b2`/`b34`, eliminating outer loops and dead RP branches for `-0.22` to `-0.74 ms` cold-DRAM); issues pre-stage weight prefetches before `xdec_stage16` in `KS=4` NAX `xdec_up_nax_direct` (`8 KiB` `4 TGs/core`, fused SwiGLU + `xdec_actq32`, `acc.store` for `MT <= 16`, 16-row epilogue for `MT > 16`) and `KS=4 NS=2` `xdec_down_nax` (`R = 33..128`); and eliminates AGX stack spills in `combpost_prenorm_turbo` and `combpost_turbo` via scalar `q0..q7` `switch` accumulation + `10 KiB` `bfloat4 hs[1280]` (`2 TGs/core`) (`0` byte diffs verified across `rows = 1..128`).
- **Single-`MT` Native `matmul2d(MT, 16, 32)` (`MT = 8/16/24/32/48/64/80/96`, `4 TGs/core`) Metal 4 NAX Dense MXFP4 (`nax16` + `ks4_ns2` + `ks2_ns4_f32`), `wo_a` Fused `actq32`, & Dual Kernels**: Replaces multi-pass `MT = 16` tile loops with single native `matmul2d(MT, 16, 32)` cooperative-tensor accumulators (`8 KiB` TGSM -> `4 TGs/core`, 1 accumulator/SG with zero register spills up to `MT = 96`, while `97..128` tiles cleanly on `2 x MT = 64` to avoid M5 register spilling), dispatching `nax16` (`KS=8`, power-of-2 RoPE mask) for `R = 3..16` and narrow dense projections, `ks4_ns2` (`KS=4 NS=2`) for `wo_a` fused `actq32` (`R >= 9`), wide-`N` `wq_b`/`lm_head` (`R >= 17`), and mid-`N` `wo_b`/`shared_up`/`shared_down` (`R >= 33`), and `ks2_ns4_f32` (`KS=2 NS=4`, `64` cols/TG, `MT = 64/80/96`) for the `129,280`-vocab FP32 `lm_head` at `R >= 49` (`-3.6` to `-4.0 ms` at `96` rows, `0` byte diffs verified in `test-dsv41-turbo-bytes`).
- **128-Row Launch Window + Per-CB Resource Scoping + Bounded Copy-Draft Bursts + Partial-Hit Speculative Drafting & NAX DSpark/Markov**: Lifts `launch_rows.max_rows` from `64` to `128` (`u128` `non_bos_guard`, `128`-row `early_filtered`, 8-slot `1..128` Zig auto-calibration with automatic stale-cache invalidation on upgrade) so 16 concurrent streams run full `B = 5` DSpark blocks (`80` rows) and verify up to `128` rows in one launch; narrows Metal `useResource` declarations per command buffer via `segs.declareRange` and caps `.copy` draft bursts to `batch_rows` via `window_cut.fitCopies` so one lane never starves `15` peers; rescues already-computed behind-the-verify `early` & `spec` proposals per slot (`Spec.takePartial`, partial `Early.collect`, partial `Pass.begin`/`collect`, plus multi-stream copy-draft/depth-0 chain co-riding), cutting fallback drafter passes by **`-72%`** (`43 -> 12`); accelerates DSpark `main_proj` (`K=15360, N=5120` FP8) at `R = 17..96` with `0`-ULP single-`MT` `tf_dsv41_fp8_nax16_r{24,32,48,64,80,96}_bf16` (`2 x MT = 64` for `97..128`) and static padded slices at `R = 1..16`; accelerates 3-stage DSpark bidirectional attention with 16-head KV-sharing Metal 4 NAX (`tf_dsv41_attn_dspark_nax_bf16`, `1.7x–3.2x` faster across `1..8` asks); routes `asks <= 2` GPU Markov to SLC-resident `33.1 MB` INT8 `w2` (`-35.7%` at 2 asks), `asks == 3..8` to static `matmul2d(8, 64, 256)` BF16 NAX (`tf_dsv41_markov_z_nax8_*`, `1.96x` faster at 4 asks), and `asks > 8` to `matmul2d(16, 64, 256)` NAX.
- **Interactive QoS Scheduling on macOS**: Sets `QOS_CLASS_USER_INTERACTIVE` on the Metal decode `LaneHost` and Engram reader threads to prevent command-buffer encoding bubbles under background CPU contention.
- **Short-Context (`keys <= 512`) Sparse-Indexer Bypass & Persistent Logprob Pool** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Skips indexer scoring when all keys fit `tf_topk512`'s identity branch and parallelizes host logprob computation.
- **SIMD `@Vector(8, f32)` UE5M3 Weight Packing**: Parallelized across 32 threads at boot, reducing cold server startup from `~275 s` down to **`~14 s`**.

### Part B — Local-Only Lossy Turbo Levers (Enabled by `serve.sh`)
| Environment Variable | Default | Effect |
| :--- | :---: | :--- |
| `TF_DSV41_DENSE_MXFP4` | `ultra` | Repacks FP8 dense attention projections (`kv_a`, `q_a`, `q_b`, `wo_a`, `wo_b`) into `UE5M3` MXFP4 (`0.5 B/weight`), halving dense projection bandwidth and fusing dual GEMV + RoPE + `act_quant`. |
| `TF_DSV41_HEAD_FP8` | `mxfp4` | Repacks the `129,280 x 4,096` target LM head and drafter `ear` head into `UE5M3` MXFP4. |
| `TF_DSV41_EXPERT_TOPP` | `0.52` | **Spine-protected draft + Top-2-Locked Parallel Greedy Set-Cover Coalesced Top-P**: for `nrows < 16`, keeps `row 0` at `min_k + 1` (`3`) and other rows at `min_k = 2` + `>= 0.52` mass; for `16 <= nrows < 24`, credits hot top-4 free-riders first; for `nrows >= 24` (8–16 streams), locks top-2 (`rnk < 2`) across all 40 target layers (33% leaner than `min_k = 3` on spine layers while preserving 100% 7-digit mental math), runs exact `f²`-weighted Parallel Greedy Set-Cover across top-4 (`0.60` spine / `0.50` middle, plus `0.56` DSpark coalescing at `nrows >= 48`), and absorbs all remaining top-6 free-riders at zero extra DRAM cost. (Set `0.58` for a more conservative threshold, or unset to disable.) |
| `TF_DSV41_DEPTH_JOINT` / `TF_DSV41_DEPTH_FAIR` | `2` / `0.5` (`1.5` at `>=6` lanes) | Work-conserving fairness-weighted multi-stream joint draft allocation with zero-depth skip for low-confidence lanes (`DEPTH_FAIR=1.5` pulls 8-stream stragglers in by 6–16 rounds for `+10 tok/s` wall-clock gain). |
| `TF_DSV41_CODE_ACCEPT` / `TF_DSV41_SAMPLED_CAL` / `TF_DSV41_DRAFT_TEMP_SCALE` | `1` / `1` / `0.72` | Cost-model depth scheduling (`TF_DSV41_DEPTH=cost`), `INT8 markov.w2` drafter head, and calibrated speculative acceptance for code and `T=1` high-effort reasoning. |

To run with **strict 0-ULP lossless arithmetic** on the same binary, unset `TF_DSV41_DENSE_MXFP4`, `TF_DSV41_HEAD_FP8`, `TF_DSV41_EXPERT_TOPP`, `TF_DSV41_CODE_ACCEPT`, `TF_DSV41_SAMPLED_CAL`, and `TF_DSV41_DRAFT_TEMP_SCALE`.

---

## Unified Memory Footprint on 512 GB M5 Ultra (`--parallel 8` 1M or `--parallel 16` 512K)
- **Wired Metal weights + pinned Layer-1 Engram + KV slots (`8x 1M` or `16x 512K`) + 16 GiB prompt cache**: `~339 GiB` (`~431 GiB` of `470 GiB` budget; `~328 GiB` wired with `PARALLEL=4 PROMPT_CACHE_GIB=32`)
- **macOS Unified Buffer Cache (UBC) holding Layer-14 Engram hot pages**: `~110–120 GiB` reclaimable file cache
- **Free headroom enforced by `guard.zsh`**: `3–5+ GiB` free, `0` request refusals or memory-pressure events

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), matching upstream [TensorFold](https://github.com/ashhart/TensorFold).
