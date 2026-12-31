# dsv41-m5-turbo

High-throughput Metal 4 NAX recipe for running **`DeepSeek-V4.1-Flash-1214` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`: MXFP4 MoE + FP8 dense + 3-stage DSpark drafter + 2x 91.5 GiB Engram tables)** at **up to `279.6 tok/s` single-stream coding**, **`189.8 – 194.0 tok/s` 320-tok Python**, **`346.8 – 350.1 tok/s` wall (`373.5 – 377.9 tok/s` active sum) 4-stream concurrent aggregate**, **`424.2 tok/s` wall (`481.8 tok/s` active sum) 8-stream 256-tok aggregate**, **`450.7 – 460.2 tok/s` wall (`515.6 tok/s` active sum) 8-stream 512-tok aggregate**, and **`~12–18 s` cold boot** on a single **Apple M5 Ultra (512 GB unified memory)** with **1M context** and **multimodal vision** enabled.

> **Disclaimer:** Upstream [TensorFold](https://github.com/ashhart/TensorFold) enforces strict *"Zero lossy, everywhere"* 0-ULP bit-identical arithmetic and `drafted == plain` token parity. This repository packages an **unofficial, slightly lossy local speed recipe** alongside the strictly 0-ULP Metal 4 NAX kernel patches submitted upstream ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)).

---

## Measured Single-Stream Throughput (Apple M5 Ultra, 512 GB, 1M Context, `--parallel 8 --vision`)

| Workload | Turbo Recipe (Lossy + 0-ULP) | Upstream 0-ULP (`#12644`) | Details |
| :--- | :---: | :---: | :--- |
| **Executable Python (`merge_intervals`, `DP`, `TopoSort`, `LRU`, `Dijkstra`, `T=0`)** | **`216.4 – 279.6 tok/s`** | — | Verified executable (`14/14` accuracy gate PASS solo & 8-stream) |
| **320-tok Python (`LRU cache + tests`, `T=0`)** | **`185.5 – 194.0 tok/s`** | `83.7 tok/s` (`code_greedy`) | `75.8 – 81.0%` draft acceptance (`4.49 – 4.69 tok/round`) |
| **320-tok TypeScript (`TaskQueue + tests`, `T=0`)** | **`159.3 – 163.3 tok/s`** | — | `65.6 – 71.3%` draft acceptance (`3.80 – 3.99 tok/round`) |
| **Reasoning (`bat & ball`, `T=0`, `effort="high"`)** | **`146.3 – 155.6 tok/s`** | `104.3 tok/s` (`reasoning_greedy`) | Verified exact answer (`5 cents`) |
| **Agentic Go code + plan (`T=1`, `effort="high"`)** | **`141.2 – 153.7 tok/s`** | — | `64.1 – 70.3%` acceptance (`3.22 – 3.45 tok/round`) under sampled high-effort thinking |
| **Prose (`T=0`, 256 tok)** | **`124.6 – 125.4 tok/s`** | `75.6 tok/s` (`prose_greedy`) | **`~3–4 ms` warm cached TTFT** (`--prompt-cache-gib 32`) |
| **Full 9-run `decode1214` mixed suite (`2,944` tok)** | **`127.9 – 133.0 tok/s`** | — | **`21.61 – 21.75 ms/round`** average (`2.89 tok/round`, `63.0%` acceptance) |
| **Cold server boot to `/health` 200 OK** | **`12.1 – 16.0 s`** | `~275 s` (scalar UE5M3) | **`~20x` faster cold boot** via `@Vector(8, f32)` SIMD MXFP4 quantization |

---

## Multi-Stream Concurrent Scaling (`1 -> 2 -> 4 -> 8` Streams)

When single-stream decode saturates unified DRAM bandwidth (`~601 GB/s` sustained at `6` verify rows, `~86%` of M5 Ultra real-world memory bandwidth), batching multiple concurrent drafted streams amortizes the `~1.8 GB` dense weights, `352 MB` LM head, and shared MXFP4 routed experts across up to **`64` rows per round** (with full 7-token DSpark blocks on all 8 lanes):

| Concurrency | Workload | End-to-End Wall Aggregate | Sustained Active Sum | Acceptance | Avg `tok/round/stream` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1 stream** (`--parallel 8`) | Code (`T=0`, 256 tok) | **`174.6 tok/s`** (`175.5` decode) | **`175.5 tok/s`** | `75.4%` | `4.32` |
| **2 streams** (`--parallel 4 / 8`) | Code (`T=0`, 2x 256 tok) | **`230.9 – 244.6 tok/s`** | **`237.6 – 260.3 tok/s`** | `74.1 – 75.3%` | `4.11 – 4.36` |
| **4 streams** (`--parallel 4 / 8`) | Code (`T=0`, 4x 256 tok) | **`340.6 – 350.1 tok/s`** | **`357.9 – 377.9 tok/s`** | `73.2 – 78.3%` | `4.20 – 4.68` |
| **4 streams** (`--parallel 8`) | Mixed (`T=0` + `T=1`, 4x 256 tok) | **`216.1 – 221.6 tok/s`** | **`267.1 tok/s`** | `70.5%` | `2.75` |
| **8 streams** (`--parallel 8`) | Code (`T=0`, 8x 256 tok) | **`392.3 – 424.2 tok/s`** | **`476.9 – 481.8 tok/s`** | `74.6 – 78.2%` | `3.94 – 4.03` |
| **8 streams** (`--parallel 8`) | Code (`T=0`, 8x 512 tok) | **`447.3 – 460.2 tok/s`** | **`511.7 – 515.6 tok/s`** | `76.2 – 81.1%` | `4.32 – 4.34` |
| **8 streams** (`--parallel 8`) | Mixed (`T=0` + `T=1`, 8x 256 tok) | **`281.6 – 294.7 tok/s`** | **`354.9 – 363.2 tok/s`** | `66.8 – 69.0%` | `2.62 – 2.73` |

Calibrated target verification latency across row counts (`TF_DSV41_CALIB=zig`, 4-slot / 8-slot calibration up to 64 rows):
- `1 / 2 / 4 / 6 / 8 / 16 / 17 / 24 / 32 / 48 / 64` rows: **`12.4 / 14.9 – 15.0 / 18.8 – 18.9 / 22.0 – 22.2 / 25.3 – 25.5 / 33.8 – 33.9 / 34.2 / 36.6 – 36.7 / 42.4 – 42.6 / 48.3 – 48.4 / 53.2 – 53.8 ms`** (`draft = 2.16 – 2.20 ms`; **`0.831 ms/row` at batch 64**, down from `82.9 ms` at 64 rows and `51.5 ms` at 32 rows)
- Marginal row slope drops from `~1.5 ms/row` (`2–16` rows) down to **`~0.50 ms/row`** (`17–32` rows) and **`~0.34 ms/row`** (`33–64` rows) thanks to 0-mul shift-only MXFP4 unpack across all dense SIMT (`R = 1..2`), dense NAX, and MoE `xdec` kernels, adaptive CSA2 NAX Split-K (`1..8` invariant, `9..16 -> sp=4`, `17..24 -> sp=2`, `25..32 -> sp=1`) + register-fused 0-ULP `segs_oq` for all `sp == 1` multi-slot launches (`R >= 25` and SWA `R >= 17`, eliminating `s.o` writes, `f.actq`, and 40 barriers), single-pass Metal 4 NAX router `gate_plan_turbo_nax` (`MT = 8/16/24/32/48/64`, `16` experts/TG, `KS = 8`, direct device `tX/tW`) for both the 384-expert target (`R >= 8`) and the 128-expert DSpark drafter (`R >= 4`, with zero pruning via decoupled `TF_DSV41_FAST_GATE`), single-`MT` `8 KiB` (`4 TGs/core`) Metal 4 NAX dense MXFP4 `nax16` (`KS=8`) + `ks4_ns2` (`KS=4 NS=2`, 1 accumulator/SG with zero spills up to `MT = 64` for `wo_a` fused `actq32` at `R >= 9`, wide-`N` `wq_b`/`lm_head` at `R >= 17`, and mid-`N` `wo_b`/`shared_up`/`shared_down` at `R >= 33`) + `ks2_ns4_r64_f32` (`KS=2 NS=4`, `64` cols/TG for `lm_head` at `R >= 49`) + `FP8 NAX16` `main_proj` kernels, tier-split (`r16` / `r32` / `r64`) `8 KiB` (`4 TGs/core`) `KS=4 NS=2` direct-`tX` `xdec_up_nax_direct` (fused SwiGLU + `xdec_actq32` with `acc.store` for `MT <= 16` and 16-row `rb += 16` epilogue for `MT > 16`, lowered to `R >= 8`) & tier-split `xdec_down_nax` (`KS=8` `320` TGs/expert at `R = 5..32`, `KS=4 NS=2` `160` TGs/expert at `R = 33..64`), 2x-unrolled dual `w1+w3` SIMT `xdec_up_multi`, 4-bucket GPU-indirect `xdec` dispatch (`1`, `2`, `3..4`, `>=5`), static-extent Metal 4 NAX slices, and multi-stream Coalesced Top-P routing.
- **Accuracy gate**: Passes **14/14** hard checks (exact multi-digit & modular math, logic riddles, strict JSON schema, 5 executable Python benchmarks with `assert`s, multi-turn recall, vision PNG) both **solo** and **under concurrent 8-stream load**.

> **Concurrency vs. RAM Tip:** Default `./serve.sh` runs `--parallel 8 --context 1048576 --prompt-cache-gib 16` with `TF_DSV41_DEPTH_FAIR=1.5` (`~339 GiB` wired, `~431 GiB` of `470 GiB` budget — zero single-stream penalty, full 8-stream scaling out of the box). For a larger prompt cache at 4 lanes, run `PARALLEL=4 PROMPT_CACHE_GIB=32 ./serve.sh`.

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
- **256-Thread Coalesced CSA2 NAX Adaptive Split-K + Register-Fused `segs_oq` (All `sp == 1`)** ([#12532](https://github.com/ashhart/TensorFold/pull/12532)): Fuses 0-ULP E4M3 `act_quant` and `[G, R, 4096]` group transpose directly into the 256-thread Split-K attention merge (`sp > 1`) AND directly into the 4-lane NAX accumulator store (`tf_dsv41_attn_dec_nax_segs_oq_bf16`, zero TGSM/barriers, `0` byte diffs) for every `sp == 1` multi-slot launch (`R >= 25` and SWA `R >= 17`), keeping `rows = 1..8` invariant (`sp = 4/8` for single-stream `drafted == plain`) and eliminating `s.o` writes, separate `f.actq`, and 40 barriers across `R = 25..64` (`-0.79 ms` cold-DRAM at `R = 32`).
- **Single-Pass Metal 4 NAX Router `gate_plan_turbo_nax` (Target `R >= 8` + DSpark `R >= 4`)**: Replaces the multi-pass scalar BF16 router matmul with direct-device `matmul2d(MT, 16, 32)` (`MT = 8/16/24/32/48/64`, `KS = 8`, `11 KiB` TGSM) feeding the single-dispatch `SYNC` barrier, Coalesced Top-P pruner, and 4-bucket indirect `xdec` planner on both the 384-expert target (`-0.99` to `-4.70 ms` across `R = 16..64`) and the 128-expert DSpark drafter (via decoupled `TF_DSV41_FAST_GATE`, zero pruning on DSpark, `-0.08` to `-0.13 ms` per 3-stage draft pass).
- **0-Mul MXFP4 Unpack + Tier-Split (`r16` / `r32` / `r64`) `8 KiB` (`4 TGs/core`) Metal 4 NAX MoE `xdec_up_nax_direct` (Fused `actq32` + 16-Row Epilogue) & Adaptive `KS=8`/`KS=4 NS=2` `xdec_down_nax` + 4-Bucket GPU-Indirect Dispatch**: Eliminates integer multiplies in MXFP4 nibble unpacking across all dense SIMT (`R = 1..2`), dense NAX, and MoE `xdec` kernels (`-0.26` to `-0.54 ms` at `R = 1..2` on `0` bit diffs); upgrades `xdec_up_nax_direct` (`KS=4 NS=2`, `32` cols/TG, `8 KiB` TGSM, lowered to `R >= 8`) to fuse SwiGLU + `xdec_actq32` directly in-kernel with vectorized `acc.store` for `MT <= 16` and 16-row `rb += 16` epilogue halving barriers and accumulator scans for `MT > 16`; and pairs tier-split `KS=8` `xdec_down_nax` (`320` TGs/expert at `R = 5..32`) with `KS=4 NS=2` `xdec_down_nax` (`160` TGs/expert at `R = 33..64`, halving `act` reads and K-reduction) (`verify[48] = 48.3 ms`, `verify[64] = 53.2 ms`, `0` byte diffs verified across `rows = 1..64`).
- **Single-`MT` Native `matmul2d(MT, 16, 32)` (`MT = 8/16/24/32/48/64`, `4 TGs/core`) Metal 4 NAX Dense MXFP4 (`nax16` + `ks4_ns2` + `ks2_ns4_r64_f32`), `wo_a` Fused `actq32`, & Dual Kernels**: Replaces `2x/4x` `MT = 16` tile loops with single native `matmul2d(MT, 16, 32)` cooperative-tensor accumulators (`8 KiB` TGSM -> `4 TGs/core`, 1 accumulator/SG with zero register spills up to `MT = 64`), dispatching `nax16` (`KS=8`, power-of-2 RoPE mask) for `R = 3..16` and narrow dense projections, `ks4_ns2` (`KS=4 NS=2`) for `wo_a` fused `actq32` (`R >= 9`), wide-`N` `wq_b`/`lm_head` (`R >= 17`), and mid-`N` `wo_b`/`shared_up`/`shared_down` (`R >= 33`), and `ks2_ns4_r64_f32` (`KS=2 NS=4`, `64` cols/TG) for the `129,280`-vocab FP32 `lm_head` at `R >= 49` (`0` byte diffs verified in `test-dsv41-turbo-bytes`).
- **64-Row Launch Window + Partial-Hit Speculative Drafting & Early Chain Rescue + Metal 4 NAX DSpark Attention, Single-`MT` `FP8 NAX16` `main_proj`, & Markov `NAX8`**: Lifts `launch_rows.max_rows` from `32` to `64` (4-slot `verify[1..64]` calibration) so 8 concurrent streams run full 7-token DSpark blocks and up to 64 verified rows/round; rescues already-computed behind-the-verify `early` & `spec` proposals per slot (`Spec.takePartial`, partial `Early.collect`, partial `Pass.begin`/`collect`, plus multi-stream copy-draft/depth-0 chain co-riding), cutting fallback drafter passes by **`-72%`** (`43 -> 12`) and slashing 8-stream round seam p95 by **`-46%`** (`11.18 -> 6.03 ms`); accelerates DSpark `main_proj` (`K=15360, N=5120` FP8) at `R = 17..64` with `0`-ULP single-`MT` `tf_dsv41_fp8_nax16_r{24,32,48,64}_bf16` (`2.9x–4.2x` faster cold-DRAM) and static padded slices at `R = 1..16`; accelerates 3-stage DSpark bidirectional attention with 16-head KV-sharing Metal 4 NAX (`tf_dsv41_attn_dspark_nax_bf16`, `1.7x–3.2x` faster across `1..8` asks); routes `asks <= 2` GPU Markov to SLC-resident `33.1 MB` INT8 `w2` (`-35.7%` at 2 asks), `asks == 3..8` to static `matmul2d(8, 64, 256)` BF16 NAX (`tf_dsv41_markov_z_nax8_*`, `1.96x` faster at 4 asks), and `asks > 8` to `matmul2d(16, 64, 256)` NAX.
- **Interactive QoS Scheduling on macOS**: Sets `QOS_CLASS_USER_INTERACTIVE` on the Metal decode `LaneHost` and Engram reader threads to prevent command-buffer encoding bubbles under background CPU contention.
- **Short-Context (`keys <= 512`) Sparse-Indexer Bypass & Persistent Logprob Pool** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Skips indexer scoring when all keys fit `tf_topk512`'s identity branch and parallelizes host logprob computation.
- **RAM-Pinned Layer-1 Engram + `F_RDAHEAD=0` UBC Harmony** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Cuts NVMe page-ins by **93.8%** under random 8 KB Layer-14 Engram reads.
- **SIMD `@Vector(8, f32)` UE5M3 Weight Packing**: Parallelized across 32 threads at boot, reducing cold server startup from `~275 s` down to **`~14 s`**.

### Part B — Local-Only Lossy Turbo Levers (Enabled by `serve.sh`)
| Environment Variable | Default | Effect |
| :--- | :---: | :--- |
| `TF_DSV41_DENSE_MXFP4` | `ultra` | Repacks FP8 dense attention projections (`kv_a`, `q_a`, `q_b`, `wo_a`, `wo_b`) into `UE5M3` MXFP4 (`0.5 B/weight`), halving dense projection bandwidth and fusing dual GEMV + RoPE + `act_quant`. |
| `TF_DSV41_HEAD_FP8` | `mxfp4` | Repacks the `129,280 x 4,096` target LM head and drafter `ear` head into `UE5M3` MXFP4. |
| `TF_DSV41_EXPERT_TOPP` | `0.52` | **Spine-protected draft + Multi-Stream Coalesced Top-P routing**: keeps `row 0` at `min_k + 1` (`3`) core experts, other rows at `min_k = 2` + `>= 0.52` router mass; for multi-stream batches (`nrows >= 16`), credits already-loaded top-4 Free-Rider experts toward `0.52` before promoting cold rank-2/3 experts from DRAM, then absorbs all remaining free-riders at zero extra DRAM cost. (Set `0.58` for a more conservative threshold, or unset to disable.) |
| `TF_DSV41_DEPTH_JOINT` / `TF_DSV41_DEPTH_FAIR` | `2` / `0.5` (`1.5` at `>=6` lanes) | Work-conserving fairness-weighted multi-stream joint draft allocation with zero-depth skip for low-confidence lanes (`DEPTH_FAIR=1.5` pulls 8-stream stragglers in by 6–16 rounds for `+10 tok/s` wall-clock gain). |
| `TF_DSV41_CODE_ACCEPT` / `TF_DSV41_SAMPLED_CAL` / `TF_DSV41_DRAFT_TEMP_SCALE` | `1` / `1` / `0.72` | Cost-model depth scheduling (`TF_DSV41_DEPTH=cost`), `INT8 markov.w2` drafter head, and calibrated speculative acceptance for code and `T=1` high-effort reasoning. |

To run with **strict 0-ULP lossless arithmetic** on the same binary, unset `TF_DSV41_DENSE_MXFP4`, `TF_DSV41_HEAD_FP8`, `TF_DSV41_EXPERT_TOPP`, `TF_DSV41_CODE_ACCEPT`, `TF_DSV41_SAMPLED_CAL`, and `TF_DSV41_DRAFT_TEMP_SCALE`.

---

## Unified Memory Footprint on 512 GB M5 Ultra (`--parallel 8`, default)
- **Wired Metal weights + pinned Layer-1 Engram + 8x 1M KV slots + 16 GiB prompt cache**: `~339 GiB` (`~431 GiB` of `470 GiB` budget; `~328 GiB` wired with `PARALLEL=4 PROMPT_CACHE_GIB=32`)
- **macOS Unified Buffer Cache (UBC) holding Layer-14 Engram hot pages**: `~110–120 GiB` reclaimable file cache
- **Free headroom enforced by `guard.zsh`**: `3–5+ GiB` free, `0` request refusals or memory-pressure events

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), matching upstream [TensorFold](https://github.com/ashhart/TensorFold).
