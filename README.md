# dsv41-m5-turbo

High-throughput Metal 4 NAX recipe for running **`DeepSeek-V4.1-Flash-1214` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`: MXFP4 MoE + FP8 dense + 3-stage DSpark drafter + 2x 91.5 GiB Engram tables)** at **up to `235.7 tok/s` single-stream coding**, **`129.7 tok/s` 9-run mixed `decode1214`**, **`284.7 tok/s` wall (`301.7 tok/s` active sum) 4-stream concurrent aggregate**, **`321.7 tok/s` wall (`373.1 tok/s` active sum) 8-stream aggregate**, and **`~12–14 s` cold boot** on a single **Apple M5 Ultra (512 GB unified memory)** with **1M context** and **multimodal vision** enabled.

> **Disclaimer:** Upstream [TensorFold](https://github.com/ashhart/TensorFold) enforces strict *"Zero lossy, everywhere"* 0-ULP bit-identical arithmetic and `drafted == plain` token parity. This repository packages an **unofficial, slightly lossy local speed recipe** alongside the strictly 0-ULP Metal 4 NAX kernel patches submitted upstream ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)).

---

## Measured Single-Stream Throughput (Apple M5 Ultra, 512 GB, 1M Context, `--parallel 4 --vision`)

| Workload | Turbo Recipe (Lossy + 0-ULP) | Upstream 0-ULP (`#12644`) | Details |
| :--- | :---: | :---: | :--- |
| **Executable Python (`TopoSort`, `DP`, `LRU`, `merge_intervals`, `T=0`)** | **`203.3 – 235.7 tok/s`** | — | Verified executable (`14/14` accuracy gate PASS solo & 8-stream) |
| **320-tok Python (`LRU cache + tests`, `T=0`)** | **`171.0 tok/s`** | `83.7 tok/s` (`code_greedy`) | `77.5%` draft acceptance (`245/316`, `4.31 tok/round`) |
| **320-tok TypeScript (`TaskQueue + tests`, `T=0`)** | **`146.2 tok/s`** | — | `70.7%` draft acceptance (`227/321`, `3.47 tok/round`) |
| **Reasoning (`bat & ball`, `T=0`, `effort="high"`)** | **`146.3 tok/s`** | `104.3 tok/s` (`reasoning_greedy`) | Verified exact answer (`5 cents`) |
| **Agentic Go code + plan (`T=1`, `effort="high"`)** | **`139.4 – 148.2 tok/s`** | — | `65.5 – 70.3%` acceptance (`3.33 – 3.55 tok/round`) under sampled high-effort thinking |
| **Prose (`T=0`, 256 tok)** | **`115.4 tok/s`** | `75.6 tok/s` (`prose_greedy`) | **`~3–4 ms` warm cached TTFT** (`--prompt-cache-gib 32`) |
| **Full 9-run `decode1214` mixed suite (`2,944` tok)** | **`129.7 tok/s`** | — | **`22.65 ms/round`** average (`2.94 tok/round`, `64.2%` acceptance) |
| **Cold server boot to `/health` 200 OK** | **`12.1 – 14.2 s`** | `~275 s` (scalar UE5M3) | **`~20x` faster cold boot** via `@Vector(8, f32)` SIMD MXFP4 quantization |

---

## Multi-Stream Concurrent Scaling (`1 -> 2 -> 4 -> 8` Streams)

When single-stream decode saturates unified DRAM bandwidth (`~601 GB/s` sustained at `6` verify rows, `~86%` of M5 Ultra real-world memory bandwidth), batching multiple concurrent drafted streams amortizes the `~1.8 GB` dense weights, `352 MB` LM head, and shared MXFP4 routed experts across up to **`64` rows per round** (with full 7-token DSpark blocks on all 8 lanes):

| Concurrency | Workload | End-to-End Wall Aggregate | Sustained Active Sum | Acceptance | Avg `tok/round/stream` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1 stream** (`--parallel 4`) | Code (`T=0`, 256 tok) | **`167.8 tok/s`** (`168.3` decode) | **`168.3 tok/s`** | `74.4%` | `4.05` |
| **2 streams** (`--parallel 4`) | Code (`T=0`, 2x 256 tok) | **`228.4 tok/s`** | **`230.6 tok/s`** | `81.9%` | `3.89` |
| **4 streams** (`--parallel 4`) | Code (`T=0`, 4x 256 tok) | **`284.7 tok/s`** | **`301.7 tok/s`** | `80.1%` | `3.97` |
| **4 streams** (`--parallel 4`) | Mixed (`T=0` + `T=1`, 4x 256 tok) | **`192.3 tok/s`** | `246.2 tok/s` | `74.0%` | `2.48` |
| **8 streams** (`--parallel 8`) | Code (`T=0`, 8x 256 tok) | **`321.7 tok/s`** | **`371.8 – 373.1 tok/s`** | `77.1 – 78.8%` | `3.74` |
| **8 streams** (`--parallel 8`) | Mixed (`T=0` + `T=1`, 8x 256 tok) | **`246.6 tok/s`** | **`297.3 tok/s`** | `70.3 – 70.8%` | `2.53` |

Calibrated target verification latency across row counts (`TF_DSV41_CALIB=zig`, 4-slot calibration up to 64 rows):
- `1 / 2 / 4 / 6 / 8 / 16 / 17 / 24 / 32 / 48 / 64` rows: **`12.9 / 15.4 / 19.6 / 23.3 / 28.7 / 43.0 / 43.9 / 50.9 / 58.5 / 71.4 / 82.9 ms`** (DSpark pass: **`2.19 ms`**)
- Marginal row slope drops from `~1.9 ms/row` (`2–16` rows) down to **`~0.97 ms/row`** (`17–32` rows) and **`~0.76 ms/row`** (`33–64` rows) thanks to 4-bucket GPU-indirect `xdec` dispatch, 1-weight-pass `r32` NAX (`mxfp4_nax32_r32` + `xdec_up_nax_body_r32` + `xdec_dn_nax_body_r32`), and multi-stream Coalesced Top-P routing.
- **Accuracy gate**: Passes **14/14** hard checks (exact multi-digit & modular math, logic riddles, strict JSON schema, 5 executable Python benchmarks with `assert`s, multi-turn recall, vision PNG) both **solo** and **under concurrent 8-stream load**.

> **Concurrency vs. RAM Tip:** `--parallel 4 --context 1048576 --prompt-cache-gib 32` keeps `~328 GiB` wired with `3–5 GiB` free headroom on 512 GB. For `--parallel 8`, run `PARALLEL=8 PROMPT_CACHE_GIB=16 ./serve.sh` (automatically enables `TF_DSV41_DEPTH_FAIR=1.5` to pull straggler streams in and maximize 8-stream wall-clock aggregate).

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
python3 bench/bench_multistream.py --mode all      # 1/2/4-stream scaling + 14-check accuracy
python3 bench/bench_multistream.py --mode scale8   # requires PARALLEL=8
```

---

## What's Inside

### Part A — Strictly 0-ULP Lossless Optimizations
- **256-Thread Coalesced CSA2 NAX Split-K Merge + Fused `act_quant`** ([#12532](https://github.com/ashhart/TensorFold/pull/12532)): Fuses 0-ULP E4M3 `act_quant` and `[G, R, 4096]` group transpose directly into the 256-thread Split-K attention merge.
- **4-Bucket GPU-Indirect `xdec` Routed MoE Dispatch (`1`, `2..4`, `5..6`, `>=7`) + 1-Pass `r32` NAX**: `route_turbo` partitions active experts into four exact count buckets and writes `MTLDispatchThreadgroupsIndirectArguments` directly into scratch memory so `count==1` runs 2x-unrolled `r1`, `2..4` runs lean `r2`/`r4`, `5..6` runs 1-pass SIMT `r6`, and `>=7` runs Metal 4 NAX (`xdec_up_nax_body_r32` & `xdec_dn_nax_body_r32` read `w1`/`w3`/`w2` **once** for `count = 17..32` rows) with zero wasted empty threadgroups (`0` byte diffs verified across `rows = 1..64`).
- **Single-Pass 32-Row Dense NAX (`tf_dsv41_mxfp4_nax32_r32` & `dual_nax32_r32`)**: Holds two `MT=16` cooperative-tensor accumulators sharing `16 KiB` `wt[8][32*32]` (2 TGs/core) so `17..32`-row batches read dense weights and the `351.6 MB` LM head **once** instead of twice (`0` byte diffs vs `r16` verified in `test-dsv41-turbo-bytes`).
- **64-Row Launch Window + Partial-Group Early Drafting + Metal 4 NAX Markov**: Lifts `launch_rows.max_rows` from `32` to `64` (4-slot `verify[1..64]` calibration) so 8 concurrent streams run full 7-token DSpark blocks and up to 64 verified rows/round; keeps behind-the-verify `early` drafting active across partial groups & EOS subset drains (`-81%` fallback ingests); batches fallback ingests into one CB; routes `asks <= 4` GPU Markov to SLC-resident `33.1 MB` INT8 `w2` and `asks >= 5` to 1-pass BF16 Metal 4 NAX `matmul2d(16, 64, 256)`.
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

## Unified Memory Footprint on 512 GB M5 Ultra (`--parallel 4`)
- **Wired Metal weights + pinned Layer-1 Engram + 1M KV + 32 GiB prompt cache**: `~328 GiB`
- **macOS Unified Buffer Cache (UBC) holding Layer-14 Engram hot pages**: `~120–123 GiB` reclaimable file cache
- **Free headroom enforced by `guard.zsh`**: `3–5+ GiB` free, `0` request refusals or memory-pressure events

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), matching upstream [TensorFold](https://github.com/ashhart/TensorFold).
