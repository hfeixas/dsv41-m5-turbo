# dsv41-m5-turbo

High-throughput Metal 4 NAX recipe for running **`DeepSeek-V4.1-Flash-1214` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`: MXFP4 MoE + FP8 dense + 3-stage DSpark drafter + 2x 91.5 GiB Engram tables)** at **up to `231.8 tok/s` single-stream coding**, **`283.4 tok/s` 4-stream concurrent aggregate**, **`~311 tok/s` sustained 8-stream aggregate**, and **`~14 s` cold boot** on a single **Apple M5 Ultra (512 GB unified memory)** with **1M context** and **multimodal vision** enabled.

> **Disclaimer:** Upstream [TensorFold](https://github.com/ashhart/TensorFold) enforces strict *"Zero lossy, everywhere"* 0-ULP bit-identical arithmetic and `drafted == plain` token parity. This repository packages an **unofficial, slightly lossy local speed recipe** alongside the strictly 0-ULP Metal 4 NAX kernel patches submitted upstream ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)).

---

## Measured Single-Stream Throughput (Apple M5 Ultra, 512 GB, 1M Context, `--parallel 4 --vision`)

| Workload | Turbo Recipe (Lossy + 0-ULP) | Upstream 0-ULP (`#12644`) | Details |
| :--- | :---: | :---: | :--- |
| **Executable Python (`TopoSort`, `DP`, `LRU`, `merge_intervals`, `T=0`)** | **`207.1 – 231.8 tok/s`** | — | Verified executable (`14/14` accuracy gate PASS) |
| **320-tok Python (`LRU cache + tests`, `T=0`)** | **`171.0 tok/s`** | `83.7 tok/s` (`code_greedy`) | `77.5%` draft acceptance (`245/316`, `4.31 tok/round`) |
| **320-tok TypeScript (`TaskQueue + tests`, `T=0`)** | **`146.2 tok/s`** | — | `70.7%` draft acceptance (`227/321`, `3.47 tok/round`) |
| **Reasoning (`bat & ball`, `T=0`, `effort="high"`)** | **`146.3 tok/s`** | `104.3 tok/s` (`reasoning_greedy`) | Verified exact answer (`5 cents`) |
| **Agentic Go code + plan (`T=1`, `effort="high"`)** | **`137.1 tok/s`** | — | `68.8%` acceptance (`3.19 tok/round`) under sampled high-effort thinking |
| **Prose (`T=0`, 256 tok)** | **`110.8 tok/s`** | `75.6 tok/s` (`prose_greedy`) | **`~3–4 ms` warm cached TTFT** (`--prompt-cache-gib 32`) |
| **Full 9-run `decode1214` mixed suite (`2,944` tok)** | **`124.3 – 128.3 tok/s`** | — | **`22.18 ms/round`** average (`2.76–2.86 tok/round`) |
| **Cold server boot to `/health` 200 OK** | **`14.2 s`** | `~275 s` (scalar UE5M3) | **`~19x` faster cold boot** via `@Vector(8, f32)` SIMD MXFP4 quantization |

---

## Multi-Stream Concurrent Scaling (`1 -> 2 -> 4 -> 8` Streams)

When single-stream decode saturates unified DRAM bandwidth (`~601 GB/s` sustained at `6` verify rows, `~86%` of M5 Ultra real-world memory bandwidth), batching multiple concurrent drafted streams amortizes the `~1.8 GB` dense weights, `352 MB` LM head, and shared MXFP4 routed experts across up to `32` rows per round:

| Concurrency | Workload | End-to-End Wall Aggregate | Sustained Active Sum | Acceptance | Avg `tok/round/stream` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1 stream** (`--parallel 4`) | Code (`T=0`, 256 tok) | `153.5 tok/s` (`163.0` decode) | `163.0 tok/s` | `75.5%` | `3.98` |
| **2 streams** (`--parallel 4`) | Code (`T=0`, 2x 256 tok) | **`203.7 – 218.0 tok/s`** | `222.6 – 229.9 tok/s` | `77.0 – 81.7%` | `3.62 – 3.92` |
| **4 streams** (`--parallel 4`) | Code (`T=0`, 4x 256 tok) | **`268.5 – 283.4 tok/s`** | `292.2 – 298.4 tok/s` | `82.8%` | `3.89 – 4.21` |
| **4 streams** (`--parallel 4`) | Mixed (`T=0` + `T=1`, 4x 256 tok) | **`187.7 – 189.8 tok/s`** | `236.3 tok/s` | `74.7 – 76.6%` | `2.31 – 2.41` |
| **8 streams** (`--parallel 8`) | Code (`T=0`, 8x 256 tok) | **`268.3 tok/s`** | **`311.1 tok/s`** | `80.3%` | `3.38` |
| **8 streams** (`--parallel 8`) | Mixed (`T=0` + `T=1`, 8x 256 tok) | **`236.1 tok/s`** | **`292.0 tok/s`** | `72.7%` | `2.30` |

Calibrated target verification latency across row counts (`TF_DSV41_CALIB=zig`):
- `1 / 2 / 4 / 6 / 8 / 16 / 17 / 24 / 32` rows: **`13.0 / 15.6 / 20.1 / 24.9 / 27.4 / 43.9 / 46.0 / 54.0 / 63.1 ms`**
- Notice the marginal row slope drops **43%** above 16 rows (`~2.07 ms/row` at 9–16 rows -> **`~1.19 ms/row`** at 17–32 rows) thanks to single-pass 32-row NAX (`mxfp4_nax32_r32` + `xdec_dn_nax_r32`) and routed expert overlap across streams.
- 4-stream DSpark drafting (`28` rows + batched ingest + INT8 Markov) finishes in **`3.53 ms` GPU time** (`~2.28 GB` DRAM traffic -> `~646 GB/s`, near the physical bandwidth floor).

> **Concurrency vs. RAM Tip:** `--parallel 4 --context 1048576 --prompt-cache-gib 32` keeps `~328 GiB` wired with `3–5 GiB` free headroom on 512 GB. For `--parallel 8`, set `PARALLEL=8 PROMPT_CACHE_GIB=16 ./serve.sh` to offset the `+11.1 GiB` of extra target lane buffers.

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
- **Multi-Row Weight-Amortized `xdec` (`r1..r6` + `dual<1,2>` + `r32` NAX)** ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)): Shares MXFP4 expert reads across speculative verify windows; `xdec_dn_nax_body_r32` holds two `MT=16` accumulators inside the same `8 KiB` TGSM (4 TGs/core) to read hot expert `w2` weights **once** for `count = 17..32` rows.
- **Single-Pass 32-Row Dense NAX (`tf_dsv41_mxfp4_nax32_r32` & `dual_nax32_r32`)**: Holds two `MT=16` cooperative-tensor accumulators sharing `16 KiB` `wt[8][32*32]` (2 TGs/core) so `17..32`-row batches read dense weights and the `351.6 MB` LM head **once** instead of twice (`0` byte diffs vs `r16` verified in `test-dsv41-turbo-bytes`).
- **96-TG Single-Pass `route_turbo` (`gatePlanTurboFast`)**: Maps 4 experts/TG (2 SGs/expert) across `E=384` backbone MoE layers with `sg_red` aliased into `m.ids` (0 extra TGSM) and true zero-DRAM-byte Free-Rider Promotion.
- **Concurrent 4- & 8-Stream DSpark Drafting**: Enables DSpark across all active lanes (`plain_streams_default = 0`), lifts `dspark.Pass.group()` to 32 rows (up to 8 slots), batches multi-slot `early` ingest into a single `main_proj` + `3x wkv` pass, and unlocks SLC-resident `33.1 MB` INT8 `markov.w2` for `asks <= 8`.
- **Short-Context (`keys <= 512`) Sparse-Indexer Bypass & Persistent Logprob Pool** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Skips indexer scoring when all keys fit `tf_topk512`'s identity branch and parallelizes host logprob computation.
- **RAM-Pinned Layer-1 Engram + `F_RDAHEAD=0` UBC Harmony** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Cuts NVMe page-ins by **93.8%** under random 8 KB Layer-14 Engram reads.
- **SIMD `@Vector(8, f32)` UE5M3 Weight Packing**: Parallelized across 32 threads at boot, reducing cold server startup from `~275 s` down to **`~14 s`**.

### Part B — Local-Only Lossy Turbo Levers (Enabled by `serve.sh`)
| Environment Variable | Default | Effect |
| :--- | :---: | :--- |
| `TF_DSV41_DENSE_MXFP4` | `ultra` | Repacks FP8 dense attention projections (`kv_a`, `q_a`, `q_b`, `wo_a`, `wo_b`) into `UE5M3` MXFP4 (`0.5 B/weight`), halving dense projection bandwidth and fusing dual GEMV + RoPE + `act_quant`. |
| `TF_DSV41_HEAD_FP8` | `mxfp4` | Repacks the `129,280 x 4,096` target LM head and drafter `ear` head into `UE5M3` MXFP4. |
| `TF_DSV41_EXPERT_TOPP` | `0.52` | **Spine-protected draft expert pruning**: keeps `row 0` (verified target token) at full top-K routed experts while pruning low-probability tail experts on speculative draft rows and promoting already-loaded active experts at zero extra DRAM cost. (Set `0.58` for a more conservative threshold, or unset to disable.) |
| `TF_DSV41_DEPTH_JOINT` | `2` | Work-conserving fairness-weighted multi-stream joint draft allocation with zero-depth skip for low-confidence lanes (`+7..+12 tok/s` across 2–4 concurrent streams, zero single-stream overhead). |
| `TF_DSV41_CODE_ACCEPT` / `TF_DSV41_SAMPLED_CAL` / `TF_DSV41_DRAFT_TEMP_SCALE` | `1` / `1` / `0.72` | Cost-model depth scheduling (`TF_DSV41_DEPTH=cost`), `INT8 markov.w2` drafter head, and calibrated speculative acceptance for code and `T=1` high-effort reasoning. |

To run with **strict 0-ULP lossless arithmetic** on the same binary, unset `TF_DSV41_DENSE_MXFP4`, `TF_DSV41_HEAD_FP8`, `TF_DSV41_EXPERT_TOPP`, `TF_DSV41_CODE_ACCEPT`, `TF_DSV41_SAMPLED_CAL`, and `TF_DSV41_DRAFT_TEMP_SCALE`.

---

## Unified Memory Footprint on 512 GB M5 Ultra (`--parallel 4`)
- **Wired Metal weights + pinned Layer-1 Engram + 1M KV + 32 GiB prompt cache**: `~328 GiB`
- **macOS Unified Buffer Cache (UBC) holding Layer-14 Engram hot pages**: `~120–123 GiB` reclaimable file cache
- **Free headroom enforced by `guard.zsh`**: `3–5+ GiB` free, `0` request refusals or memory-pressure events

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), matching upstream [TensorFold](https://github.com/ashhart/TensorFold).
