# dsv41-m5-turbo

Experimental high-throughput Metal 4 NAX recipe for running **`DeepSeek-V4.1-Flash-1214` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`: MXFP4 MoE + FP8 dense + 3-stage DSpark drafter + 2x 91.5 GiB Engram tables)** at **184–207 tok/s** on a single **Apple M5 Ultra (512 GB unified memory)** with **1M context** and **multimodal vision** enabled.

> **Disclaimer:** Upstream [TensorFold](https://github.com/ashhart/TensorFold) enforces strict *"Zero lossy, everywhere"* 0-ULP bit-identical arithmetic and `drafted == plain` token parity. This repository packages an **unofficial, slightly lossy local speed recipe** alongside the strictly 0-ULP Metal 4 NAX kernel patches submitted upstream ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)).

---

## Measured Throughput (Apple M5 Ultra, 512 GB, 1M Context, `--parallel 4 --vision`)

| Workload | Turbo Recipe (Lossy + 0-ULP) | Upstream 0-ULP (`#12644`) | Details |
| :--- | :---: | :---: | :--- |
| **Short Python (`merge_intervals`, `T=0`)** | **`201.8 – 206.9 tok/s`** | — | `~5.0 tok/round`, verified executable (`EXEC_OK`) |
| **320-tok Python (`LRU cache + tests`, `T=0`)** | **`183.8 – 184.2 tok/s`** | `83.7 tok/s` (`code_greedy`) | `83.7%` draft acceptance (`251/300`, `4.69 tok/round`) |
| **320-tok TypeScript (`TaskQueue + tests`, `T=0`)** | **`156.0 – 156.2 tok/s`** | — | `71.8%` draft acceptance (`237/330`, `3.89 tok/round`) |
| **`Code (Python + TS)` aggregate (`T=0`)** | **`168.8 – 169.0 tok/s`** | — | Cold & warm runs |
| **Agentic Go code + plan (`T=1`, `effort="high"`)** | **`134.7 – 135.7 tok/s`** | — | `~3.1–3.2 tok/round` under sampled high-effort thinking |
| **Reasoning (`T=0/1`, `effort="high"`)** | **`121.7 – 135.8 tok/s`** | `104.3 tok/s` (`reasoning_greedy`) | `135.8` on `T=0` logic, `120.1` across 6 `T=1` runs |
| **Prose (`T=0`, 256 tok)** | **`112.7 tok/s`** | `75.6 tok/s` (`prose_greedy`) | **`~3.2 ms` warm cached TTFT** (`--prompt-cache-gib 32`) |
| **Full 9-run `decode1214` mixed suite (`2,944` tok)** | **`127.3 tok/s`** | — | **`22.29 ms/round`** average (`2.84 tok/round`) |
| **4-Lane Concurrent (`--parallel 4`)** | **`168.1 tok/s` aggregate** | — | 4 simultaneous coding streams (`~43–45 tok/s` each) |

At `1/2/3/4/6/8` verify rows (`12.75 / 15.42 / 18.09 / 20.04 / 25.0 / 28.0 ms`, `+2.4 ms/row` marginal slope for `~2.25 GiB` of newly activated MXFP4 routed experts per extra row across 40 layers), the engine sustains **~92–95% of physical M5 Ultra unified DRAM bandwidth**.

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
Clones TensorFold at pinned commit `91e55bb8f4775bf416d38453aaa21b2874c3961d`, applies `patches/dsv41-m5-200toks.patch`, and outputs `./bin/tensorfold-dsv41` and `./bin/tf-dsv41-token-map`.

### 2. Serve
```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 ./serve.sh
```
Automatically generates `.build/dsv41-assets/engram-token-map.bin` on first start if missing, launches the macOS VM compressor watchdog (`guard.zsh`), and serves an OpenAI-compatible endpoint on `http://127.0.0.1:8300/v1`.

### 3. Benchmark & Verify
```bash
python3 bench/verify_server.py
python3 bench/bench_decode.py --out decode.jsonl
```

---

## What's Inside

### Part A — Strictly 0-ULP Lossless Optimizations (Submitted Upstream)
- **256-Thread Coalesced CSA2 NAX Split-K Merge + Fused `act_quant`** ([#12532](https://github.com/ashhart/TensorFold/pull/12532)): Fuses 0-ULP E4M3 `act_quant` and `[G, R, 4096]` group transpose directly into the 256-thread Split-K attention merge while eliminating redundant intermediate `O` writes.
- **Multi-Row Weight-Amortized `xdec` (`r1..r6` + `dual<1,2>`) & `tf_dsv41_hcmix_part_turbo` (`{1, 2, 4}`)** ([#12532](https://github.com/ashhart/TensorFold/pull/12532), [#12644](https://github.com/ashhart/TensorFold/pull/12644)): Shares MXFP4 expert and 24-stream FP32 `hcPart` weight reads across multi-row speculative verify windows with identical per-row FP32 reduction trees.
- **Short-Context (`keys <= 512`) Sparse-Indexer Identity Bypass** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Skips query-side `ix_wp`, `ix_wq_b`, `ixq` RoPE, FP4 query pack, `ix_scores`, and candidate-block dispatches whenever every segment's visible keys fit inside `tf_topk512`'s `n <= 512` identity branch.
- **RAM-Pinned 91.55 GiB Layer-1 Engram + `F_RDAHEAD=0` UBC Harmony** ([#12644](https://github.com/ashhart/TensorFold/pull/12644)): Pins Layer-1 Engram shards in unified RAM with parallel worker-pool dequantization and disables macOS `F_RDAHEAD` (`fcntl(fd, 45, 0)`) after sequential warm-up so random 8 KB `pread`s on Layer-14 Engram don't thrash the ~110 GiB file cache (cutting NVMe page-ins by **93.8%**).

### Part B — Local-Only Lossy Turbo Levers (Enabled by `serve.sh`)
| Environment Variable | Default | Effect |
| :--- | :---: | :--- |
| `TF_DSV41_DENSE_MXFP4` | `ultra` | Repacks FP8 dense attention projections (`kv_a`, `q_a`, `q_b`, `wo_a`, `wo_b`) into `UE5M3` MXFP4 (`0.5 B/weight`), halving dense projection bandwidth (`~4 ms/round` saved) and fusing `q_a`/`kv_a` dual GEMV + `q_b` RoPE + `wo_a` `act_quant`. |
| `TF_DSV41_HEAD_FP8` | `mxfp4` | Repacks the `129,280 x 4,096` target LM head and drafter `ear` head into `UE5M3` MXFP4. |
| `TF_DSV41_EXPERT_TOPP` | `0.58` | **Spine-protected draft expert pruning**: keeps `row 0` (the guaranteed verified target token) at full top-8 routed experts, while pruning low-weight tail experts on speculative draft rows (`row >= 1`) unless `>= 2` draft rows share that expert (`route_turbo.metal`). |
| `TF_DSV41_CODE_ACCEPT` / `TF_DSV41_SAMPLED_CAL` / `TF_DSV41_DRAFT_TEMP_SCALE` | `1` / `1` / `0.72` | Cost-model depth scheduling (`TF_DSV41_DEPTH=cost`), `INT8 markov.w2` drafter head, and calibrated speculative acceptance for code and `T=1` high-effort reasoning. |

To run with **strict 0-ULP lossless arithmetic** on the same binary, unset `TF_DSV41_DENSE_MXFP4`, `TF_DSV41_HEAD_FP8`, `TF_DSV41_EXPERT_TOPP`, `TF_DSV41_CODE_ACCEPT`, `TF_DSV41_SAMPLED_CAL`, and `TF_DSV41_DRAFT_TEMP_SCALE`.

---

## Unified Memory Footprint on 512 GB M5 Ultra
- **Wired Metal weights + pinned Layer-1 Engram + 1M KV + 32 GiB prompt cache**: `~328 GiB`
- **macOS Unified Buffer Cache (UBC) holding Layer-14 Engram hot pages**: `~105–114 GiB` reclaimable file cache
- **Free headroom enforced by `guard.zsh`**: `9–12+ GiB` free, `<0.2 GiB` NVMe page-ins per benchmark suite

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), matching upstream [TensorFold](https://github.com/ashhart/TensorFold).
