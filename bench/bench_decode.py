#!/usr/bin/env python3
"""9-run decode benchmark suite (decode1214) covering greedy Python/TS/prose and T=1 high-effort reasoning."""
import argparse
import json
import time
import urllib.request as http

TESTS = [
    ("warm", "Write a python hello world program.", "none", 0, 25),
    ("prose", "Describe how a rainbow forms to a curious child. Include a simple explanation of double rainbows and a safe indoor experiment. Aim for 300 words.", "none", 0, 256),
    ("python", "Implement an LRU cache in Python using only dict and a doubly linked list, with type hints and tests. Include eviction and overwriting.", "none", 0, 320),
    ("typescript", "Implement a generic TypeScript task queue with configurable concurrency and cancellation via AbortSignal. Include realistic usage and tests.", "none", 0, 320),
    ("review", "Review the following code for correctness, then supply a full corrected module with tests and discuss edge cases.\nimport asyncio\nasync def collect(tasks):\n    return [await task() for task in tasks]\n", "high", 1, 320),
    ("agent", "You are working on a large Go service. Write a concise plan and then implement a production-grade generic worker pool with graceful shutdown, bounded retries, and tests. Include the full code.", "high", 1, 384),
    ("analysis", "An engineer observes that an in-memory LRU is slower than fetching directly from SSD under concurrent load. Explain the most plausible reasons and design controlled experiments with concrete metrics.", "high", 1, 320),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8300/", help="Server root URL")
    ap.add_argument("--model", default="deepseek-v41-flash-1214-official", help="Served model ID")
    ap.add_argument("--out", default="", help="Optional JSONL output file")
    args = ap.parse_args()
    base = args.url.rstrip("/") + "/"

    records = []
    out_fh = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for seed, subset in [(1234, TESTS), (5678, TESTS[4:])]:
            for title, prompt, effort, temp, limit in subset:
                for _ in range(40):
                    try:
                        if b"tensorfold:requests_running 0\n" in http.urlopen(base + "metrics", timeout=5).read():
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)
                body = dict(
                    model=args.model,
                    messages=[dict(role="user", content=prompt)],
                    max_tokens=limit,
                    temperature=temp,
                    seed=seed,
                    reasoning_effort=effort,
                )
                req = http.Request(
                    base + "v1/chat/completions",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                resp = json.load(http.urlopen(req, timeout=180))
                t = resp["tensorfold"]
                rec = dict(
                    test=title,
                    seed=seed,
                    temp=temp,
                    **{
                        k: t[k]
                        for k in [
                            "tokens_per_second",
                            "seconds",
                            "completion",
                            "accepted",
                            "drafted",
                            "rounds",
                            "token_sha256",
                            "time_to_first_token",
                            "cached",
                        ]
                    },
                )
                tok_rnd = (t["completion"] - 1) / max(1, t["rounds"])
                ms_rnd = 1000.0 * t["seconds"] / max(1, t["rounds"])
                print(
                    f"  {title:10s} s={seed}: {t['tokens_per_second']:6.2f} tok/s | comp={t['completion']:3d} | "
                    f"acc={t['accepted']:3d}/{t['drafted']:3d} ({100*t['accepted']/max(1,t['drafted']):4.1f}%) | "
                    f"rnd={t['rounds']:3d} | {tok_rnd:4.2f} tok/rnd | {ms_rnd:5.2f} ms/rnd | "
                    f"ttft={t['time_to_first_token']:.3f}s",
                    flush=True,
                )
                if out_fh:
                    out_fh.write(json.dumps(rec) + "\n")
                    out_fh.flush()
                if title != "warm":
                    records.append(rec)
    finally:
        if out_fh:
            out_fh.close()

    def rate(rs):
        return sum(r["completion"] - 1 for r in rs) / sum(r["seconds"] for r in rs)

    code = [r for r in records if r["test"] in ("python", "typescript")]
    prose = [r for r in records if r["test"] == "prose"]
    reas = [r for r in records if r["temp"] > 0]
    tot_acc = sum(r["accepted"] for r in records)
    tot_drf = sum(r["drafted"] for r in records)
    tot_rnd = sum(r["rounds"] for r in records)
    tot_sec = sum(r["seconds"] for r in records)
    print("\n=== SUMMARY ===")
    print(f"  Pooled 9-run (2944 tok): {rate(records):6.2f} tok/s")
    print(f"  Code (py+ts):            {rate(code):6.2f} tok/s | Prose: {rate(prose):6.2f} tok/s | Reasoning (6x T=1): {rate(reas):6.2f} tok/s")
    print(
        f"  Acceptance:              {tot_acc}/{tot_drf} ({100*tot_acc/max(1,tot_drf):.1f}%) | "
        f"{sum(r['completion']-1 for r in records)/max(1,tot_rnd):.2f} tok/round | "
        f"{1000*tot_sec/max(1,tot_rnd):.2f} ms/round"
    )


if __name__ == "__main__":
    main()
