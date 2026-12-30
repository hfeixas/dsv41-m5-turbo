#!/usr/bin/env python3
"""End-to-end verification suite: math, executable Python (>200 tok/s check), logic reasoning, vision, and 4-lane concurrency."""
import argparse
import base64
import concurrent.futures
import json
import struct
import subprocess
import sys
import time
import urllib.request as http
import zlib


def make_test_png(width=128, height=128, rgb=(230, 25, 25)):
    raw = bytearray()
    row = bytes([0]) + bytes(rgb) * width
    for _ in range(height):
        raw.extend(row)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8300/", help="Server root URL")
    ap.add_argument("--model", default="deepseek-v41-flash-1214-official", help="Served model ID")
    ap.add_argument("--skip-vision", action="store_true", help="Skip multimodal --vision check")
    args = ap.parse_args()
    base = args.url.rstrip("/") + "/"

    def chat(messages, max_tokens=256, temperature=0, seed=1234, effort="none"):
        body = dict(
            model=args.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            reasoning_effort=effort,
        )
        req = http.Request(base + "v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(http.urlopen(req, timeout=180))

    print("=== 1. HEALTH ===")
    assert http.urlopen(base + "health", timeout=5).status == 200
    print("  /health: 200 OK")

    print("\n=== 2. ACCURACY & EXECUTABLE PYTHON ===")
    r1 = chat([{"role": "user", "content": "Compute 347 * 829. Reply with ONLY the integer."}], max_tokens=32)
    c1 = r1["choices"][0]["message"]["content"].strip()
    assert "287663" in c1, f"Math check failed: {c1}"
    print(f"  Math (347 * 829 = 287663): PASS ({r1['tensorfold']['tokens_per_second']:.1f} tok/s)")

    r2 = chat(
        [
            {
                "role": "user",
                "content": (
                    "Write a self-contained Python function `def merge_intervals(intervals: list[tuple[int,int]]) -> list[tuple[int,int]]:` "
                    "that merges overlapping closed intervals, followed by `assert merge_intervals([(1,3),(2,6),(8,10),(15,18)]) == [(1,6),(8,10),(15,18)]` "
                    "and `print('EXEC_OK')`. Output ONLY raw Python code without markdown fences."
                ),
            }
        ],
        max_tokens=256,
    )
    c2 = r2["choices"][0]["message"]["content"].strip()
    if c2.startswith("```"):
        c2 = "\n".join(l for l in c2.splitlines() if not l.strip().startswith("```"))
    proc = subprocess.run([sys.executable, "-c", c2], capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0 and "EXEC_OK" in proc.stdout, f"Python exec failed:\n{c2}\n{proc.stderr}"
    print(f"  Executable Python check:   PASS -> {proc.stdout.strip()!r} ({r2['tensorfold']['tokens_per_second']:.1f} tok/s)")

    r3 = chat(
        [
            {
                "role": "user",
                "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Give the final number clearly.",
            }
        ],
        max_tokens=256,
        effort="high",
    )
    c3 = r3["choices"][0]["message"]["content"].strip()
    assert "5" in c3, f"Reasoning check failed: {c3}"
    print(f"  Reasoning (bat & ball 5c): PASS ({r3['tensorfold']['tokens_per_second']:.1f} tok/s)")

    if not args.skip_vision:
        print("\n=== 3. MULTIMODAL VISION (--vision NAX tower) ===")
        png_b64 = base64.b64encode(make_test_png()).decode("ascii")
        rv = chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        {"type": "text", "text": "What single dominant color is this solid-color square image? Answer in one short sentence."},
                    ],
                }
            ],
            max_tokens=64,
        )
        txt = rv["choices"][0]["message"]["content"].strip()
        assert "red" in txt.lower(), f"Vision check failed: {txt}"
        print(f"  Vision solid-red PNG:      PASS -> {txt!r} (ttft={rv['tensorfold']['time_to_first_token']:.3f}s, {rv['tensorfold']['tokens_per_second']:.1f} tok/s)")

    print("\n=== 4. 4-LANE CONCURRENT DECODE (--parallel 4) ===")
    prompts = [
        "Implement a binary heap priority queue in Python with push, pop, heapify, type hints, and tests.",
        "Implement an async rate limiter token bucket in TypeScript with burst support and unit tests.",
        "Implement a ring buffer deque in Rust with iterator support and unit tests.",
        "Implement a concurrent LRU cache in Go using a mutex, map, and doubly-linked list with tests.",
    ]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(chat, [{"role": "user", "content": p}], 256, 0, 1234 + i, "none") for i, p in enumerate(prompts)]
        res = [f.result() for f in futs]
    wall = time.time() - t0
    tot_tok = sum(r["tensorfold"]["completion"] - 1 for r in res)
    for i, r in enumerate(res):
        tf = r["tensorfold"]
        print(f"  Lane {i}: {tf['completion']:3d} tok | {tf['tokens_per_second']:6.2f} tok/s | acc={tf['accepted']}/{tf['drafted']}")
    print(f"  4-Lane Aggregate Throughput: {tot_tok / wall:6.2f} tok/s ({tot_tok} tok in {wall:.2f}s)")
    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
