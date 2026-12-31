#!/usr/bin/env python3
"""Multi-stream concurrent scaling ladder (1 -> 2 -> 4 -> 8 streams) and 14-check accuracy suite."""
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
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def strip_fences(code: str) -> str:
    code = code.strip()
    if "```" in code:
        lines = code.splitlines()
        out = []
        inside = False
        for line in lines:
            if line.strip().startswith("```"):
                inside = not inside
                continue
            if inside or not any(x.strip().startswith("```") for x in lines):
                out.append(line)
        if out:
            return "\n".join(out)
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8300/", help="Server root URL")
    ap.add_argument("--model", default="deepseek-v41-flash-1214-official", help="Served model ID")
    ap.add_argument(
        "--mode",
        choices=["all", "scale4", "scale8", "all8", "acc"],
        default="all8",
        help="Benchmark mode (default: all8 = 1/2/4/8-stream scaling + 14-check accuracy)",
    )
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
        req = http.Request(
            base + "v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        return json.load(http.urlopen(req, timeout=240))

    def wait_idle():
        for _ in range(80):
            try:
                if b"tensorfold:requests_running 0\n" in http.urlopen(base + "metrics", timeout=5).read():
                    return
            except Exception:
                pass
            time.sleep(0.25)

    def run_parallel(label, specs):
        wait_idle()
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
            futs = [
                ex.submit(chat, [{"role": "user", "content": prompt}], limit, temp, 1234 + i, effort)
                for i, (_, prompt, limit, temp, effort) in enumerate(specs)
            ]
            res = [f.result() for f in futs]
        wall = time.time() - t0
        tot_tok = sum(r["tensorfold"]["completion"] - 1 for r in res)
        tot_acc = sum(r["tensorfold"]["accepted"] for r in res)
        tot_drf = sum(r["tensorfold"]["drafted"] for r in res)
        tot_rnd = sum(r["tensorfold"]["rounds"] for r in res)
        sum_tps = sum(r["tensorfold"]["tokens_per_second"] for r in res)
        agg = tot_tok / wall
        print(f"\n=== {label} ({len(specs)} concurrent streams) ===", flush=True)
        for (name, _, _, _, _), r in zip(specs, res):
            tf = r["tensorfold"]
            acc_pct = 100.0 * tf["accepted"] / max(1, tf["drafted"])
            t_r = (tf["completion"] - 1) / max(1, tf["rounds"])
            print(
                f"  {name:14s}: {tf['completion']:3d} tok | {tf['tokens_per_second']:6.2f} tok/s | "
                f"acc={tf['accepted']:3d}/{tf['drafted']:3d} ({acc_pct:4.1f}%) | rnd={tf['rounds']:3d} ({t_r:.2f} t/r)",
                flush=True,
            )
        print(
            f"  --> AGGREGATE: {agg:6.2f} tok/s wall | {sum_tps:6.2f} tok/s active sum "
            f"({tot_tok} tok in {wall:.2f}s | acc={tot_acc}/{tot_drf} ({100*tot_acc/max(1,tot_drf):.1f}%), "
            f"avg {tot_tok/max(1,tot_rnd):.2f} t/r/stream)",
            flush=True,
        )
        return agg

    def run_hard_accuracy():
        total_checks = 13 if args.skip_vision else 14
        print(f"\n=== HARD ACCURACY SUITE ({total_checks} CHECKS) ===", flush=True)
        wait_idle()
        checks = []

        def rec(idx, name, ok, info=""):
            print(f"  [{idx:2d}] {name:28s}: {'PASS' if ok else 'FAIL'} {info}", flush=True)
            checks.append(ok)

        r = chat([{"role": "user", "content": "Compute 347 * 829. Reply with ONLY the integer."}], 32, 0)
        c = r["choices"][0]["message"]["content"].strip()
        rec(1, "Math 347*829=287663", "287663" in c, f"-> {c!r}")

        r = chat([{"role": "user", "content": "Compute 1749 * 638. Reply with ONLY the integer."}], 32, 0)
        c = r["choices"][0]["message"]["content"].strip()
        rec(2, "Math 1749*638=1115862", "1115862" in c, f"-> {c!r}")

        r = chat(
            [{"role": "user", "content": "Compute (2^15 + 3^7) mod 97. Show brief steps and end with FINAL=<integer>."}],
            384,
            0,
            effort="high",
        )
        c = r["choices"][0]["message"]["content"].strip()
        rec(3, "Mod math (2^15+3^7)%97=35", "35" in c.splitlines()[-1] or "FINAL=35" in c.replace(" ", ""), f"-> {c[-60:]!r}")

        r = chat(
            [{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Give the final number clearly."}],
            256,
            0,
            effort="high",
        )
        c = r["choices"][0]["message"]["content"].strip()
        rec(4, "Bat & ball (5 cents)", "5" in c, f"-> {c[:60]!r}")

        r = chat(
            [{"role": "user", "content": "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? Answer clearly with the number."}],
            256,
            0,
            effort="high",
        )
        c = r["choices"][0]["message"]["content"].strip()
        rec(5, "Machines/widgets (5m)", "5" in c and "100 minutes" not in c.lower(), f"-> {c[:60]!r}")

        r = chat(
            [{"role": "user", "content": "A lily pad doubles in size every day. If it takes 48 days to cover the entire lake, on which day does it cover half the lake? Reply with ONLY the day number."}],
            128,
            0,
            effort="high",
        )
        c = r["choices"][0]["message"]["content"].strip()
        rec(6, "Lily pad halving (47)", "47" in c, f"-> {c!r}")

        r = chat(
            [{"role": "user", "content": 'Output ONLY valid raw JSON (no markdown) matching {"planets": [{"name": str, "moons": int}], "count": int} for Mercury (0), Venus (0), Earth (1), Mars (2).'}],
            200,
            0,
        )
        raw = strip_fences(r["choices"][0]["message"]["content"])
        try:
            obj = json.loads(raw)
            ok = obj.get("count") == 4 and len(obj.get("planets", [])) == 4 and obj["planets"][2]["name"] == "Earth" and obj["planets"][3]["moons"] == 2
        except Exception as e:
            ok = False
            raw = f"JSON_ERR: {e}"
        rec(7, "Strict JSON schema", ok, f"-> {str(raw)[:60]}")

        exec_checks = [
            (
                8,
                "Exec merge_intervals",
                256,
                "EXEC_OK",
                "Write a self-contained Python function `def merge_intervals(intervals: list[tuple[int,int]]) -> list[tuple[int,int]]:` "
                "that merges overlapping closed intervals, followed by `assert merge_intervals([(1,3),(2,6),(8,10),(15,18)]) == [(1,6),(8,10),(15,18)]` "
                "and `assert merge_intervals([(5,7),(1,2),(2,5)]) == [(1,7)]` and `print('EXEC_OK')`. Output ONLY raw Python code without markdown fences.",
            ),
            (
                9,
                "Exec Dijkstra",
                320,
                "DIJKSTRA_OK",
                "Write a self-contained Python function `def dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]:` "
                "using heapq that returns shortest distances from start to all reachable nodes, followed by: "
                "`g = {'A':[('B',4),('C',2)],'B':[('C',5),('D',10)],'C':[('E',3)],'D':[('F',11)],'E':[('D',4)],'F':[]}; "
                "d = dijkstra(g, 'A'); assert d['D'] == 9 and d['F'] == 20 and d['E'] == 5; print('DIJKSTRA_OK')`. "
                "Output ONLY raw Python code without markdown fences.",
            ),
            (
                10,
                "Exec LRUCache",
                384,
                "LRU_OK",
                "Write a self-contained Python class `LRUCache` (with `__init__(self, cap: int)`, `get(self, key: int) -> int`, `put(self, key: int, val: int) -> None`, returning -1 on miss) "
                "followed by: `c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4; print('LRU_OK')`. "
                "Output ONLY raw Python code without markdown fences.",
            ),
            (
                11,
                "Exec Levenshtein DP",
                256,
                "DP_OK",
                "Write a self-contained Python function `def edit_distance(a: str, b: str) -> int:` using dynamic programming, "
                "followed by `assert edit_distance('kitten','sitting')==3 and edit_distance('intention','execution')==5 and edit_distance('','abc')==3; print('DP_OK')`. "
                "Output ONLY raw Python code without markdown fences.",
            ),
            (
                12,
                "Exec TopoSort + cycle",
                384,
                "TOPO_OK",
                "Write a self-contained Python function `def topo_sort(n: int, edges: list[tuple[int,int]]) -> list[int] | None:` "
                "returning a valid topological order of nodes 0..n-1 or None if there is a cycle, followed by: "
                "`o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]); assert o is not None and o[0]==0 and o[-1]==3 and set(o)=={0,1,2,3}; "
                "assert topo_sort(3, [(0,1),(1,2),(2,0)]) is None; print('TOPO_OK')`. Output ONLY raw Python code without markdown fences.",
            ),
        ]
        for idx, name, limit, marker, prompt in exec_checks:
            r = chat([{"role": "user", "content": prompt}], limit, 0)
            code = strip_fences(r["choices"][0]["message"]["content"])
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            rec(idx, name, proc.returncode == 0 and marker in proc.stdout, f"({r['tensorfold']['tokens_per_second']:.1f} tok/s)")

        r = chat(
            [
                {"role": "user", "content": "Remember three key-value pairs: alpha=19, beta=42, gamma=7."},
                {"role": "assistant", "content": "Got it: alpha=19, beta=42, gamma=7."},
                {"role": "user", "content": "Now update beta to beta + alpha, and compute beta * gamma. Give the final integer clearly."},
            ],
            256,
            0,
            effort="high",
        )
        c = r["choices"][0]["message"]["content"].strip()
        rec(13, "Multi-turn recall (427)", "427" in c, f"-> {c[:60]!r}")

        if not args.skip_vision:
            png_b64 = base64.b64encode(make_test_png()).decode("ascii")
            r = chat(
                [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        {"type": "text", "text": "What single dominant color is this solid-color square image? Answer in one short sentence."},
                    ],
                }],
                64,
                0,
            )
            c = r["choices"][0]["message"]["content"].strip()
            rec(14, "Vision red PNG", "red" in c.lower(), f"-> {c[:60]!r}")

        passed = sum(checks)
        print(f"  --> HARD ACCURACY SCORE: {passed}/{len(checks)}", flush=True)
        return passed == len(checks)

    code8 = [
        ("py_heap", "Implement a binary heap priority queue in Python with push, pop, heapify, type hints, and tests.", 256, 0, "none"),
        ("ts_bucket", "Implement an async rate limiter token bucket in TypeScript with burst support and unit tests.", 256, 0, "none"),
        ("rust_ring", "Implement a ring buffer deque in Rust with iterator support and unit tests.", 256, 0, "none"),
        ("go_lru", "Implement a concurrent LRU cache in Go using a mutex, map, and doubly-linked list with tests.", 256, 0, "none"),
        ("py_trie", "Implement a prefix trie in Python with insert, search, starts_with, delete, type hints, and tests.", 256, 0, "none"),
        ("c_arena", "Implement a bump arena allocator in C11 with alignment, reset, and unit tests.", 256, 0, "none"),
        ("zig_ring", "Implement a generic fixed-capacity ring buffer in Zig with push, pop, and unit tests.", 256, 0, "none"),
        ("sql_btree", "Implement an in-memory B-tree map in Python with insert, search, range scan, and unit tests.", 256, 0, "none"),
    ]
    mixed8 = [
        ("py_lru", "Implement an LRU cache in Python using only dict and a doubly linked list, with type hints and tests.", 256, 0, "none"),
        ("prose_rb", "Describe how a rainbow forms to a curious child. Include double rainbows and a safe indoor experiment.", 256, 0, "none"),
        ("go_pool_T1", "Write a concise plan and implement a production-grade generic Go worker pool with graceful shutdown and tests.", 256, 1, "high"),
        ("ssd_lru_T1", "An engineer observes an in-memory LRU is slower than SSD under concurrent load. Explain plausible reasons and experiments.", 256, 1, "high"),
        ("py_dijk", "Implement Dijkstra shortest path in Python using heapq with path reconstruction and unit tests.", 256, 0, "none"),
        ("prose_moon", "Explain how ocean tides work to a curious middle schooler, including spring and neap tides.", 256, 0, "none"),
        ("ts_retry_T1", "Write a concise design and implement a TypeScript exponential backoff retry helper with jitter and AbortSignal.", 256, 1, "high"),
        ("net_tcp_T1", "Explain why TCP throughput can collapse under bufferbloat and propose controlled experiments to measure it.", 256, 1, "high"),
    ]

    if args.mode in ("all", "scale4"):
        run_parallel("1-STREAM CODE", code8[:1])
        run_parallel("2-STREAM CODE", code8[:2])
        run_parallel("4-STREAM CODE", code8[:4])
        run_parallel("4-STREAM MIXED (T=0 + T=1)", mixed8[:4])
    if args.mode in ("all8", "scale8"):
        code8_512 = [(name, prompt, 512, temp, effort) for name, prompt, _, temp, effort in code8]
        run_parallel("1-STREAM CODE", code8[:1])
        run_parallel("2-STREAM CODE", code8[:2])
        run_parallel("4-STREAM CODE", code8[:4])
        run_parallel("8-STREAM CODE", code8)
        run_parallel("8-STREAM CODE (512 tok)", code8_512)
        run_parallel("4-STREAM MIXED (T=0 + T=1)", mixed8[:4])
        run_parallel("8-STREAM MIXED (T=0 + T=1)", mixed8)
    if args.mode in ("all", "all8", "acc"):
        if not run_hard_accuracy():
            sys.exit(1)


if __name__ == "__main__":
    main()
