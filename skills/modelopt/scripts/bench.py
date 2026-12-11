#!/usr/bin/env python3
"""Throughput of a running vLLM server: single request and 8 concurrent, 256 tokens each.

    python3 bench.py http://localhost:8000 [--repeat 3]

Each measurement runs --repeat times after one warmup; the first number on each line is the
median (kernel_sweep.py parses it), followed by min..max so run-to-run noise is visible.
"""
import argparse
import asyncio
import statistics
import time

import aiohttp

PROMPT = "Write a detailed explanation of how transformers process text, covering tokenization, attention, and feed-forward layers."
MAX_TOKENS = 256


async def get_json(resp):
    if resp.status != 200:
        raise SystemExit(f"{resp.method} {resp.url} -> HTTP {resp.status}: {(await resp.text())[:500]}")
    return await resp.json()


async def one(session, url, model):
    t = time.perf_counter()
    async with session.post(f"{url}/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS, "temperature": 0, "ignore_eos": True,
    }) as r:
        d = await get_json(r)
    return d["usage"]["completion_tokens"], time.perf_counter() - t


def summary(xs):
    return f"{statistics.median(xs):.1f} tok/s (median of {len(xs)}, range {min(xs):.1f}..{max(xs):.1f})"


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    async with aiohttp.ClientSession() as s:
        async with s.get(f"{a.url}/v1/models") as r:
            model = (await get_json(r))["data"][0]["id"]
        await one(s, a.url, model)  # warmup
        single, conc = [], []
        for _ in range(a.repeat):
            toks, dt = await one(s, a.url, model)
            single.append(toks / dt)
            t = time.perf_counter()
            res = await asyncio.gather(*[one(s, a.url, model) for _ in range(8)])
            conc.append(sum(r[0] for r in res) / (time.perf_counter() - t))
        print(f"single: {summary(single)}")
        print(f"8-concurrent: {summary(conc)} aggregate")


asyncio.run(main())
