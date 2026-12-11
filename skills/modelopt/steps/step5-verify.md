# Step 5: Verify correctness — and avoid the one method that lies to you

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

**Never load a ModelOpt-exported quantized checkpoint through plain
`transformers.AutoModelForCausalLM.from_pretrained()` to check correctness.**
`transformers` doesn't recognize ModelOpt's `quant_method` and silently
*skips* quantization-aware loading — it logs something like `Hence, we will
skip the quantization` and treats the `weight_scale`/`input_scale` tensors as
unexpected keys, discarding them. The model still "loads" without error, but
produces garbage: measured perplexity in the *millions* on a checkpoint that
was actually fine, easily mistaken for a real quantization failure.

Evaluate through the vLLM server instead. Start with a generation check, and
read the answer: a broken setup can produce fluent text that ignores the
question, which a "does it produce words" check would miss:

```bash
curl -s http://localhost:<port>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "/workspace/out/<model-name>-<qformat>", "messages": [{"role": "user", "content": "<test prompt>"}], "max_tokens": 200, "temperature": 0}'
```

**VLMs: also send an image** to the BF16 and the quantized server at temperature 0, with 2–3 prompts that have short, checkable answers. Pass if the short answers match BF16. Prompts and the `curl` are in `references/vlm.md`.

Then measure with the bundled scripts. They're plain HTTP clients, so they
can run on the host:

```bash
python3 <skill-dir>/scripts/bench.py http://localhost:<port>
HF_DATASETS_CACHE=<scratch dir> python3 <skill-dir>/scripts/ppl.py --url http://localhost:<port> \
  --parquet <host path to a cached eval parquet, e.g. ultrachat_200k test_sft> --size 64
```

- `bench.py` prints single-request and 8-concurrent throughput (256 tokens,
  `ignore_eos`) as the median of `--repeat` runs (default 3) with min..max, so
  you can see whether a gap is bigger than the noise. Single-request timing
  alone understates what batching gets.
- `ppl.py` scores prompt tokens via `echo` + `logprobs` on `/v1/completions`,
  so it measures the real serving path, kernels included.
- Both need `requests`, `datasets` and `aiohttp`. If the host's Python doesn't
  have them, don't pip-install into the system Python. Run them in the
  `modelopt` container, which has all three after Step 1 (the bare vLLM image
  has no `pyarrow`/`datasets`, so `ppl.py` can't run there), and reach the
  server through the Docker bridge gateway:
  ```bash
  docker cp <skill-dir>/scripts/bench.py modelopt:/workspace/bench.py; docker cp <skill-dir>/scripts/ppl.py modelopt:/workspace/ppl.py
  GW=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')
  docker exec modelopt python3 /workspace/bench.py http://$GW:<port>
  docker exec -e HF_DATASETS_CACHE=/tmp/dscache modelopt python3 /workspace/ppl.py --url http://$GW:<port> --parquet /workspace/out/<eval parquet> --size 64
  ```
  The eval parquet has to be under a mount of that container (e.g. copy it
  into `<host-output-dir>/data/`). Step 4b does the same with
  `--client-container modelopt`. A host venv also works, but it means
  downloading these packages a second time: on a slow PyPI day that took
  over 30 minutes on the Jetson (the first attempt failed). Point
  `HF_DATASETS_CACHE` at a scratch directory: the shared HF datasets cache can
  hold root-owned lock files from containers (`PermissionError` on a `.lock`).
  Pass the parquet path rather than a dataset name, so nothing touches the Hub.

**Always measure the BF16 original the same way, in the same session** (same
GPU, same memory settings, same samples, same image). **Jetson:** also the
same power mode. Clocks depend on `nvpmodel` (and on whether `jetson_clocks`
is running), and a lower mode or thermal throttling moves throughput far
more than the kernel choice does. Record `nvpmodel -q` with the results.
Changing the mode needs sudo and can reboot the device, so ask the user
rather than doing it. BF16 of a big model may not fit next to the OS in the
shared pool at a useful `--max-model-len`; if so, say so and compare at a
shorter length that fits both. Absolute throughput
moved ~20% between days depending on what else was running on the GPU, so
numbers from different sessions aren't comparable.

**Pass bar:** perplexity within about +2% of BF16 for FP8 and weight-only
4-bit (measured: Qwen3-4B −0.2%, Cosmos-Reason2-2B +1.1%, PaliGemma-3B +1.0%,
Qwen2.5-3B FP8 +1.9%), and, for a VLM, matching image answers. Beyond that,
investigate before calling it done (KV-cache precision is the usual cause,
Step 3). W4A4 `nvfp4` can legitimately cost more; report the number and let
the user judge.

## Reference results

Measured BF16/FP8/NVFP4 numbers (RTX 6000 Ada, Jetson AGX Thor) are in `references/reference-results.md`. An FP8 export that isn't clearly faster than BF16 on the same GPU, or whose perplexity is far off BF16, is worth investigating before reporting.

## Comparing precisions on the same model

When a user wants a BF16/FP8/INT4 comparison table (not just "quantize this
once"), the comparison is only fair per-GPU, not per-replica: if BF16 needs
tensor parallelism across N GPUs to fit while the quantized version fits on
one, a raw total-throughput comparison favors BF16 unfairly (it's using more
hardware). Normalize to throughput-per-GPU when that's the case, and say so
explicitly — it's the difference between "quantization made it faster" (often
not quite true) and "quantization let one GPU do what used to need two"
(usually the actual win).
