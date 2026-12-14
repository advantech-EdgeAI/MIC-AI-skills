# Step 4b: Benchmark the GEMM kernels and pick the fastest

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

vLLM has several matrix-multiply (GEMM) kernels per quantization format. It
tries them in a fixed order and takes the first that fits, which isn't always
the fastest on a given GPU: for FP8 on Ada, forcing a non-default kernel was
~9% faster. Always run the bundled sweep once per checkpoint, before the final
measurements in Step 5 (stop the Step 4 server first, since it uses the same
GPU and port):

```bash
python3 <skill-dir>/scripts/kernel_sweep.py --image <image> --hf-cache <host-hf-cache-dir> \
  --checkpoint-dir <host-output-dir> --name <model-name>-<qformat> \
  --gpu <N> --port <port> --parquet <host eval parquet> --datasets-cache <scratch dir> \
  --out <scratch dir>/kernel_sweep.json \
  -- --max-model-len <len> --gpu-memory-utilization <fraction> [--trust-remote-code ...]
```

The winning row of the sweep (same scripts, same settings) can be reported
as the quantized model's Step 5 number, so you don't need to measure it a
second time; you still measure BF16 in Step 5. Step 6's launch test then
confirms the `Selected …Kernel` line for the chosen kernel.

`--image` and (on x86) `--gpu` are required, in this script and in Step 6's
`make_launch_script.py`. Pass the same `<image>` as Steps 3–5 so the sweep
measures the vLLM you actually serve with, and the GPU you were given rather
than GPU 0, which on a shared machine may be someone else's.

What it does:

1. Serves the checkpoint with vLLM's defaults and reads which GEMM kernel vLLM
   picked from the log (`Selected …Kernel` / `Using …Kernel for …`).
2. Finds that kernel's candidate table inside the vLLM image
   (`vllm.model_executor.kernels.linear._POSSIBLE_*_KERNELS`) and asks each
   candidate whether it supports this GPU (`is_supported(compute_capability)`),
   so the list always matches the installed vLLM version.
3. Forces each supported candidate in turn (`VLLM_DISABLED_KERNELS` = all the
   others in the table), and records throughput with `bench.py` and
   perplexity with `ppl.py`. For a kernel that won't start, it records vLLM's
   stated reason instead.
4. Prints a table and the fastest kernel at 8 concurrent whose perplexity is
   within 1% of the default, plus the `VLLM_DISABLED_KERNELS` value to serve
   with. That value only needs to list the kernels *ahead* of the winner in
   vLLM's order.

**Jetson:** the script detects Jetson (`/etc/nv_tegra_release`) and uses
`--runtime=nvidia --gpus all` itself (`--gpu` is ignored; override with
`--gpu-flags`). Pass serving env with `--env`. If the image has no `nvcc`
(Step 4), also pass the FlashInfer list as `--base-disabled <list>`, so those
kernels stay off in every run and aren't tried. This is the command that ran
on Thor with stock `v0.27.1` (no `--base-disabled` needed there):

```bash
python3 <skill-dir>/scripts/kernel_sweep.py --image <image> \
  --checkpoint-dir <host-output-dir> --name <model-name>-<qformat> --port <port> \
  --hf-cache <host-hf-cache-dir> --client-container modelopt \
  --parquet /workspace/out/<eval parquet inside the container> --out <scratch dir>/kernel_sweep.json \
  --env VLLM_USE_FLASHINFER_SAMPLER=0 \
  -- --max-model-len <len> --gpu-memory-utilization <fraction> --attention-backend TRITON_ATTN [--trust-remote-code ...]
```

`--client-container modelopt` runs `bench.py`/`ppl.py` inside the `modelopt`
container (which has `requests`/`aiohttp`/`datasets` after Step 1), reaching
the server through the Docker bridge gateway, so the host's Python needs
nothing. The parquet path is then a path inside that container. Use it on
x86 too whenever the host lacks those packages.

If the image's entrypoint isn't `vllm serve` (Step 1), the sweep can't start
it as is; serve and measure by hand with Step 4/5 for each kernel instead.

It takes ~2–3 minutes per candidate (FP8 on Ada: ~6 candidates), several
times that on Jetson because of the slower load and compile. Use the
same `--max-model-len` / `--gpu-memory-utilization` as the real deployment,
and a GPU nobody else is using, or the ranking reflects contention rather
than the kernels. Kernels that also appear in vLLM's weight-only FP8 table
(e.g. Humming), and Marlin for FP4 checkpoints, are marked "weight-only
(BF16 activations)" and never recommended: they don't do the FP8/FP4 compute
the user
chose.

Then serve with the winner for Step 5 and for the user. **If the winner is
less than ~2% faster than the default at 8 concurrent, call it a tie and keep
the default** (no `VLLM_DISABLED_KERNELS`), on every platform: a sub-2% gap is
within run-to-run noise. The script applies this itself (`--tie 0.02`) and
prints "Keep vLLM's default" for a tie. Otherwise, e.g.:

```bash
docker run ... -e VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel ... <image> ...
```

and confirm the log's `Selected …Kernel` line names it. On Jetson the
`VLLM_DISABLED_KERNELS` it prints already includes the `--base-disabled` list.

Reference sweep tables (FP8 and NVFP4 on Ada, NVFP4 on Thor) are in `references/reference-results.md`. Passing `is_supported()` doesn't guarantee a kernel runs, which is why the sweep starts a server for each candidate.

For `w4a16_nvfp4` there's nothing to sweep: vLLM uses Marlin for it whatever
`VLLM_DISABLED_KERNELS` says (every forced run on Thor still logged
`Using MarlinNvFp4LinearKernel`), and the script stops after the default run
when the checkpoint's `quant_algo` is `W4A16_NVFP4`.

On Thor every FP4 kernel lands within ~4%, because a small model's decode is
bandwidth-bound. When the winner is that close to the default, report it as
a tie and keep the default rather than adding a `VLLM_DISABLED_KERNELS` list.
