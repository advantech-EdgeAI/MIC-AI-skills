# Step 4: Serve with vLLM

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

Serve from a **fresh container** of the same image, so the packages installed
into `modelopt` (including the NCCL downgrade) never touch serving. The idle
`modelopt` container holds no GPU memory, so leave it running. Pick a free
host port (`ss -ltn`):

```bash
docker rm vllm-serve 2>/dev/null   # an old stopped one; a running one is left alone (and this run then fails: stop it first)
docker run -d --name vllm-serve <gpu-flags> --ipc=host --shm-size 2g -p <port>:8000 \
  -e HF_HUB_OFFLINE=1 \
  -v <host-output-dir>:/workspace/out:ro \
  -v <host-hf-cache-dir>:/root/.cache/huggingface \
  <image> \
  /workspace/out/<model-name>-<qformat> \
  --tensor-parallel-size <1 or more, based on VRAM> \
  --gpu-memory-utilization <fraction> \
  --max-model-len <len, see below> \
  --trust-remote-code
timeout 900 bash -c 'until curl -sf localhost:<port>/v1/models >/dev/null; do sleep 5; done'
docker logs vllm-serve 2>&1 | grep -iE "modelopt|Selected .*Kernel|kv cache|error"
```

The image's entrypoint is already `vllm serve`, so the model path comes
first. `HF_HUB_OFFLINE=1` keeps a rate-limited Hub from blocking startup.
`--gpu-memory-utilization` is a fraction of the *whole* card, so on a shared
GPU it must fit in what's actually free; 0.8 on an otherwise idle 48GB card
is what every reference run here used.

`--max-model-len`: the model's real context if it fits. If vLLM refuses with
`… KV cache is needed, which is larger than the available KV cache memory …
estimated maximum model length is N` (Qwen3-4B-2507's 262144 at 0.8), use
what the deployment needs (32768 in the reference runs), at most N. **Use the
same value for the BF16 baseline, the Step 4b sweep, Step 5 and
`launch_vllm.sh`, and report it** alongside the results.

**Embedding / pooling models:** `--runner pooling`, and two Ada workarounds; see `references/troubleshooting.md`. Verify with `/v1/embeddings` and an STS correlation, not perplexity.

**Jetson serving changes:**

- **Memory:** `--gpu-memory-utilization` is a fraction of the whole shared
  pool (122GB on a 128GB Thor), which the OS, page cache and the idle
  `modelopt` container's CPU-side memory also use. Size it from `free -g`'s
  "available" minus ~8–10GB of headroom, not from a discrete-GPU habit
  like 0.9: going over gets the server or the whole desktop OOM-killed rather
  than a clean CUDA OOM. `cudaMemGetInfo` under-reports free memory on Thor
  (99GiB vs 124GB available measured), so vLLM's own "free memory" check can
  be pessimistic; if startup says there isn't enough memory while `free -g`
  disagrees, drop page cache only with the user's OK (`sudo sh -c 'echo 3 >
  /proc/sys/vm/drop_caches'`).
- **FlashInfer needs `nvcc` in the image.** FlashInfer compiles kernels at
  runtime. Stock `v0.27.1` ships `nvcc`, and its FlashInfer FP8 and NVFP4
  GEMMs ran fine on Thor (they're even vLLM's defaults there), so nothing
  needs disabling. Jetson builds without `nvcc` (the Step 1 preflight prints
  `nvcc: None`; the `v0.28.0-aarch64` image used for the
  Qwen3.8-27B NVFP4 run was one) fail with `No supported CUDA architectures`, `sm75+` or
  `Invalid backend`. For those, serve with Triton attention and without
  FlashInfer's sampler and NVFP4 GEMMs, and carry the same list into Step 4b
  as `--base-disabled`:
  ```bash
  -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -e VLLM_DISABLED_KERNELS=FlashInferCutlassNvFp4LinearKernel,FlashInferCuteDslNvFp4LinearKernel,FlashInferB12xNvFp4LinearKernel,FlashInferTrtllmNvFp4LinearKernel,FlashInferCudnnNvFp4LinearKernel \
  ... --attention-backend TRITON_ATTN
  ```
  These names are from vLLM 0.28; list the kernel tables in your image
  (`kernel_sweep.py`'s `LIST_TABLES` snippet) if a name isn't recognized.
- **Add** `--ulimit memlock=-1 --ulimit stack=67108864`, and mount host
  dirs for `/root/.cache/vllm`, `/root/.triton` and `/root/.cache/torch`:
  Triton and `torch.compile` caches take minutes to rebuild on Jetson's CPU,
  so a reused cache cuts restart time a lot.
- **Startup is slow** (loading a 27B checkpoint took ~66s, mostly disk read
  off a USB SSD at 0.47GB/s; plus compile and CUDA-graph capture; even a
  1.5B model took 80–200s to be ready on Thor). Raise the readiness timeout
  to 1800s, and keep checkpoints on NVMe if there is one.

**Don't pass `--quantization`.** vLLM auto-detects the method from the
checkpoint's `hf_quant_config.json` (`producer.name: modelopt`). An explicit
flag gets validated *against* that, and a mismatch — even one that sounds
right, like `awq_marlin` for an AWQ export — refuses to start with a pydantic
`ValidationError` (`Quantization method specified in the model config
(modelopt) does not match the quantization method specified in the
'quantization' argument`).

Confirm from the log, not by assuming:

- `quantization=modelopt` in the `Initializing a V1 LLM engine` config line
  (vLLM 0.32) — auto-detection worked. Older vLLM (0.27) printed `Detected
  ModelOpt fp8 checkpoint` / `Detected ModelOpt NVFP4 checkpoint` instead.
- `Selected CutlassFP8ScaledMMLinearKernel` (or another `...Kernel`) — the
  real accelerated kernel activated, not a silent BF16 fallback.
- `Using KV cache scaling factor 1.0` — only expected if the user chose an FP8
  KV cache.

**If the model has hybrid linear-attention layers** (Mamba/GatedDeltaNet —
check the config for `linear_attention` layer types), watch for this error
during CUDA graph capture:

```
ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (172)...
Please lower max_num_seqs to at most 172 or increase gpu_memory_utilization.
```

These architectures need a separate per-sequence "Mamba cache block" pool,
and vLLM's default `--max-num-seqs 256` can exceed what fits. The error tells
you the exact ceiling — pass `--max-num-seqs <that number or lower>` and retry.
Don't guess upfront; it depends on model size and `--gpu-memory-utilization`.

**If the model is a reasoning/"thinking" model** (emits `<think>...</think>`
before the real answer), add `--reasoning-parser <name>` (e.g. `qwen3`) so the
API response separates the trace into a `reasoning` field.
