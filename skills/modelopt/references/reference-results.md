# modelopt: reference results

Moved from `SKILL.md`; step numbers refer to it.

## Kernel sweeps

**Reference sweeps** (vLLM 0.27.1, RTX 6000 Ada, same GPU and session within
each table):

FP8, Qwen2.5-3B (BF16 KV cache):

| Kernel | tok/s (1 / 8 concurrent) | Perplexity | Note |
|---|---|---|---|
| CUTLASS (default) | 161 / 1340 | 4.18 | |
| **PerTensorTorch** (`torch._scaled_mm`, cuBLASLt) | **177 / 1448** | 4.17 | winner: `VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel` |
| Humming | 173 / 1439 | 4.14 | weight-only (BF16 activations), not recommended |
| FlashInfer | — | — | needs compute capability 10.0+ (FlashInfer *attention* still runs) |
| ChannelWiseTorch | — | — | needs per-channel scales (`fp8_pc_pt` export) |
| FP8 Marlin | — | — | weight-only fallback for GPUs without FP8; on v0.27.1 skipped unless `VLLM_TEST_FORCE_FP8_MARLIN=1`. On v0.32.0 it runs in the sweep but is flagged weight-only; don't pick it |

NVFP4, Qwen3-4B (FP8 KV cache):

| Kernel | tok/s (1 / 8 concurrent) | Perplexity | Note |
|---|---|---|---|
| **Marlin (default)** | **213 / 1601** | 5.69 | weight-only FP4, BF16 math; keep the default |
| Humming | 207 / 1565 | 5.69 | |
| Emulation | 70 / 530 | 5.86 | generic fallback, slow and less accurate |
| FlashInfer TensorRT-LLM, FlashInfer cuDNN | — | — | pass vLLM's check, then crash: `Invalid backend: 89`; `No compiled nvfp4 quantization kernel for SM 89` |
| CUTLASS, FlashInfer CUTLASS, FlashInfer CuteDsl | — | — | need compute capability 10.x |
| FBGEMM | — | — | `fbgemm_gpu required` (not in the image) |

Every kernel that does real FP4 math (FP4 activations too) needs Blackwell,
so on Ada (and Orin) NVFP4 is always weight-only. Note the TensorRT-LLM and
cuDNN rows: passing `is_supported()` doesn't guarantee a kernel runs, which is
why the sweep actually starts a server for each candidate.

NVFP4 (W4A4), Qwen2.5-1.5B-Instruct, **Jetson AGX Thor** (vLLM 0.27.1 stock
image, 120W mode, BF16 KV cache, Triton attention, wikitext-2 perplexity):

| Kernel | tok/s (1 / 8 concurrent) | Perplexity | Note |
|---|---|---|---|
| FlashInfer CUTLASS (default) | 142.7 / 1064 | 14.52 | real FP4 |
| **FlashInfer cuDNN** | **146.9 / 1071** | 14.51 | sweep's pick, but within ~1% of the default: noise level, keep the default |
| CUTLASS (vLLM) | 141.2 / 1048 | 14.51 | real FP4; the fallback when FlashInfer is unusable |
| Marlin | 138.9 / 1032 | 13.48 | weight-only (BF16 activations): better perplexity, not FP4 compute |
| Emulation | 37.8 / 294 | 14.51 | |
| FlashInfer TensorRT-LLM | — | — | `mm_fp4 does not support backend 'trtllm' with capability 110` |
| Humming | — | — | `KeyError: 110` (no sm_110 entry) |
| FlashInfer CuteDsl, FBGEMM | — | — | need sm_10x / `fbgemm_gpu` |

## Reference results (Qwen2.5-3B-Instruct, 1x RTX 6000 Ada, uncontended GPU)

| Variant | Perplexity | vLLM tok/s (1 / 8 concurrent) |
|---|---|---|
| BF16 | 4.10 | 115 / 899 |
| FP8, BF16 KV cache, CUTLASS kernel | 4.18 | 161 / 1340 |
| FP8, BF16 KV cache, PerTensorTorch kernel | 4.18 | 177 / 1448 |
| FP8 + FP8 KV cache | 4.46 | (measured on a shared GPU only) |
| Same FP8 checkpoint as a TensorRT engine (`/totrt`) | — | 193 / 1395 |

Qwen3-4B-Instruct-2507, same GPU and session, max length 32K:

| Variant | Size | Weights in GPU | Perplexity | vLLM tok/s (1 / 8 concurrent) |
|---|---|---|---|---|
| BF16 | 7.6 GB | 8.6 GiB | 5.41 | 95 / 726 |
| NVFP4 (Marlin, weight-only on Ada) + FP8 KV cache | 2.7 GB | 3.1 GiB | 5.69 (+5.2%) | 208 / 1578 |

Qwen3.8-27B (hybrid-attention VLM) on Jetson AGX Thor, from an
earlier NVFP4 run (ModelOpt 0.46, vLLM 0.28, gsm8k 5-shot strict):

| Variant | Size | gsm8k | Notes |
|---|---|---|---|
| BF16 | 52 GB | 92.6% | |
| `w4a16_nvfp4` (Marlin) | 26 GB | 92.6% | BF16 KV cache |
| `nvfp4` W4A4 (CUTLASS FP4), 512 calib samples | 26 GB | 84.2% | FP8 KV cache, ~2x KV headroom |

Qwen2.5-1.5B-Instruct, **Jetson AGX Thor** (stock `vllm/vllm-openai:v0.27.1`,
120W mode, BF16 KV cache, Triton attention, max length 4096, 512 wikitext-2
calibration samples, perplexity on 64 wikitext-2 test chunks; verified
end to end 2026-10-27):

| Variant | Size | Perplexity | vLLM tok/s (1 / 8 concurrent) | Kernel |
|---|---|---|---|---|
| BF16 | 3.1 GB | 12.49 | 71 / 537 | |
| `fp8` | 1.7 GB | 12.68 (+1.5%) | 111 / 824 | FlashInferFP8ScaledMM (default) |
| `w4a16_nvfp4` (weight-only FP4) | 1.2 GB | 13.49 (+8%) | 140 / 1029 | Marlin (the only one vLLM uses for it) |
| `nvfp4` (W4A4, real FP4) | 1.2 GB | 14.51 (+16%) | 142 / 1064 | FlashInferCutlassNvFp4 (default) |

On Thor `w4a16_nvfp4` is about as fast as W4A4 (decode is bandwidth-bound,
and both read the same 4-bit weights) at half the accuracy cost. So it's the
right default, and W4A4's real FP4 math only pays off when prefill or large
batches make the GEMMs compute-bound. `w4a16_nvfp4` needs no calibration data
(its scales come from the weights; the export has no `input_scale`), while
`fp8` and `nvfp4` calibrate their activation scales on `--dataset`.

Each `hf_ptq.py` run took ~3 minutes on Thor, including model load.

An FP8 export that isn't clearly faster than BF16 on the same GPU, or whose
perplexity is far off BF16, is worth investigating before reporting.
