---
name: modelopt
description: Quantize an LLM or VLM checkpoint with NVIDIA's Model Optimizer (ModelOpt) and serve it with vLLM, end to end, verifying speed and accuracy against BF16. Use this whenever the user asks to quantize, compress, shrink, or speed up a model (e.g. "quantize this model to FP8", "make this smaller for a 48GB card", "try INT4 on this checkpoint"), mentions ModelOpt/modelopt/mtq/hf_ptq, or wants a precision/throughput/accuracy comparison across BF16/FP8/INT4/NVFP4 variants of the same model. Works on x86-64 Ubuntu workstations/servers with discrete GPUs and on NVIDIA Jetson (AGX Thor, AGX Orin; aarch64, unified memory). Everything runs inside a Docker container from the vllm/vllm-openai image, never in the host's Python. Also trigger if the user reports a quantized model behaving strangely (garbage output, huge perplexity) or a vLLM serving error mentioning "modelopt", "quant_algo", or a quantization ValidationError. For turning the quantized checkpoint into a TensorRT engine afterwards, hand off to the totrt skill.
version: 0.1.0
metadata:
  tags: [jetson, thor, orin, quantization, modelopt, vllm]
  languages: [python, bash]
---

# ModelOpt quantization (serve with vLLM)

This skill quantizes a model with NVIDIA Model Optimizer's post-training
quantization (PTQ) and gets it serving through vLLM — not just exported. Every
pitfall below was hit and root-caused on real runs (a 27B hybrid-attention VLM
and a 3B LLM on RTX 6000 Ada, and the same 27B VLM on a Jetson AGX Thor), so
skip straight to them rather than rediscovering them.

**Two platforms, one workflow.** The steps are the same on an x86-64 Ubuntu
machine with discrete GPUs and on a Jetson. Step 0 decides which one you're
on, and the differences are confined to a few places, marked **Jetson:**
below. Wherever a command shows `<gpu-flags>` or `<image>`, fill them in from
Step 0 / Step 1:

| | x86-64 Ubuntu, discrete GPU | Jetson (Thor / Orin) |
|---|---|---|
| `<gpu-flags>` | `--gpus '"device=<N>"'` (or `--gpus all`) | `--runtime=nvidia --gpus all` (one integrated GPU, no index) |
| `<image>` | `vllm/vllm-openai:v0.32.0` | `v0.32.0` if Step 1's preflight passes, otherwise the verified `v0.27.1` or a Jetson build (Step 1) |
| GPU memory | separate VRAM per card (`nvidia-smi`) | one LPDDR pool shared with the CPU and OS (`free -g`); `nvidia-smi` shows `N/A` |
| FlashInfer | works | works if the image has `nvcc` (stock `v0.27.1` does); some Jetson builds don't, and then FlashInfer kernels must be disabled (Step 4) |
| Speed reference | driver/clocks fixed | power mode matters: check `nvpmodel -q` before benchmarking (Step 5) |

Version set used for the 2026-10-28 x86 run: `vllm/vllm-openai:v0.32.0`,
torch 2.13.0+cu130, transformers 5.19.0, `nvidia-modelopt==0.45.0`. The
reference sweeps at the end of this skill were measured on `v0.27.1`; keep
that label rather than retroactively attributing them to 0.32.

The output is a quantized Hugging Face–format checkpoint. It's the main
artifact: vLLM serves it directly, and the `totrt` skill can turn it into a
TensorRT engine later. Quantization and engine building are deliberately
separate: the checkpoint is mostly hardware-neutral, while an engine is tied
to one GPU type and TensorRT Edge-LLM version.

Bundled: `scripts/bench.py` (throughput) and `scripts/ppl.py` (perplexity),
both against a running server (Step 5), and `scripts/kernel_sweep.py`, which
benchmarks every vLLM GEMM kernel that can run the checkpoint (Step 4b), and
`scripts/make_launch_script.py`, which writes a ready-to-run `launch_vllm.sh`
into each export (Step 6), `scripts/fix_vlm_keys.py`, which repairs a VLM
export whose vision-tower keys lost a nesting level (Step 3), and
`scripts/int8_sq_to_compressed_tensors.py` +
`scripts/int4_awq_to_compressed_tensors.py`, which convert INT8 SmoothQuant /
INT4 AWQ exports into the compressed-tensors format vLLM can serve (Step 3c).

Read a `references/` file only when its case comes up:

| File | When |
|---|---|
| `references/troubleshooting.md` | preflight fails, recreating the container, slow installs, download sizing, embedding models |
| `references/custom-models.md` | Step 1b: the model needs its own code or package versions |
| `references/vlm.md` | the model has a vision tower (Steps 3 and 5) |
| `references/vla-quantization.md` | Step 3b: VLAs and other models `hf_ptq.py` can't load |
| `references/int-conversion.md` | Step 3c: what the INT8/INT4 converters do |
| `references/reference-results.md` | measured sweeps and BF16/FP8/NVFP4 comparisons to quote or sanity-check against |

**Everything runs in Docker, never on the host.** Quantization (`hf_ptq.py`,
`mtq.quantize()`) runs in the `modelopt` container and serving runs in a
`vllm-serve` container, both from the same vLLM image (`<image>`, Step 1). The
host only runs read-only checks (`nvidia-smi`, `df`, `ss`, and on Jetson
`free`, `tegrastats`, `nvpmodel -q`), `docker`, `curl`,
and the bundled measurement scripts, which are just HTTP clients. Don't
`pip install` ModelOpt, torch, vLLM or transformers into the host's Python or a
host venv, and don't run `hf_ptq.py` on the host. This still applies if the
host already has some of these packages, or if a host install looks quicker.
If the model needs package versions that conflict with the image, put them in
a uv venv *inside* the container (Step 1b). Don't change the image's own
Python, and never install on the host. The reasons:

- The verified combination of torch, transformers, ModelOpt and vLLM exists
  only in this image. A host install picks up whatever torch and CUDA happen to
  be there. Earlier attempts outside the image hit torch re-downloads, numpy
  ABI breaks and `torchvision::nms` errors.
- The same pinned image gives the same results on every machine.
- Host package installs can break other users' and projects' environments.

If Docker can't be used (not installed, `permission denied` on the Docker
socket, or no GPU inside containers), **stop and tell the user** what's
missing and how to fix it (Step 1's preflight). Don't quietly fall back to the
host. Only run on the host if the user explicitly asks for it after hearing
this.

**No `docker run --rm`.** Give every container a fixed name (`modelopt`,
`vllm-serve`, `modelopt-preflight`, `modelopt-bench`, `kernel-sweep-<kernel>`,
`kernel-sweep-list`, and `vllm-<export-name>` from Step 6's `launch_vllm.sh`) and leave it in place when it exits. When done with a
server, `docker stop` it rather than removing it. With `--rm`, a
failed run takes its logs and filesystem with it, so there's nothing left to
debug with. A stopped container holds no GPU memory; inspect it with
`docker logs <name>`. Before reusing a name, run
`docker rm <name> 2>/dev/null` (add `-f` only for one of these skill-owned
names that is still running). Never remove containers with other names; on a
shared machine they belong to someone else.

**Default to running the whole thing end to end** — quantize, serve, sweep the
GEMM kernels, measure — without pausing between stages to ask
"should I proceed?". Only stop for a genuine fork in the road, like a qformat
that turns out unsupported by vLLM (see Step 2).

**Show progress as a text bar.** After each major stage, print a compact
checkpoint plus a stage table, e.g.:

```
[■■■■□□□□□□]  4/10  Pulling vLLM 0.32.0 image (model downloaded ✓)
```

| # | Stage | Status |
|---|---|---|
| 1 | Hardware check | ✅ |
| 2 | Input confirmation | ✅ |
| ... | ... | ⏳ running / pending |

Claude Code has no UI progress bar, so this is the replacement: it keeps a
long run legible, makes a stall obvious, and shows which fallback is active.
Update it at stage boundaries (download, container/preflight, quantization
start and finish, export validation, each serve, each measurement, kernel
sweep, launch script), not after every command. Use `✅ / ⏳ / ❌ / pending`
and a 10-cell bar sized to the number of stages in this run — the skill's
standard stages are Step 0, input confirmation, Step 1, Step 1b, Step 2,
Step 3 (or 3b), export sanity, Step 4, Step 4b, Step 5, Step 6. For a model
outside the verified path (e.g. an embedding/pooling model or a brand-new
architecture), add its extra steps to the table rather than padding the count.

## Workflow

Do the steps in this order. Read each step's file when you reach it; it holds the commands and the pitfalls for that step.

| # | Step | File |
|---|---|---|
| 0 | Check what the GPU accelerates (read-only, do it first) | `steps/step0-gpu.md` |
| – | Confirm the inputs with the user, in one round | `steps/inputs.md` |
| 1 | Environment: preflight, `modelopt` container, ModelOpt install | `steps/step1-environment.md` |
| 1b | Model code and vLLM support check | `steps/step1b-model-code.md` |
| 2 | Pick the qformat and check it against vLLM | `steps/step2-qformat.md` |
| 3 | Quantize with `hf_ptq.py`, offline; export checks (3b: fallback for VLAs) | `steps/step3-quantize.md` |
| 3c | INT8/INT4 only: convert to compressed-tensors | `steps/step3c-int-convert.md` |
| 4 | Serve with vLLM | `steps/step4-serve.md` |
| 4b | Sweep the GEMM kernels | `steps/step4b-kernel-sweep.md` |
| 5 | Verify accuracy and speed against BF16 | `steps/step5-verify.md` |
| 6 | Write `launch_vllm.sh` into each export | `steps/step6-launch-script.md` |

## Finishing

Report the export path on the host (after Step 3c, the serving artifact is the
converted `-ct` dir — report both), the `launch_vllm.sh` path (one line on how
to start and stop it), the comparison table against BF16, which
vLLM kernel to use, the platform (and on Jetson the image and power mode), and
anything that couldn't be verified. If the user wants
a TensorRT engine, the next step is `/totrt <host-output-dir>/<model-name>-<qformat>`.
For INT8/INT4 Edge-LLM engines, `/totrt` quantizes again from the BF16 model with
`trtedge quantize`, so give it the original model path instead of this export.
If anything was downloaded inside a container, run
`docker exec modelopt chown -R $(id -u):$(id -g) /root/.cache/huggingface` so
the shared HF cache stays the user's. Leave the `modelopt` container running (idle) for next time and stop the
serving container (`docker stop vllm-serve`, or `./launch_vllm.sh stop`); don't
remove it, per the no-`--rm` rule above.
