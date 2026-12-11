# modelopt: troubleshooting and background

Moved from `SKILL.md`; step numbers refer to it.

## Sizing a download from its stored dtype

Size from the stored dtype, not the parameter count: read `torch_dtype` /
`dtype` in `config.json` (for a VLM it's often only under `text_config`, as
in Cosmos-Reason2). The summed size of the `*.safetensors` files is
authoritative: when the top-level and `text_config` dtypes disagree (PaliGemma's
`bfloat16` branch says `float32` in `text_config` but is 5.5GB of BF16), trust
the file sizes. Some repos store FP32 on `main` (4 bytes/param,
twice the BF16 size) and publish BF16 on a `bfloat16` branch, e.g.
`google/paligemma-3b-pt-224` (11.7GB FP32 on `main`, 5.5GB on `bfloat16`).
Download that branch (`hf download <repo> --revision bfloat16`) and use its
snapshot path. Also check that a model that "is cached" really has its
weights: a snapshot with only tokenizer/config files is not a download
(`ls <snapshot>/*.safetensors`).

## Preflight failures

| Failure | Cause | What to tell the user |
|---|---|---|
| `docker: command not found` | No Docker | Install Docker Engine and the NVIDIA Container Toolkit. |
| `permission denied ... docker.sock` | User isn't in the `docker` group | `sudo usermod -aG docker $USER`, then log out and back in (or run `newgrp docker`). |
| `could not select device driver "" with capabilities: [[gpu]]` | No NVIDIA Container Toolkit | Install `nvidia-container-toolkit`, run `sudo nvidia-ctk runtime configure --runtime=docker`, then restart Docker. On Jetson it ships with JetPack (`sudo apt install nvidia-container`), and `--runtime=nvidia` needs the same `nvidia-ctk` step. |
| `unknown or invalid runtime name: nvidia` | Jetson: runtime not registered with Docker | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`. |
| `CUDA driver version is insufficient` / `forward compatibility` | Driver older than the image's CUDA | x86: use an older vLLM tag built for CUDA 12.x, or upgrade the driver. Jetson: use an image built for the installed JetPack (above). |
| `exec format error` | Image for the wrong CPU architecture (an amd64-only tag on Jetson) | Use a multi-arch or `-aarch64` tag. |
| `no kernel image is available for execution on the device` | Jetson: image's torch not built for this GPU | Use a Jetson build (above). |

These fixes need sudo, so ask the user to run them (with the `!` prefix) and
don't try to work around them. If the preflight fails, stop here. Don't
continue on the host (see the top of `SKILL.md`).

## Recreating the modelopt container

If a mount of the existing `modelopt` container doesn't match, Docker can't change it on an existing container. Remove the
container and create it again with the Step 1 command. Anything installed only
inside it is lost (ModelOpt reinstalls in minutes; a Step 1b uv venv
rebuilds from scratch unless `/opt/venvs` was mounted), so tell the user that
before removing it. If it holds anything not on a mount (a Step 1b venv under
`/opt/venvs`, cloned repos under `/opt/src`), or the user can't be asked,
don't remove it: `docker stop modelopt && docker rename modelopt
modelopt-old-<date>` keeps it intact, and the user can delete it later. Mount
a host directory at `/opt/venvs` on the new container so this doesn't repeat,
and a host pip cache at `/root/.cache/pip`. If the old container had no
mounted pip cache, seed the new one before installing:
`docker cp modelopt-old-<date>:/root/.cache/pip - | docker cp - modelopt:/root/.cache/`
(on a ~55KB/s PyPI day this turned a 28+ minute install into 5 minutes), then
`docker exec modelopt chown -R root:root /root/.cache/pip` (pip running as
root disables a cache it doesn't own, so don't hand it to the host user). If the old container's `/opt/Model-Optimizer` is at the same
tag (`docker exec modelopt-old-<date> git -C /opt/Model-Optimizer describe --tags`),
copy it too instead of cloning: `docker cp modelopt-old-<date>:/opt/Model-Optimizer - | docker cp - modelopt:/opt/`
(the clone took 7 of 9 install minutes on a slow-GitHub day). Never write the export to the old mount because it's
already there. A container that has been up for
days can lose the GPU: `nvidia-smi` inside it fails with `Failed to initialize
NVML: Unknown Error` and torch reports no CUDA. This happens when the host
reloads systemd/cgroups. `docker restart modelopt` fixes it and keeps
everything installed in the container.

## Slow or stalled ModelOpt installs

Expect 3–40 minutes depending on PyPI speed (17 and 38 minutes measured on
different days). Run it in the background and do the Step 5 BF16 baseline
serves and measurements in the meantime, in their own `vllm-serve` container
(PyPI ran at ~900KB/s on one day). **Stop that server (`docker stop vllm-serve`)
before Step 3**: at `--gpu-memory-utilization 0.8` it holds ~38GB of a 48GB
card, leaving too little to load the BF16 model and calibrate. Clone the Model-Optimizer repo at the tag matching
the installed `nvidia-modelopt` (mismatched tags can mean different CLI args or
missing exclusion logic). `flash-attn` is skipped because its pin forces a 10+
minute source build that does nothing for calibration; `hf_ptq.py` gets
`--attn_implementation sdpa` instead. Two warnings at import are expected and
harmless: `Failed to import modelopt vllm plugin` and `transformers X is not
tested with current version of modelopt`. `hf_ptq.py`'s `Unknown model type
<Arch>. Continue exporting...` (seen on LFM2) is harmless too.

**Stall rule:** if the first `pip install` (or the `git clone`) is still running after ~15 minutes,
check throughput with `docker exec modelopt cat /proc/net/dev` twice a minute
apart. Below ~100KB/s it will take over an hour; seed the pip cache from an
older container (pip cache, Model-Optimizer clone) as above instead of waiting.

Older setups this replaces, and why: `nvcr.io/nvidia/pytorch:25.01-py3` has a
torch too old for current ModelOpt (pip then downloads ~3GB of torch from PyPI),
a dead `pypi.ngc.nvidia.com` index baked into `/usr/pip.conf`, and an alpha
torchvision that crashes under `transformers>=5`. A venv reusing an older
image's torch via `--system-site-packages` breaks (new torch pulled anyway, or
numpy/torchvision ABI errors). That's why Step 1b's venvs are fully isolated. The TensorRT-LLM image pins ModelOpt to 0.37
(no `w4a16_nvfp4`, Hub-only calibration data), which is why quantization
doesn't happen there.

## Embedding / pooling models

**Embedding / pooling models (verified on EmbeddingGemma-2, v0.32.0).**
Use `--runner pooling`; 0.32 derives `embed` from the model config, so there
is no `--task` flag. Two Ada-specific workarounds are needed for encoder-only
models with wide heads:

- v0.32's Triton prefill kernel can request more shared memory than Ada has
  (101,376 B; it asked for 163,840 B at `BLOCK=128`). Upstream added a
  block-size fitting fix, but no released image contains it, so mount a
  patched `vllm/v1/attention/ops/triton_prefill_attention.py` that halves
  `BLOCK` until `element_size * BLOCK * (2 * head_dim + BLOCK)` fits.
- Marlin's FP8 kernel crashes on this model's custom linear classes
  (`QKVParallelLinear` has no `orig_dtype`). Set
  `VLLM_DISABLED_KERNELS=MarlinFP8ScaledMMLinearKernel`; Humming then handles
  WFP8A16 and quality was unchanged (STS Pearson 0.8861 → 0.8855).

Verify with `/v1/embeddings` and an STS correlation, not perplexity.
