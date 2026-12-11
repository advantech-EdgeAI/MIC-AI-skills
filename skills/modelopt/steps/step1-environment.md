# Step 1: Environment — the vLLM image plus ModelOpt

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

The host needs Docker, the NVIDIA Container Toolkit, and a driver whose `CUDA
Version` (top-right of `nvidia-smi`) is at least the image's CUDA build:
`vllm/vllm-openai:v0.32.0` is torch 2.13.0 + CUDA 13.0, so driver 580+. On an
older driver, choose an older vLLM tag built for CUDA 12.x (the verified
fallback is `v0.27.1`).

**Jetson:** the driver comes with JetPack, not from a driver package, and
can't be upgraded on its own. JetPack 7 (L4T R38+, Thor; this one reports
driver 595 / CUDA 13.2) runs CUDA 13.0 images. Orin can be on either
JetPack; go by what `/etc/nv_tegra_release` says (Step 0). On JetPack 7 it
takes the CUDA 13 images like Thor (the preflight below decides). JetPack 6
(L4T R36) is CUDA 12.6 and can't run the CUDA 13 images (`v0.32.0` or
`v0.27.1`). There, use a Jetson build of vLLM for
JetPack 6 (e.g. from `jetson-containers` / `dustynv/vllm:*-r36.*`) and check
that its torch is ≥2.8 for ModelOpt 0.45 (older ones need ModelOpt 0.43,
see Step 1b). The toolkit and `nvidia` runtime come with JetPack
(`docker info | grep -i runtimes` should list `nvidia`).

**Preflight: prove Docker can reach the GPU before anything else.** On a new
machine this is the step that usually fails:

```bash
docker info --format '{{.ServerVersion}}'            # Docker installed and usable
docker rm modelopt-preflight 2>/dev/null
docker run --name modelopt-preflight <gpu-flags> --entrypoint nvidia-smi <image> -L  # GPU visible in a container (also pulls the image, ~10GB)
```

**Jetson:** also prove the image's torch has kernels for this GPU, since
seeing the GPU isn't the same as being able to run on it, and check for
`nvcc` (it decides whether FlashInfer can be used, Step 4):

```bash
docker rm modelopt-preflight 2>/dev/null
docker run --name modelopt-preflight --runtime=nvidia --gpus all --entrypoint python3 <image> -c "
import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print('arch list:', torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16); print('matmul ok', (x @ x).float().abs().mean().item())
import shutil; print('nvcc:', shutil.which('nvcc'))"
```

Stock `vllm/vllm-openai:v0.27.1` passes this on Thor (verified 2026-10-27:
torch 2.13.0+cu130, arch list `sm_80 … sm_110 sm_120`, `nvcc` present; the
arm64 image is 33GB on disk). `v0.32.0` has not been verified on Thor, so use
`v0.27.1` there unless the 0.32.0 preflight also passes.

`no kernel image is available for execution on the device` (or an arch list
with nothing at or below the GPU's capability and no PTX) means this image
can't run here. Switch `<image>` to a Jetson build rather than patching:
on Thor, `vllm/vllm-openai:<tag>-aarch64-ubuntu2404` (v0.28.0 was used for
the Qwen3.8-27B NVFP4 reference run) or NVIDIA's
`ghcr.io/nvidia-ai-iot/vllm:*-jetson-thor` images. Check `docker images`
first: a suitable one is often already there, and they're 30GB to pull. Use
the same `<image>` for every container in this skill, and note it in the
final report.
If the preflight fails, look up the error in `references/troubleshooting.md` ("Preflight failures"). Those fixes need sudo, so ask the user to run them (with the `!` prefix). Stop here; don't continue on the host.

The same image quantizes and serves. In `v0.32.0` its torch (2.13.0) already satisfies ModelOpt's
requirement (`nvidia-modelopt==0.45.0` needs `torch>=2.8`), so only ModelOpt
and a few small packages get installed on top.

**Reuse an existing container if there is one.** An idle container running
`sleep infinity` holds no GPU memory, and it keeps the installed packages:

```bash
docker ps -a --filter name=^modelopt$ --format '{{.Names}} {{.Image}} {{.Status}} {{.Mounts}}'
docker exec modelopt python3 -c "import modelopt; print(modelopt.__version__)"
```

If it exists, uses `<image>`, has ModelOpt 0.45.0, and its mounts match
what the user confirmed (the `/workspace/out` source is the output dir they
chose, the HF cache is theirs, and a local input model is mounted at
`/workspace/model`), `docker start modelopt` and skip to Step 2. If a mount
doesn't match, recreate it (see `references/troubleshooting.md`, "Recreating the modelopt container": tell the user what is lost, and rename rather than remove a container holding unmounted state). If `nvidia-smi` inside a long-running container fails with `Failed to initialize NVML`, `docker restart modelopt`. Otherwise create it. On a shared
x86 machine use `--gpus '"device=N"'` rather than `all`; on Jetson
`<gpu-flags>` is `--runtime=nvidia --gpus all`. The image's entrypoint
is `vllm serve`, so override it:

```bash
mkdir -p <host-output-dir> <host-hf-cache-dir>
docker run -d --name modelopt <gpu-flags> --ipc=host --shm-size 2g \
  --entrypoint sleep \
  -v <host-output-dir>:/workspace/out \
  -v <host-hf-cache-dir>:/root/.cache/huggingface \
  -v <host-state-dir>/venvs:/opt/venvs \
  -v <host-state-dir>/pip-cache:/root/.cache/pip \
  -e HF_TOKEN \
  -w /workspace \
  <image> infinity
```

`<host-state-dir>` is any host folder that outlives containers (e.g. next to
the output dir). Mounting the pip cache means a recreated container
reinstalls ModelOpt from local wheels in minutes instead of re-downloading
~350MB from PyPI. The cache only works while it is owned by root: if the
host user created the folder, pip prints `The directory '/root/.cache/pip' ...
is not owned ... The cache has been disabled` and downloads everything again.
The install command below chowns it first; don't chown it back to the host user.

**Jetson:** add `--ulimit memlock=-1 --ulimit stack=67108864` (pinned
host memory is the GPU's memory here). Jetson images built on
`jetson-containers` may use a different entrypoint or have no `vllm serve`
entrypoint at all; check `docker inspect <image> --format
'{{json .Config.Entrypoint}}'` and pass `--entrypoint ""` plus an explicit
`vllm serve …` in Step 4 when it isn't `vllm serve`.

If the input model is a local checkpoint, also add
`-v <host-model-dir>:/workspace/model:ro`. `HF_TOKEN` is passed through from
the host environment and is only needed for gated repos (a token file in the
mounted cache is picked up automatically). Use the resolved real path for the
cache if `~/.cache/huggingface` is a symlink (`readlink -f`).

Install ModelOpt and the calibration extras only. **Don't** reinstall torch,
torchvision or transformers: the image's versions match each other, and
replacing any of them starts a multi-GB download or an ABI mismatch. Dry-run
first:

```bash
docker exec modelopt bash -lc '
chown root:root /root/.cache/pip   # pip running as root ignores a cache it does not own
pip install --dry-run nvidia-modelopt==0.45.0 accelerate datasets hf_transfer 2>&1 | grep "Would install"
# must not list torch / torchvision / nvidia-cudnn / nvidia-cublas. A small
# nvidia-nccl-cu13 downgrade (2.30.7 -> 2.29.7) is expected and harmless for
# calibration (x86); it is one reason serving uses a fresh container. On a
# Jetson image whose torch is a custom build (version like 2.x.0a0+nv…), a
# dry-run listing torch means pip would replace it with a PyPI wheel that has
# no Jetson kernels: stop and pin a ModelOpt version that accepts that torch.
# Slow (see the timing note below): start the Step 5 BF16 baseline meanwhile.
pip install -q --retries 10 --timeout 30 nvidia-modelopt==0.45.0 accelerate datasets hf_transfer
command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git)
git clone -q --depth 1 --branch 0.45.0 https://github.com/NVIDIA/Model-Optimizer.git /opt/Model-Optimizer
grep -v "^flash-attn" /opt/Model-Optimizer/examples/llm_ptq/requirements.txt > /tmp/reqs.txt
pip install -q --retries 10 --timeout 30 -r /tmp/reqs.txt
python3 -c "import torch, modelopt, transformers; print(torch.__version__, modelopt.__version__, transformers.__version__)"'
```

Expect 3–40 minutes depending on PyPI speed. Run it in the background and do the Step 5 BF16 baseline meanwhile in its own `vllm-serve` container; **stop that server (`docker stop vllm-serve`) before Step 3**. Clone the Model-Optimizer repo at the tag matching the installed `nvidia-modelopt`. `flash-attn` is skipped on purpose; `hf_ptq.py` gets `--attn_implementation sdpa`. `accelerate` is listed because `hf_ptq.py` imports it but `llm_ptq/requirements.txt` doesn't, and not every image ships it (`ModuleNotFoundError: No module named 'accelerate'` otherwise). Import warnings (`Failed to import modelopt vllm plugin`, `transformers X is not tested`) are harmless. If the install stalls or you need to know why this image is used, see `references/troubleshooting.md` ("Slow or stalled ModelOpt installs").
