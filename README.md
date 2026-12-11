# MIC-AI-skills

Skill collection for Advantech MIC-AI hardware platforms.

Agent skills are instructions plus helper scripts that a coding agent (Claude Code, Codex, Cursor or a compatible agent) follows to carry out a workflow.

## Included Skills

| Skill | What it helps you do |
|---|---|
| [modelopt](skills/modelopt/SKILL.md) | Quantize an LLM or VLM with NVIDIA Model Optimizer, serve it with vLLM, and compare speed and accuracy against BF16. |
| [totrt](skills/totrt/SKILL.md) | Build TensorRT engines with TensorRT Edge-LLM, and tune kernels for short and long prefill. |

Both cover Jetson AGX Thor, Jetson AGX Orin and x86-64 discrete GPUs. Results in the skills name the device they were measured on. `totrt` was verified on AGX Thor and x86-64; Orin is not measured yet.

## Prerequisites

Install these on the host before using a skill. Python packages (ModelOpt, vLLM, torch, transformers, `tensorrt-edgellm`) are installed inside Docker containers by the skills, so do not install them on the host.

| Requirement | `modelopt` | `totrt` | Notes |
|---|---|---|---|
| NVIDIA GPU + driver | required | required | x86-64: driver 580+ for the default `vllm/vllm-openai:v0.32.0` (CUDA 13.0). Older drivers need an older vLLM tag. |
| JetPack (Jetson only) | required | required | JetPack 7 (L4T R38+) for AGX Thor. AGX Orin works with whichever JetPack is installed: JetPack 6 (L4T R36, CUDA 12.6) or JetPack 7 (CUDA 13); check `/etc/nv_tegra_release`. The driver comes with JetPack. |
| Docker Engine | required | required | Your user must be in the `docker` group (`sudo usermod -aG docker $USER`, then log in again). |
| NVIDIA Container Toolkit | required | required | Register it with `sudo nvidia-ctk runtime configure --runtime=docker`. Comes with JetPack on Jetson. |
| Hugging Face token | optional | optional | Set `HF_TOKEN` in the environment only for gated or private models. |
| Free disk space | required | required | About 2 bytes/param for BF16 weights plus the export. vLLM images are 10-33 GB each. On Jetson, put weights and Docker's image store on NVMe or an SSD, not the root partition. |
| `curl` | required | - | Used for the server checks and the bundled benchmark scripts. |
| TensorRT, with `trtexec` and Python bindings | - | required | Installed on the host, not in a container. Used to build the Edge-LLM runtime, run `trtexec` and the profiling scripts. Jetson: provided by JetPack; check with `dpkg -l \| grep nvinfer`, and install `nvidia-jetpack` if missing. x86-64: install it yourself. ONNX export runs in a container and does not need it. |
| CMake, `make`, a C++ toolchain, `git` | - | required | Used to build the TensorRT Edge-LLM runtime (`llm_build`, `llm_inference`) on the target device. |
| CUDA Toolkit (`nvcc`) | - | required | Used for the Edge-LLM build. The version must match the `-DCUDA_CTK_VERSION` in `totrt`. |
| Python 3 on the host | scripts only | scripts only | `modelopt` scripts that talk to the server need `requests`/`aiohttp`. `totrt` profiling scripts need `tensorrt`, `numpy` and `onnx`. |

`totrt` builds engines on the device that will run them. If that device is not the machine you work on, `totrt` hands over the ONNX files and the exact build commands instead.

## Installation

```bash
git clone https://github.com/advantech-EdgeAI/MIC-AI-skills.git
cd MIC-AI-skills
./install.sh
```

By default this symlinks every skill into the user-level skill directories of Claude Code, Codex and Cursor. Options:

```bash
./install.sh --targets claude   # one agent only
./install.sh --copy             # copy instead of symlink
./install.sh --force            # back up and replace existing skills of the same name
```

Restart the agent session afterwards.

## Usage

Ask the agent in plain language, or name the skill:

```text
/modelopt quantize Qwen/Qwen2.5-3B-Instruct to FP8
/totrt build a TensorRT engine from <checkpoint>
```

## Repository Layout

```text
MIC-AI-skills/
├── README.md
├── install.sh
└── skills/
    ├── modelopt/
    │   ├── SKILL.md
    │   ├── steps/
    │   ├── references/
    │   └── scripts/
    └── totrt/
        ├── SKILL.md
        ├── patches/
        ├── references/
        └── scripts/
```

To add a skill, create `skills/<skill-name>/SKILL.md` with `name` and `description` frontmatter, put helpers in `scripts/`, per-step instructions in `steps/` and long documents in `references/`, then add a row to the table above.
