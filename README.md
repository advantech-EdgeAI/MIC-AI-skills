# MIC-AI-skills

Skill collection for Advantech MIC-AI hardware platforms.

Agent skills are instructions plus helper scripts that a coding agent (Claude Code, Codex, Cursor or a compatible agent) follows to carry out a workflow.

## Included Skills

| Skill | What it helps you do |
|---|---|
| [modelopt](skills/modelopt/SKILL.md) | Quantize an LLM or VLM with NVIDIA Model Optimizer, serve it with vLLM, and compare speed and accuracy against BF16. |
| [totrt](skills/totrt/SKILL.md) | Build TensorRT engines with TensorRT Edge-LLM, and tune kernels for short and long prefill. |

Both cover Jetson AGX Thor, Jetson AGX Orin and x86-64 discrete GPUs. Results in the skills name the device they were measured on. `totrt` was verified only on AGX Thor; Orin and x86 are not measured yet.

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

`modelopt` needs Docker and the NVIDIA Container Toolkit. `totrt` also needs TensorRT on the target device.

## Repository Layout

```text
MIC-AI-skills/
├── README.md
├── install.sh
└── skills/
    ├── modelopt/
    │   ├── SKILL.md
    │   └── scripts/
    └── totrt/
        ├── SKILL.md
        ├── patches/
        ├── references/
        └── scripts/
```

To add a skill, create `skills/<skill-name>/SKILL.md` with `name` and `description` frontmatter, put helpers in `scripts/` and long documents in `references/`, then add a row to the table above.
