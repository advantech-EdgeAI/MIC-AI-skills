# Field notes

Dated observations from specific machines, kept here so the steps only carry
the rules. Each note names the rule it backs. They describe one machine on one
day: use them for scale, not as guarantees.

## Versions verified

- **x86, 2026-10-28:** `vllm/vllm-openai:v0.32.0`, torch 2.13.0+cu130,
  transformers 5.19.0, `nvidia-modelopt==0.45.0`. The reference sweeps in
  [reference-results.md](reference-results.md) were measured on `v0.27.1`;
  keep that label rather than attributing them to 0.32.
- **Jetson AGX Thor, 2026-10-27:** stock `vllm/vllm-openai:v0.27.1` passed the
  Step 1 preflight: torch 2.13.0+cu130, arch list `sm_80 … sm_110 sm_120`,
  `nvcc` present; the arm64 image is 33GB on disk. `v0.32.0` was not checked on
  Thor. (Backs: Step 1, "use the version that passed the preflight".)

## Memory bandwidth

- Thor's LPDDR5X is 273GB/s peak; a device memcpy measured ~120GB/s on one
  AGX Thor. (Backs: Step 0, 4-bit pays off more on Jetson.)

## Model support

- LiquidAI LFM3 on vLLM 0.32 failed with `Layer 0 (conv) does not dispatch
  through the Transformers attention interface`; it was not on vLLM `main`
  either as of 2026-10-29. (Backs: Step 1b, serve BF16 first.)

## Install and download times

- Full ModelOpt install: 17 and 38 minutes on two different days, set by PyPI
  speed. PyPI ran at ~900KB/s on one day and ~55KB/s on another.
- Seeding the pip cache from an older container turned a 28+ minute install
  into 5 minutes on the ~55KB/s day. Copying the Model-Optimizer clone saved 7
  of 9 install minutes on a slow-GitHub day. (Backs: troubleshooting.md, seed
  caches from the old container.)
- A host venv for the Step 5 measurement clients took over 30 minutes on a
  Jetson on a slow PyPI day, and the first attempt failed. (Backs: Step 5, run
  the clients inside the `modelopt` container.)
