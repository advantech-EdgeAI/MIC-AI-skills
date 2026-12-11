# Step 6: Leave a launch script with each checkpoint

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

Always finish by writing `launch_vllm.sh` into every export folder, so the user
can serve it later without rebuilding the `docker run` command. Pass it the
settings that were *verified* in Steps 4–5 (image, memory, max length, any
`VLLM_DISABLED_KERNELS` from Step 4b, the Jetson env/attention flags if they
were used), not new guesses:

```bash
python3 <skill-dir>/scripts/make_launch_script.py \
  --export-dir <host-output-dir>/<model-name>-<qformat> \
  --image <image> --port <free port from Step 4> --max-model-len <len> --gpu-memory-utilization <fraction> \
  --gpu <N> [--disabled-kernels <Step 4b value>] [--env KEY=VAL ...] [--entrypoint-override] \
  -- [--attention-backend TRITON_ATTN --trust-remote-code --reasoning-parser qwen3 --max-num-seqs <n> ...]
```

- The platform is detected the same way `kernel_sweep.py` does it: Jetson
  gets `--runtime=nvidia --gpus all` plus the memlock/stack ulimits and an
  1800s readiness timeout; x86 gets `--gpus '"device=<N>"'`.
- The script mounts *its own folder* read-only as the model, so it keeps
  working if the checkpoint is moved or copied to another machine of the same
  kind. Compile caches go to `<export-dir>/../.vllm-cache` (`--cache-dir` to
  change), which makes restarts much faster.
- It's a plain bash script the user can read and edit. Usage:
  `./launch_vllm.sh` (start, wait until ready, print the detected format,
  the GEMM kernel and a sample `curl`), `stop`, `logs`, `status`. You can
  override settings per run without editing: `PORT=8001 GPU_MEM=0.4
  MAX_LEN=8192 ./launch_vllm.sh`. It refuses to start if its container is
  already running or the port is taken, and it never uses `--rm`.
- `--entrypoint-override` is for images whose entrypoint isn't `vllm serve`
  (Step 1). `--quantization` is rejected (Step 4).
- Test it once: run it, send one request, run `./launch_vllm.sh stop`. On Thor
  this worked for the `w4a16_nvfp4` reference checkpoint (ready in 101s).
