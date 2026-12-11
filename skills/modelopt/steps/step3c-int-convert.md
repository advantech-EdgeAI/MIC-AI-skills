# Step 3c: Convert an INT8/INT4 export so vLLM can load it

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

Only for `int8_sq` / `int8_weight_only` / `int4_awq` exports that will be
served by vLLM. FP8/NVFP4 exports load natively — skip this step for them.
The ModelOpt loader rejects the INT `quant_algo`s (Step 2's trap), but vLLM's
*compressed-tensors* loader takes the same math; the bundled converter rewrites
the export into a `compressed-tensors` checkpoint that serves from Step 4 on
with **no `--quantization` flag** (auto-detected from the rewritten
`config.json`), and Steps 4/4b/5/6 proceed unchanged against the converted dir:

```bash
docker cp <skill-dir>/scripts/int8_sq_to_compressed_tensors.py modelopt:/workspace/
docker exec modelopt python3 /workspace/int8_sq_to_compressed_tensors.py \
  /workspace/out/<model>-int8_sq /workspace/out/<model>-int8_sq-ct
# or, for INT4 AWQ:
docker cp <skill-dir>/scripts/int4_awq_to_compressed_tensors.py modelopt:/workspace/
docker exec modelopt python3 /workspace/int4_awq_to_compressed_tensors.py \
  /workspace/out/<model>-int4_awq /workspace/out/<model>-int4_awq-ct
```

The output dir must not exist; both scripts run in the `modelopt` container
(needs CUDA for speed) and take minutes, not hours — no calibration, pure
repacking. What they do, and why:

The conversion requantizes (double quantization), so always run the Step 5 perplexity check against BF16. Details: `references/int-conversion.md`. Afterwards run Step 3's chown/chmod on the `-ct` dir too: the converter writes it as root.

**Jetson Thor:** the vLLM image's CUTLASS INT8 kernel has no sm_110 build and
kernel selection dies instead of falling back — add
`-e VLLM_DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel` to the Step 4
`docker run` (Triton handles INT8 fine on Thor).

INT4-CT has not been served end to end yet: check for the Marlin kernel line and watch Step 5's perplexity closely.
