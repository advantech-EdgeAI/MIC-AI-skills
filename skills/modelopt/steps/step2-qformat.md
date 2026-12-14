# Step 2: Pick the qformat the user chose, and check it against vLLM

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

List the formats this ModelOpt version actually has rather than guessing from
memory — the preset names shift between releases:

```bash
docker exec modelopt python3 -c "from modelopt.recipe.presets import QUANT_CFG_CHOICES; print(sorted(QUANT_CFG_CHOICES))"
```

ModelOpt 0.45.0 has 40+ presets. These are the ones to present when asking
about precision. If the user's choice isn't in the installed list, tell them
and ask again rather than substituting a nearby format yourself:

| Goal | qformat | Calibration | vLLM | TensorRT engine (`/totrt`) | Notes |
|---|---|---|---|---|---|
| Best speed/accuracy on Ada/Hopper | `fp8` | **required** (static activations) | ✅ verified | ✅ verified | Native tensor cores. Usual recommendation. |
| Smallest footprint, speed secondary | `w4a16_nvfp4` | **not needed** (weight-only; skipped automatically) | ✅ verified (Marlin) | not tested | See warning below. |
| INT8 SmoothQuant (real INT8×INT8) | `int8_sq` | **required** (SQ) | ✅ after Step 3c conversion | `/totrt` re-quantizes from BF16 | Needs the Step 3c converter; **Jetson Thor:** extra env var there. |
| INT4 weight-only | `int4_awq` | **required** (AWQ) | ✅ after Step 3c conversion | `/totrt` re-quantizes from BF16 | Needs the Step 3c converter (raw export is rejected; see below). |
| Native speed *and* size on Blackwell | `nvfp4` | **required** (static activations) | ✅ verified on Ada (runs weight-only via Marlin) | ✅ exports directly | Real FP4 compute only where Step 0 confirmed Blackwell. On Ada, vLLM logs `Using MarlinNvFp4LinearKernel` and ignores the FP4 activations, so it behaves like `w4a16_nvfp4`. |

**The INT4 trap:** `int4_awq` (classic weight-only AWQ) quantizes and exports
fine, but its exported `quant_algo: W4A16_AWQ` is **not** in the list vLLM's
ModelOpt loader accepts, and the INT8 SQ export hits the same wall. Serving
the raw export fails with:

```
ValueError: ModelOpt currently only supports: ['FP8', 'FP8_PER_CHANNEL_PER_TOKEN',
'FP8_PB_WO', 'NVFP4', 'W4A16_NVFP4', 'MXFP8', 'MIXED_PRECISION'] quantizations in vLLM.
```

The fix is Step 3c: convert the export to compressed-tensors format, which
vLLM's other loader serves (INT8 verified on Thor, INT4 numerically validated
against BF16). Run the conversion — don't skip quantization or drop to
`w4a16_nvfp4` just because the raw export fails. `w4a16_nvfp4` remains a fine
alternative when you don't specifically need INT: it's weight-only 4-bit
(activations stay BF16), and on non-Blackwell hardware vLLM runs it through a
Marlin dequant-on-the-fly kernel rather than true FP4 tensor core ops. You'll
see this logged at serve time, and it's expected, not a bug:

```
Your GPU does not have native support for FP4 computation but FP4 quantization
is being used. Weight-only FP4 compression will be used leveraging the Marlin
kernel. This may degrade performance for compute-heavy workloads.
```

**On Thor this warning is misleading:** vLLM prints it whenever it serves a
checkpoint through Marlin, and it always serves `w4a16_nvfp4` through Marlin,
even though Thor has FP4 tensor cores. For a W4A16 checkpoint weight-only is
what was asked for, so it's expected. For an `nvfp4` (W4A4) checkpoint on
Thor, though, this warning means a real FP4 kernel was disabled or failed:
check the `Using …Kernel for NVFP4 GEMM` line.

Set expectations accordingly: measured on Ada, `w4a16_nvfp4` came out roughly
tied with FP8 on single-request latency and *slower* under concurrent load —
the smaller checkpoint doesn't translate into a speed win without real FP4
hardware. Its only genuine advantage there is disk/VRAM footprint. If a user
wants INT4 specifically for speed on non-Blackwell hardware, tell them this
upfront rather than letting them discover it after the quantize+serve cycle.
