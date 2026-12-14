# modelopt: INT8/INT4 to compressed-tensors

Moved from `SKILL.md`; step numbers refer to it.

## What the converters do

- **Smoothing folded into the weights.** Both formats store `W·diag(s)^-1`
  plus a per-linear `pre_quant_scale` that the activation must be multiplied
  by at runtime. vLLM has no per-linear pre-quant scale, and sibling
  projections (q/k/v, gate/up) share one norm with *different* `s`, so it
  can't be folded into the norm. The converters compute `W_eff =
  dequant(W) × pre_quant_scale` and requantize — a double quantization, so
  always run the Step 5 perplexity check against BF16 before shipping.
- **INT8:** requantized symmetric per output channel; the static calibrated
  `input_scale` is dropped and activations quantize dynamically per token
  (real INT8×INT8). `int8_wo` exports (ModelOpt 0.45 labels them
  `quant_algo: W8A16`) convert too, but differently: vLLM reads
  `int-quantized` as "activations quantized" and asserts on a null
  `input_activations`, so weight-only INT8 is written `pack-quantized`
  (four int8 per int32, offset +128) and served by Marlin through
  `CompressedTensorsWNA16`. Verified on Qwen3Guard-Gen-0.6B, RTX A5000:
  perplexity 5.705 vs BF16 5.628 (+1.4%), 390 / 2489 tok/s vs BF16 343 / 2168.
- **INT4:** two repacks. ModelOpt packs signed nibbles along the *output* dim
  (`uint8 [out/2, in]`, row 2i = low nibble); compressed-tensors packs along
  the *input* dim (`int32 [out, in/8]`, column j → nibble j%8 of word j//8).
  The converter unpacks, requantizes to CT's symmetric convention
  (`scale = max(max/7, -min/8)` per group), and repacks. vLLM runs it through
  Marlin (dequant-on-the-fly, A16 — same class as `w4a16_nvfp4`, so expect
  footprint wins, not an FP4-class speed win, versus FP8).

## Validation status

Validation status: INT8 conversion was validated end-to-end on Thor (27B VLM:
served, all linears on INT8 tensor-core kernels, gsm8k within 1 pt of BF16).
INT4 conversion is numerically validated per-tensor against BF16 (correct
nibble order/pqs direction proven by controls, ~0.99 cosine = normal AWQ g128
error, pack round-trip exact), but a full INT4-CT *serving* run has not been
done in this skill yet — treat Steps 4/5 for it as first contact: check the
log for the Marlin kernel line and watch the Step 5 ppl closely.
