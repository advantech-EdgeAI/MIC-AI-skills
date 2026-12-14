# modelopt: VLAs and other custom policies

Moved from `SKILL.md`; step numbers refer to it.

## Fallback: `mtq.quantize()` on the language model only

Use this only when `hf_ptq.py` can't do the job:

- **It can't load the model.** Typical for VLAs (OpenVLA, π0, GR00T, …) and
  other custom-code policies that aren't a standard `AutoModel`.
- **It loads, but its VLM detection misses.** `is_multimodal_model()` only
  recognizes `config.vision_config`, a `language_model` attribute, and a few
  special cases. If it returns False, or the language model lives somewhere
  other than `model.model.language_model` / `model.language_model`, the whole
  model gets quantized, vision encoder and action head included. Check before
  trusting it:
  `python3 -c "from modelopt.torch.export.model_utils import is_multimodal_model, get_language_model_from_vl; ..."`
  on the loaded model.

The rule that makes this safe: **quantize the language-model submodule, but
calibrate through the full model.** Calling `mtq.quantize()` on the whole
model is exactly the mistake Step 3 warns about. Wrapping only the submodule
leaves everything else untouched in BF16:

```python
import modelopt.torch.quantization as mtq
try:                                               # ModelOpt 0.45+
    from modelopt.recipe.presets import QUANT_CFG_CHOICES
    CFG = QUANT_CFG_CHOICES["<user's qformat>"]
except ImportError:                                # 0.39–0.44 (e.g. the GR00T venvs): same presets as constants
    CFG = mtq.FP8_DEFAULT_CFG                      # or mtq.NVFP4_DEFAULT_CFG, mtq.W4A8_AWQ_BETA_CFG, ...

for name, mod in policy.named_children():          # find the real LM path first
    print(name, type(mod).__name__, sum(p.numel() for p in mod.parameters()) / 1e9, "B")

lm = policy.language_model                         # whatever the printout showed

def forward_loop(_lm):
    with torch.no_grad():
        for batch in calib_batches:                # real inputs, see below
            policy(**batch)                        # full forward: vision -> projector -> LM -> head

mtq.quantize(lm, CFG, forward_loop)
mtq.print_quant_summary(policy)                    # enabled quantizers must sit only under the LM
```

`modelopt.recipe.presets` exists only in ModelOpt 0.45+; older venvs have
the same presets as `mtq.<FMT>_CFG` constants (`fp8` → `FP8_DEFAULT_CFG`), and
the Step 2 `need_calibration` one-liner needs the same substitution there.
Either way you get the preset `hf_ptq.py --qformat` would
use, including its default exclusions (`lm_head`, routers/gates). Things to
keep in mind:

- **Keep the action head (and any value/flow-matching head) in BF16.** It's
  small, so there's nothing to gain, and its outputs are robot actions, where
  quantization error matters directly.
- **Calibrate on real observations + instructions.** The LM's activations
  depend on the visual tokens, so text-only data gives the wrong activation
  ranges for a policy. A few hundred samples from the robot's own dataset are
  enough.
- **Decide how the result will be loaded *before* quantizing.**
  `modelopt.torch.export.export_hf_checkpoint(policy, export_dir=...)` only
  works for standard HF architectures, and vLLM won't serve a VLA. For custom
  models, save with `modelopt.torch.opt.save(policy,
  "/workspace/out/<name>-<qformat>/modelopt_state.pth")` and restore with
  `mto.restore()` in the model's own inference code. If nothing downstream can
  load it, tell the user before spending GPU time on calibration.
- **Verify with the model's own eval**, not perplexity: a few rollouts or
  offline action-error against held-out demos, compared with the BF16 policy.
  For a diffusion or flow-matching action head, fix the noise seed so BF16 and
  quantized see the same noise. Also measure BF16 against *itself* with
  different seeds. That's the yardstick for whether the quantized difference
  matters.
- **Scope the quantizers with name patterns, then prove it.** Instead of
  calling `mtq.quantize()` once per submodule, you can quantize the whole
  policy with a config that starts all-off (`"default": {"enable": False}`)
  and turns the preset's `*weight_quantizer` / `*input_quantizer` settings
  back on only under scope patterns such as `*language_model.layers.*`. Then
  list every enabled `TensorQuantizer` and fail if any is outside the scopes.
  Don't trust the summary by eye: ModelOpt inserts quantizers everywhere (1750
  for GR00T), and only the count of enabled ones (672) tells you the scope
  held.
- **Save small.** Save `{"modelopt_state": mto.modelopt_state(model),
  "quantizer_state_dict": {k: v for k, v in model.state_dict().items() if
  "_quantizer" in k}}`: 0.9MB for GR00T, versus another copy of the weights
  with `mto.save`. To restore: load the original model,
  `mto.restore_from_modelopt_state(model, state["modelopt_state"])`, then
  `model.load_state_dict(state["quantizer_state_dict"], strict=False)`. Check
  that no `_quantizer` keys are missing. Evaluate the restored model, not the
  one still in memory, so the saved file is what gets verified.
- **Fake quantization is slower, not faster.** In PyTorch, `mtq` simulates
  FP8 (GR00T: 137 → 632 ms per action chunk, plus a one-time ~140s build of
  `modelopt_cuda_ext_fp8`). The deliverable is the accuracy result and a
  calibrated state for a later ONNX/TensorRT export. Say so up front.
- **Keep the model-specific scripts with the export** (quantize, restore, eval).
  Nothing generic can load the result, so they are part of the artifact. Then
  run Step 3's chown/chmod on the export folder (the outputs are root-owned).

**Reference: GR00T N1.7-3B** (`nvidia/GR00T-N1.7-3B`, FP8, RTX 6000 Ada,
DROID `demo_data/droid_sample` with embodiment
`OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT`). The scope was the 16 Qwen3-VL text
layers plus the 32 DiT blocks of the action head, 2.2B of 3.1B parameters.
The vision tower, VL self-attention and state/action encoders and decoders
stayed BF16. Calibration took 39s on episodes 0–1 (action horizon 8, 4
denoising steps):

| Episode | MSE vs ground truth, BF16 → FP8 | FP8 vs BF16, same seed | BF16 vs BF16, other seeds |
|---|---|---|---|
| 0 | 0.0143 → 0.0139 | 6.7% | 21–23% |
| 1 | 0.0030 → 0.0030 | 2.5% | 14–20% |
| 2 (held out) | 0.0273 → 0.0267 | 1.5% | 12–13% |

(Relative differences are the norm of the prediction difference divided by
the spread of the BF16 predictions.) FP8 moved the actions 3–9x less than the
diffusion noise already does, and error against ground truth didn't get
worse.
