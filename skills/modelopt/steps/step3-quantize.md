# Step 3: Quantize with the official script, offline

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

First check the quantization GPU is free (`nvidia-smi --query-gpu=index,memory.used --format=csv`);
stop any baseline `vllm-serve` still running from Step 1.

Use `hf_ptq.py`, not a custom script calling `mtq.quantize()` +
`export_hf_checkpoint()` directly. This matters a lot for VLMs, MoE models,
and hybrid-attention (Mamba/GatedDeltaNet-style) models: `hf_ptq.py` has
built-in detection (`is_multimodal_model`,
`extract_and_prepare_language_model_from_vl`) that correctly identifies and
excludes vision towers, MTP heads, and router/gate layers from quantization.
A hand-rolled script using the bare `mtq.quantize()` API will still wrap those
modules' quantizers — but since calibration data for a text model never
exercises the vision tower, those quantizers end up uncalibrated while still
active at export, producing a checkpoint with broken vision-tower weights.
(Plain dense LLMs are fine either way.) If `hf_ptq.py` can't load the model or
misdetects it, use Step 3b instead.

**Run without the Hub.** On a shared machine, Hugging Face can rate-limit the
whole IP address (`429 Too Many Requests`, even with a token, even on
`whoami`); it lasted 45+ minutes in a real run. Two things make the run fully
offline:

1. **Pass the model's local snapshot path**, not its repo ID, once it's in the
   cache. A model that isn't cached yet has to be downloaded once while the
   Hub is reachable (`hf download <repo>` in the container). Anything
   downloaded inside the container (models, datasets, or `--dataset
   cnn_dailymail` streaming) lands root-owned in the user's shared HF cache, so
   give it back afterwards:
   `docker exec modelopt chown -R $(id -u):$(id -g) /root/.cache/huggingface`.
   ```bash
   docker exec modelopt bash -c 'ls -d /root/.cache/huggingface/hub/models--<Org>--<Name>/snapshots/*/'
   ```
2. **When the preset requires calibration, calibrate from a local `.jsonl` file.** ModelOpt 0.45 accepts a `.jsonl`
   path as `--dataset` and auto-detects `messages` (applies the model's chat
   template), `prompt`, `text` or `input` columns. Build one from any cached
   chat dataset, e.g. `HuggingFaceH4/ultrachat_200k`. Calibration only needs
   representative activations, not domain-matched text:
   ```bash
   docker exec modelopt python3 -c "
   import glob, json, pandas as pd
   f = sorted(glob.glob('/root/.cache/huggingface/hub/datasets--HuggingFaceH4--ultrachat_200k/snapshots/*/data/train_sft-00000-*.parquet'))[0]
   df = pd.read_parquet(f, columns=['messages']).head(512)
   with open('/workspace/calib.jsonl', 'w') as fh:
       for m in df['messages']:
           fh.write(json.dumps({'messages': [dict(role=x['role'], content=x['content']) for x in m]}) + '\n')
   "
   ```
   **Base / `-pt` / `-base` checkpoints have no chat template**, and
   `messages` rows then fail with `Cannot use chat template functions because
   tokenizer.chat_template is not set`. Check first with
   `AutoTokenizer.from_pretrained('<snapshot>').chat_template is None`; if so,
   write a `text` column instead (same snippet, different row):
   `fh.write(json.dumps({'text': '\n\n'.join(x['content'] for x in m)}) + '\n')`
   into `/workspace/calib_text.jsonl`, and pass that as `--dataset`.
   If no chat dataset is cached and the Hub is reachable, `--dataset
   cnn_dailymail` (streams `abisee/cnn_dailymail`) also works. Don't rely on
   the default (`cnn_nemotron_v2_mix`), which pulls in a gated NVIDIA dataset.

**Calibration is decided by the preset, not by `--calib_size`.** Check it before
offering the choice:
`python3 -c "from modelopt.recipe.presets import QUANT_CFG_CHOICES; from modelopt.torch.quantization.config import need_calibration; print(need_calibration(QUANT_CFG_CHOICES['<qformat>']))"`.
For `fp8` (W8A8), `nvfp4`, `w4a8_*`, `int4_awq` and `int8` this prints `True`:
pass `--dataset` and `--calib_size 512`. For `w4a16_nvfp4`, `fp8_pb_wo`,
`fp8_2d_blockwise_weight_only`, `fp8_pc_pt`, `int8_wo`, `int4_blockwise_weight_only`,
`nvfp4_mlp_weight_only` it prints `False`; the script logs "Dynamic quantization.
Calibration skipped." and ignores the dataset, so recommend skipping it. Do not
use `--calib_size 0` to skip a preset that requires calibration — `hf_ptq.py`
raises `IndexError: list index out of range` in the dataloader (verified on
ModelOpt 0.45 with `fp8`).

Then:

```bash
docker exec -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 modelopt bash -lc \
  "cd /opt/Model-Optimizer/examples/llm_ptq && python3 hf_ptq.py \
    --pyt_ckpt_path <snapshot path, /workspace/model, or /workspace/model-full (Step 1b)> \
    --qformat <from Step 2> \
    --kv_cache_qformat none \
    --dataset /workspace/calib.jsonl \
    --calib_size 512 \
    --attn_implementation sdpa \
    --export_path /workspace/out/<model-name>-<qformat> \
    --trust_remote_code"
```

(Qwen2.5-3B: ~3.5 minutes. `--kv_cache_qformat none` works even though
`none` isn't printed in the KV preset list.)

**KV cache:** without `--kv_cache_qformat none`, `hf_ptq.py` also quantizes
the KV cache to FP8 with fixed scales of 1.0. Measured on Qwen2.5-3B-Instruct
(64 ultrachat samples, served by vLLM):

| | Perplexity |
|---|---|
| BF16 | 4.10 |
| FP8 weights, BF16 KV cache | 4.18 (+1.9%) |
| FP8 weights + FP8 KV cache | 4.46 (+8.7%) |

So the FP8 KV cache costs most of the accuracy. It also breaks generation if
the checkpoint later goes through `/totrt`.

After it finishes, confirm the export exists **on the host**
(`ls <host-output-dir>/<model-name>-<qformat>`), not just inside the
container. That check is what proves it'll survive the container.

**Then give the files back to the host user.** The container runs as root,
so the export is root-owned. Some files, including `model.safetensors`, are
created mode `0600`, which means the user can't even read their own model
outside Docker:

```bash
docker exec modelopt chown -R $(id -u):$(id -g) /workspace/out/<model-name>-<qformat>
docker exec modelopt chmod -R u+rw,go+r /workspace/out/<model-name>-<qformat>
```

Sanity-check the export before moving on:

```bash
python3 -m json.tool <host-output-dir>/<model-name>-<qformat>/hf_quant_config.json | head -20
```

Confirm `quant_algo` and `kv_cache_quant_algo` match what the user chose, and
that `exclude_modules` mentions vision/MTP/router patterns if the source model
has them (grep for `visual`, `mtp`, `router`). `hf_ptq.py` also prints a
sample generation before and after quantization; they should read similarly.
If the **before** sample is already incoherent, the preview proves nothing
either way: it continues a calibration sample truncated mid-turn, using the
model's own `generation_config` (sampling, repetition penalty). Don't debug
the model over it; judge quality by Step 5's perplexity.

**VLMs:** compare the export's vision-tower weight-name prefixes with the original and fix a lost nesting level with `scripts/fix_vlm_keys.py` (`references/vlm.md`, "Export check"). Otherwise vLLM fails with `There is no module or parameter named 'vision_tower.…'`.

## Step 3b: Fallback — `mtq.quantize()` on the language model only

Use this only when `hf_ptq.py` can't load the model (VLAs such as OpenVLA, π0, GR00T, other custom-code policies) or its VLM detection misses. The rule: **quantize the language-model submodule, calibrate through the full model**, keep the action head in BF16, calibrate on real observations, and verify with the model's own eval. The full procedure, code and the GR00T N1.7 reference are in `references/vla-quantization.md`.
