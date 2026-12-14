# Confirm the inputs

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

**Confirm the inputs before running anything.** Unlike "should I proceed",
these aren't things to guess. Run Step 0's `nvidia-smi` check first (it's
read-only and takes a second) so the precision question is grounded in the
actual hardware. Then ask once, in a single round, for whatever the request
doesn't already state:

- **Input model**: an HF repo ID (e.g. `Qwen/Qwen3.8-27B`) or a host path to a
  local checkpoint. A local path gets mounted read-only (Step 1).
- **Precision**: the user decides, never pick it silently. Offer the formats
  from Step 2's table that make sense for this GPU (on Jetson, by model:
  Thor and Orin differ completely, see Step 0). For each one, say what it
  buys on *this* hardware (native speedup or only a smaller footprint) and
  whether vLLM can serve it. Mark one as recommended, but let the user choose.
  They can pick several to compare; quantize each into its own
  `<model-name>-<qformat>/`. If the user already named a precision, don't ask
  again. If it's a poor fit (e.g. NVFP4 on Ada or Orin for speed, FP8 on
  Orin), say why once and let them confirm or switch. `int4_awq`/`int8_sq`
  are a good fit but need the extra Step 3c conversion for vLLM — mention
  that up front, not after the export fails to load.
- **KV cache precision** (part of the precision choice): `hf_ptq.py` quantizes
  the KV cache to FP8 by default. Recommend keeping it in BF16
  (`--kv_cache_qformat none`): on Qwen2.5-3B it accounted for most of the
  accuracy loss (Step 3). Offer FP8 KV cache only when KV-cache memory is the
  real constraint, and never if a TensorRT engine is wanted (see below).
- **Calibration**: whether to run the data-driven calibration pass. Never
  decide this from bit width — check the preset itself:
  `need_calibration(QUANT_CFG_CHOICES[<qformat>])`. Calibration is **required**
  for presets that enable a *static* activation quantizer or a calibrated
  algorithm: `fp8` (W8A8), `nvfp4` (W4A4), `w4a8_*`, `int4_awq`, `int8`,
  `mxfp8`, and similar. It is **not** required — and `hf_ptq.py` skips it
  automatically, logging "Dynamic quantization. Calibration skipped." — for
  weight-only or dynamic-per-token presets: `w4a16_nvfp4`, `fp8_pb_wo`,
  `fp8_2d_blockwise_weight_only`, `fp8_pc_pt`, `int8_wo`,
  `int4_blockwise_weight_only`, `nvfp4_mlp_weight_only`,
  `mxfp4_mlp_weight_only`. Recommend skipping calibration whenever the preset
  permits it; where it does not, say so and let the user choose the
  calibrated format (recommended, 512 samples from a cached chat dataset;
  ~3 minutes on a 3B) rather than a no-calibration alternative. `--calib_size 0`
  is **not** a way to skip — on a preset that needs calibration `hf_ptq.py`
  raises `IndexError` in the dataloader. A genuinely no-calibration FP8 export
  only comes from a weight-only/dynamic FP8 preset, which gives up the FP8
  compute speedup.
- **TensorRT engine later?** If yes, keep the KV cache BF16 (an FP8 KV cache
  gave garbage output in a TensorRT engine on Ada). `fp8` and `nvfp4` exports
  go straight to `/totrt` (TensorRT Edge-LLM); for INT8 / INT4 engines `/totrt`
  re-quantizes the BF16 model with `trtedge quantize`, so this export is for
  vLLM only. Mention `/totrt` as the next step at the end.
- **Host output dir**: where the quantized checkpoints should end up on the
  host. Every export goes under it as `<model-name>-<qformat>/`. Always ask
  this, even when a `modelopt` container already exists. An existing
  container already has some host folder mounted at `/workspace/out` from an
  earlier run, and reusing it without asking writes the export wherever that
  earlier run pointed. Look up the current mount first (`docker inspect
  modelopt --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'`)
  and offer it as the default, giving the full host path the export will
  land in: "Export will go to `/data/quantized/<model-name>-<qformat>/`
  (already mounted in the existing container). OK, or somewhere else?"
- **Host HF cache dir**: where downloaded weights live. Default to
  `~/.cache/huggingface` if the user doesn't care, but check its disk first
  (see below). Skip this one if the input is a local path.

Think in host paths, not container paths. The container is disposable, so
anything not under a mount (Step 1) is gone when it exits. A checkpoint
written to `/tmp` or an unmounted path inside the container looks like a
success (no error, `hf_quant_config.json` and all) and then just isn't there
on the next run.

Check free space before downloading or exporting. A model needs about 2 bytes
per parameter in BF16 (27B ≈ 54GB), plus ~1 byte/param for an FP8 export and
~0.6 for a 4-bit one. **Jetson:** the built-in eMMC/root partition is small,
so weights, exports *and* Docker's image store (`docker info | grep 'Docker
Root Dir'`; images are 10–30GB each) belong on an NVMe or external SSD. If
Docker's root dir is on the root partition and it's nearly full, tell the
user before pulling. A bind mount to a path that doesn't exist yet gets
created silently by Docker as an empty root-owned directory, often on the root
partition, so a "missing cache" can turn into a full root disk mid-download:

```bash
df -h <host-output-dir> <host-hf-cache-dir> "$(docker info --format '{{.DockerRootDir}}')"
```

Size from the safetensors files, not the parameter count: some repos store FP32 on `main` (see `references/troubleshooting.md`, "Sizing a download").

Once these are pinned down, run everything else uninterrupted.
