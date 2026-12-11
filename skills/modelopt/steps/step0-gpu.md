# Step 0: Check what the GPU actually accelerates

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

Precision choice should follow from hardware, not from what's newest. First
find out which platform this is:

```bash
uname -m                                         # x86_64 or aarch64
cat /etc/nv_tegra_release 2>/dev/null | head -1  # present only on Jetson: L4T release (R36 = JetPack 6, R38+ = JetPack 7)
nvidia-smi --query-gpu=index,name,compute_cap,memory.used,memory.total --format=csv
```

On x86 also see who else is on the GPUs:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

**Jetson:** `nvidia-smi` reports `memory.used`/`memory.total` as `[N/A]` and
usually lists no compute apps, because GPU memory *is* system memory. Look at
the shared pool and at other GPU users instead:

```bash
free -g                                              # "available" is what quantization + serving can use
docker ps --format '{{.Names}} {{.Image}} {{.Status}}'   # other vLLM/LLM containers holding memory
tegrastats --interval 1000 | head -3                 # GR3D_FREQ = GPU load, RAM = pool in use
nvpmodel -q 2>/dev/null | head -2                    # power mode (MAXN for benchmarks)
```

On JetPack 5/6 (`nvidia-smi` missing or minimal) read the module from
`cat /proc/device-tree/model` instead: AGX Orin / Orin NX / Orin Nano are
compute capability 8.7.

| Compute capability | Architecture | Native low-precision support |
|---|---|---|
| 7.5 | Turing | INT8 |
| 8.0 / 8.6 | Ampere (A100, RTX 30, RTX A-series) | INT8 only. No FP8 tensor cores: FP8 runs weight-only through Marlin (verified on an RTX A5000, 8.6) |
| 8.9 | Ada (RTX 40, RTX 6000 Ada, L40S) | INT8, FP8 (4th-gen tensor cores) |
| **8.7** | **Jetson Orin** (Ampere) | INT8 only. **No FP8, no FP4 tensor cores**: FP8 and NVFP4 both run weight-only through Marlin |
| 9.0 | Hopper | FP8 (native, fast) |
| 10.0+ | Blackwell (datacenter) | FP8, **NVFP4** (native FP4 tensor cores) |
| **11.0** | **Jetson AGX Thor** (Blackwell) | FP8, **NVFP4** (native FP4 tensor cores) |
| 12.0 / 12.1 | Blackwell (RTX 50 / RTX PRO, DGX Spark) | FP8, NVFP4 |

The one thing worth internalizing: **NVFP4 compute requires Blackwell
(SM100+)**. On Ada or Hopper, there is no FP4 tensor core datapath — picking
an NVFP4 *compute* format there doesn't error, it silently runs on a software
fallback kernel (see the W4A16 note in Step 2) and buys you no speed, only a
smaller checkpoint. If the GPU is Ada/Hopper, **FP8 is almost always the one
to recommend** (the user still makes the call).

On a discrete GPU, reach for 4-bit mainly when
VRAM is the actual constraint (e.g. fitting on a single card that BF16/FP8
doesn't fit on). Be precise about speed: at small batch sizes decoding is
limited by reading weights from memory, so 4-bit weights *are* much faster
than BF16 even through a software kernel (Qwen3-4B NVFP4 via Marlin: 2.2x
BF16). What they don't beat is FP8: on Qwen3.8-27B, `w4a16_nvfp4` tied FP8 for
single requests and was slower under concurrent load.

**Jetson specifics.** Decode on a Jetson is even more memory-bandwidth-bound
than on a discrete card (Thor's LPDDR5X: 273GB/s peak; a device memcpy measured
~120GB/s on this Thor), so bytes per weight dominate speed and 4-bit pays off more than on
x86:

- **Thor:** recommend `w4a16_nvfp4` by default. It measured lossless on
  Qwen3.8-27B (gsm8k 92.6 → 92.6, half the memory of BF16). Offer `nvfp4`
  (W4A4, real FP4 compute) when concurrency or KV headroom matters more than
  accuracy: it cost 8 gsm8k points on the same model, and +16% perplexity on
  Qwen2.5-1.5B. FP8 is the safe middle option: 1.5x BF16 throughput at +1.5%
  perplexity on Qwen2.5-1.5B, against ~1.95x and +8% for `w4a16_nvfp4`
  (all numbers in `references/reference-results.md`).
- **Orin:** with no FP8/FP4 compute, every 4-bit format is a footprint and
  bandwidth win only. `w4a16_nvfp4` (Marlin) is the one to recommend. FP8
  also runs weight-only (FP8 Marlin) and so mainly halves memory. Orin is
  on JetPack 6 (CUDA 12.x) or JetPack 7 (CUDA 13), whichever the user installed;
  the L4T release above tells you, and it decides the image (Step 1).
- **Memory:** the model must fit in the shared pool next to the OS. BF16
  calibration holds the full BF16 model plus activations (27B ≈ 54GB+) in the
  same RAM that serving needs later, so quantization and serving can't run at
  the same time, and any other model server must be stopped first (ask before
  stopping someone else's container).

Pick a GPU nobody else is using if you can. Another process on the same GPU
cut every throughput number by ~20% in a real run; that matters for Step 5's
comparisons. (Jetson has one GPU, so this means: nothing else running.)
