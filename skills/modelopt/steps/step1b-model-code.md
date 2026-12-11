# Step 1b: Get the model's code, not only its weights

Part of the `modelopt` skill: read `SKILL.md` first. Paths such as `scripts/…` and `references/…` are relative to the skill directory (`<skill-dir>`).

Some models can't be loaded from weights and `config.json` alone. Check
before quantizing, because the failure otherwise shows up halfway into a run.
It looks like `does not recognize this architecture`, `KeyError:
'<model_type>'`, or `No module named 'transformers_modules.…'`.

```bash
docker exec -i modelopt python3 - <<'EOF'   # -i: pass the heredoc through
import json, os, transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
d = "<snapshot path, or /workspace/model>"
c = json.load(open(f"{d}/config.json"))
print("model_type:", c.get("model_type"), "| architectures:", c.get("architectures"))
print("auto_map:", c.get("auto_map"))
print(".py files present:", sorted(f for f in os.listdir(d) if f.endswith(".py")))
print(f"model_type known to transformers {transformers.__version__}:", c.get("model_type") in CONFIG_MAPPING)
EOF
```

| What the check shows | What it means | What to do |
|---|---|---|
| `model_type` is known, no `auto_map` | Standard architecture | Nothing to do. |
| `auto_map` present, but some of the `.py` files it names are missing | Custom code on the Hub, which the weights-only copy lacks | Download the code files (`references/custom-models.md`). |
| `auto_map` entries of the form `<org>/<repo>--modeling_x.Class` | The code lives in *another* Hub repo, fetched at load time | Download that repo's code too, while the Hub is reachable. Step 3 runs offline. |
| `model_type` unknown, no `auto_map` | Needs a newer transformers than the image has | Use an isolated venv (`references/custom-models.md`) with the transformers version the model card names. |
| The model card says to install a package or clone a GitHub repo (typical for VLAs: openpi, Isaac-GR00T, LeRobot …) | The architecture isn't in transformers at all | Clone it at the release tag matching the checkpoint (e.g. `n1.7-release` for GR00T N1.7; an older clone lacks the new model class) to `/opt/src/<name>` in the container, install it into an isolated venv, and quantize with Step 3b. |

For every row other than the first, follow `references/custom-models.md`: downloading the code, Git LFS, configs that name other Hub repos (GR00T), and the isolated uv venv (`--managed-python`, exact pins, ModelOpt/torch/transformers compatibility).

**Check that vLLM can serve the architecture before quantizing.** transformers
being able to run a model doesn't mean vLLM can. Look up `architectures[0]`
from `config.json` in the serving image's registry:

```bash
docker exec modelopt python3 -c "import sys; from vllm.model_executor.models.registry import _VLLM_MODELS as M; print(sys.argv[1], sys.argv[1] in M)" <architectures[0]>
```

`True` → continue. `False` → vLLM falls back to its generic Transformers
backend, which only handles models whose every token mixer is attention.
Conv, Mamba or linear-attention layers fail at serve time with `Layer 0
(conv) does not dispatch through the Transformers attention interface`
(LiquidAI LFM3 on vLLM 0.32, which wasn't on vLLM `main` either as of
2026-10-29). Settle it with a 2-minute BF16 serve: the Step 4 command
pointed at the original snapshot path. **If BF16 doesn't serve, the export
won't either. Stop here and tell the user, before spending time on
calibration.** Their options: wait for vLLM support, serve with another
engine the model card names, or quantize anyway and keep the checkpoint for
later (say plainly it can't be served or measured today). A VLA that isn't a
text generator (GR00T, OpenVLA, π0) isn't served by vLLM at all; it takes
Step 3b's own inference-code path, so this check doesn't apply to it.
