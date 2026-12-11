# modelopt: VLM checks

Moved from `SKILL.md`; step numbers refer to it.

## Export check: vision-tower key prefixes

**VLMs: compare weight-name prefixes with the original.** transformers 5 can
re-nest a vision tower on save, and vLLM then fails to load it. PaliGemma
(SigLIP) exported as `model.vision_tower.<x>` while vLLM 0.32 expects
`model.vision_tower.vision_model.<x>` (the original's layout), failing with
`There is no module or parameter named 'vision_tower.embeddings'`:

```bash
docker exec -i modelopt python3 - <<'EOF'
import json, glob, collections
from safetensors import safe_open
exp = "/workspace/out/<model-name>-<qformat>"
orig = "<original snapshot path>"
pre = lambda keys: collections.Counter(".".join(k.split(".")[:4]) for k in keys if "vision" in k or "visual" in k)
ek = [k for f in glob.glob(exp + "/*.safetensors") for k in safe_open(f, "pt").keys()]
idx = glob.glob(orig + "/*.index.json")
ok = json.load(open(idx[0]))["weight_map"].keys() if idx else [k for f in glob.glob(orig + "/*.safetensors") for k in safe_open(f, "pt").keys()]
print("export:", sorted(pre(ek))[:8]); print("orig:  ", sorted(pre(ok))[:8])
EOF
```

If a tower lost a nesting level, insert the missing level and keep the
export's own top-level prefix: `model.vision_tower.X` →
`model.vision_tower.vision_model.X` (not the original's `vision_tower.…`
without `model.`). The bundled script does exactly that, and it is safe to
re-run:

```bash
docker cp <skill-dir>/scripts/fix_vlm_keys.py modelopt:/workspace/fix_vlm_keys.py
docker exec modelopt python3 /workspace/fix_vlm_keys.py /workspace/out/<model-name>-<qformat> --dry-run
docker exec modelopt python3 /workspace/fix_vlm_keys.py /workspace/out/<model-name>-<qformat>
```

The script keeps each rewritten file's owner and mode, so the earlier
chown/chmod still holds. If you renamed keys some other way, re-run those two
lines afterwards: a file saved as root in the container is `root:root 0600`
and unreadable to the host user.

Defaults fit PaliGemma/SigLIP; for another tower pass `--prefix` and
`--insert` to match what the comparison showed. Don't patch vLLM or ModelOpt.
Verified on PaliGemma twice: 437 keys renamed, then the FP8 export served and
matched BF16 on image questions.

## Serving check: send an image

**VLMs: also send an image.** Text perplexity only exercises the language
model. Send one base64 `image_url` request to the BF16 and the quantized
server at `temperature 0`, with 2–3 prompts that have short, checkable
answers:

- chat VLMs: `Describe this image.` plus one-word questions such as `What
  color are the flowers? Answer in one word.` and `What is the main object?
  Answer in one word.`
- pretrained-only PaliGemma-style models: `caption en`, `answer en what color
  is the <object>?`, `answer en what is in the image?`

Pass if every short answer matches BF16 and the descriptions name the same
objects and attributes. A synonym-level difference in an open caption is not
a failure when the short answers agree (PaliGemma FP8 once captioned
"tree" where BF16 said "flower", with identical VQA answers). Run the check
against the kernel you will actually serve (Step 4b's winner), since a
different GEMM kernel can flip a near-tie token.

```bash
IMG=$(base64 -w0 <some.jpg>)
curl -s http://localhost:<port>/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "<served name>", "temperature": 0, "max_tokens": 80,
  "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}, {"type": "text", "text": "Describe this image."}]}]}'
```
