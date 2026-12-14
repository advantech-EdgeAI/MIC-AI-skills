# modelopt: models that need their own code

Moved from `SKILL.md`; step numbers refer to it.

## Getting custom model code and an isolated environment

After cloning, check for **Git LFS pointers**. Demo data and assets in GitHub
repos are often stored in LFS, and a clone without `git-lfs` gets 130-byte
text stubs instead (`find <repo> -size -200c -name "*.mp4"`). Run `apt-get
install -y git-lfs && git lfs pull` in the clone, or copy the files from a
host clone that has them.

**Code that names other Hub repos.** Model code often loads a second model by
repo ID, e.g. GR00T's backbone `"model_name": "nvidia/Cosmos-Reason2-2B"` in
`config.json`. That breaks offline runs: transformers 4.57's tokenizer loader
calls the Hub's `model_info()` for any non-local ID even with
`HF_HUB_OFFLINE=1` (`OfflineModeIsEnabled: Cannot reach
https://huggingface.co/api/models/...`). Point it at the cached snapshot from
a working copy (below), and patch every config that carries the name. For
GR00T that's `config.json` *and* `processor_config.json` →
`processor_kwargs.model_name`, where it was absent and fell back to a code
default. Some code picks classes by matching the name string (GR00T:
`"nvidia/Cosmos-Reason2" in model_name`, otherwise `Unsupported model name`).
In that case use a local path that still contains the ID (this works for
N1.7's substring check). **GR00T N1.6 is different:** its backbone code
(`nvidia/Eagle-Block2A-2B-v2`) is vendored in the repo under
`gr00t/model/modules/nvidia/`, so nothing is fetched from the Hub, and
`processing_gr00t_n1d6.py` asserts `model_name ==
"nvidia/Eagle-Block2A-2B-v2"` exactly. Leave that name unchanged for N1.6. Its
demo data is `demo_data/gr1.PickNPlace` (embodiment `gr1`), stored in LFS.
For N1.7:

```bash
mkdir -p /workspace/models/nvidia && ln -sfn <cached snapshot of nvidia/Cosmos-Reason2-2B> /workspace/models/nvidia/Cosmos-Reason2-2B
# then set model_name to /workspace/models/nvidia/Cosmos-Reason2-2B in the working copy's configs
```

**Downloading missing code.** It's small, so fetch only the code and config
files:

```bash
docker exec modelopt hf download <org>/<repo> --include "*.py" "*.json" "*.model" "*.tiktoken" "tokenizer*" \
  --local-dir /workspace/code/<repo>
```

- **HF repo input:** download into the cache with `hf download <org>/<repo>
  --include "*.py"` instead, so the snapshot itself becomes complete.
- **Local checkpoint, or configs that need patching:** the source is
  read-only (a mount, or HF cache blobs shared with other runs), so assemble a
  working copy. Symlink everything except the files you change, and write
  those as real files.
  Symlink the weights and copy the code beside them, then pass
  `/workspace/model-full` to `hf_ptq.py`:
  ```bash
  docker exec modelopt bash -c 'mkdir -p /workspace/model-full && ln -sf /workspace/model/* /workspace/model-full/ && cp -n /workspace/code/<repo>/*.py /workspace/model-full/'
  ```
- **Unknown source:** if you can't tell which repo a local checkpoint came from
  (check `_name_or_path` in `config.json` and any README), ask the user rather
  than guessing.
- **Tell the user what will run:** `--trust_remote_code` executes that repo's
  Python, so say which repo (and commit) the code came from.

**Isolated environment with uv, when requirements conflict.** If the model's
code needs versions the image doesn't have (another transformers, a pinned
torch, an extra package that would downgrade something), don't install them
into the image's Python. Serving and every other model depend on it. Make a
uv venv inside the `modelopt` container instead.

If the repo ships a `uv.lock`, reproduce its environment exactly. This is
what the authors tested, including prebuilt wheels such as flash-attn:

```bash
docker exec modelopt bash -lc '
pip install -q uv
cd /opt/src/<repo>
UV_PROJECT_ENVIRONMENT=/opt/venvs/<model-name> uv sync --frozen --managed-python --python <repo requires-python>
'
```

Otherwise build one by hand from the model's requirements:

```bash
docker exec modelopt bash -lc '
pip install -q uv
uv venv /opt/venvs/<model-name> --managed-python --python 3.12   # fully isolated: no --system-site-packages
. /opt/venvs/<model-name>/bin/activate
uv pip install --dry-run torch==2.13.0 nvidia-modelopt==0.45.0 datasets <model requirements> \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
'
```

**Always pass `--managed-python`.** Without it, uv reuses the image's Ubuntu
`python3.X` if one matches, and that has no development headers. ModelOpt's
FP8 CUDA extension and Triton compile at runtime and then fail with
`Python.h: No such file or directory`. uv-managed Python includes the headers.
Rebuilding a venv reuses uv's package cache, so the re-sync took 13 seconds,
against 22 minutes for the first download of the GR00T lock (15GB venv).

- **torch:**
  - Keep the image's torch version and CUDA build when the model allows it.
    The driver already supports that build.
  - If the model pins a different torch, choose a build whose CUDA version is
    no newer than what the driver shows in `nvidia-smi`.
  - torch is a multi-GB download, so tell the user the size from the dry-run
    before installing.
  - **Jetson:** Thor (JetPack 7) is SBSA, so the regular aarch64 `cu130`
    wheels from `download.pytorch.org/whl/cu130` work. Orin needs Jetson
    wheels for its JetPack: `https://pypi.jetson-ai-lab.io/jp6/cu126` on
    JetPack 6, `/jp7/cu130` on JetPack 7 (Thor's index too). A plain PyPI torch on Orin imports fine but
    reports `torch.cuda.is_available() == False`. Re-run the Step 1 matmul
    check inside the venv.
- **Pin exactly, never open-ended.** Use `transformers==4.57.3`, not
  `transformers<5`. With only an upper bound, uv backtracked to transformers
  4.12.2 (from 2021) in a dry-run. Read the resolved versions in the dry-run
  output before installing.
- **ModelOpt version must fit the model's torch and transformers.**
  - 0.45 and 0.44 need `torch>=2.8`.
  - 0.43.0 accepts torch 2.6+ and transformers 4.53–4.x. It was used for GR00T
    N1.7 (torch 2.7.1, transformers 4.57.3).
  - 0.40–0.43 all require `transformers>=4.53,<5` for the `hf` extra. A model
    pinned below 4.53 needs **0.39.0** (`transformers>=4.48,<4.58`). GR00T
    N1.6 (`n1.6.1-release`) pins `torch==2.7.1` and `transformers==4.51.3`, so
    it needs ModelOpt 0.39.0, not 0.43.
  - Check a release with
    `curl -s https://pypi.org/pypi/nvidia-modelopt/<ver>/json`
    (`requires_dist`), and dry-run so it doesn't pull a different torch.
- **ModelOpt and the Model-Optimizer clone:** install ModelOpt in the
  venv too, plus `examples/llm_ptq/requirements.txt` minus flash-attn as in
  Step 1. Reuse the `/opt/Model-Optimizer` clone. If the transformers version
  the model needs is one ModelOpt can't import with (an error, not just the
  "not tested" warning), tell the user. Don't patch ModelOpt.
- **Running quantization:** call the venv's interpreter explicitly:
  `docker exec modelopt /opt/venvs/<model-name>/bin/python hf_ptq.py …`
  (Step 3), or run the Step 3b script with it.
- **Recording the environment:** run `uv pip freeze` into
  `/workspace/out/<model-name>-<qformat>/quant_env.txt`, so the export records
  what produced it.
- **Persistence:** the venv lives in the container and is lost if the
  container is removed. To keep it, mount a host directory at `/opt/venvs`
  when creating the container (Step 1).
- **Serving:** still uses the stock vLLM image (Step 4). vLLM can serve
  custom-code models with `--trust-remote-code` only if the image's own
  transformers can run that code. If it can't, tell the user. The options are
  a newer vLLM tag, or evaluating with the model's own inference code in the
  venv. Don't install into the serving container.

This path was run end to end on GR00T N1.7 (see `vla-quantization.md`).
