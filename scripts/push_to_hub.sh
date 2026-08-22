#!/usr/bin/env bash
# Publish a PRISM checkpoint to the Hugging Face Hub as a self-contained model repo:
# weights + config (with auto_map) + the modeling code, so that
# `AutoModel.from_pretrained(HF_REPO_ID, trust_remote_code=True)` works on its own.
set -euo pipefail
cd "$(dirname "$0")/.."

CHECKPOINT_DIR="${CHECKPOINT_DIR:?set CHECKPOINT_DIR to the PRISM weights dir}"
HF_REPO_ID="${HF_REPO_ID:?set HF_REPO_ID, e.g. yourname/prism}"
MODEL_CARD="${MODEL_CARD:-hub/README.md}"
PRIVATE="${PRIVATE:-true}"
COMMIT_MESSAGE="${COMMIT_MESSAGE:-Publish PRISM weights and modeling code}"

STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

python3 - "${CHECKPOINT_DIR}" "${STAGE}" "${MODEL_CARD}" <<'PY'
import json, re, shutil, sys
from pathlib import Path

ckpt, stage, card = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
src, entry = Path("prism/model"), "modeling_prism"

def rel_imports(name):
    text = (src / f"{name}.py").read_text(encoding="utf-8")
    return set(re.findall(r"^\s*from\s+\.(\S+)\s+import", text, re.M))

# transformers ships only the *direct* relative imports of the auto_map module, so
# the entry module has to name every file the code needs.
direct = rel_imports(entry)
indirect = {m for d in direct for m in rel_imports(d)} - direct
if indirect:
    raise SystemExit(f"{sorted(indirect)} reachable only indirectly — import them "
                     f"from {entry}.py as well, or Hub loading will fail.")

# Modeling code lives flat at the repo root: auto_map is resolved against the root.
for name in {entry} | direct:
    shutil.copy(src / f"{name}.py", stage / f"{name}.py")
shutil.copy(ckpt / "model.safetensors", stage / "model.safetensors")
shutil.copy(card, stage / "README.md")

cfg = json.loads((ckpt / "config.json").read_text())
cfg["architectures"] = ["PRISMModel"]
cfg["auto_map"] = {"AutoConfig": "configuration_prism.PRISMConfig",
                   "AutoModel": f"{entry}.PRISMModel"}
(stage / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
print("staged:", ", ".join(sorted(p.name for p in stage.iterdir())))
PY

hf repos create "${HF_REPO_ID}" --type model --exist-ok \
    $([ "${PRIVATE}" = "true" ] && echo --private || echo --public)
hf upload "${HF_REPO_ID}" "${STAGE}" . --type model --commit-message "${COMMIT_MESSAGE}"

echo "→ https://huggingface.co/${HF_REPO_ID}"
