#!/usr/bin/env bash
# ShelterBoost Zero-Cost verification entry point.
# Usage:
#   bash verify.sh            # static + local checks, then remote ML/pytest over ssh
#   bash verify.sh --local    # static + local checks only (remote step skipped cleanly)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

LOCAL_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --local) LOCAL_ONLY=1 ;;
    *) echo "usage: bash verify.sh [--local]" >&2; exit 64 ;;
  esac
done

REMOTE_HOST="${SHELTERBOOST_REMOTE_HOST:-petfinder-ai-fur-good}"
REMOTE_DIR="${SHELTERBOOST_REMOTE_DIR:-/home/ubuntu/work/petfinder-ai-fur-good}"
REMOTE_PY="$REMOTE_DIR/.venv/bin/python"
REMOTE_PYTEST="$REMOTE_DIR/.venv/bin/pytest"

ADOPTION_ONNX="shelterboost_adoption_int8.onnx"
PAW_ONNX="shelterboost_pawpularity_int8.onnx"
NODE_BIN="${SHELTERBOOST_NODE_BIN:-/home/dell/.nvm/versions/node/v22.23.5/bin/node}"
if [ ! -x "$NODE_BIN" ]; then
  NODE_BIN="$(command -v node || true)"
fi

echo "[1/6] Static hygiene: secrets, scraping, /home/ubuntu in web/models, dataset artefacts"
if grep -rnE '(KGAT_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})' src/ web/ tests/ 2>/dev/null; then
  echo "FAIL: hardcoded secret pattern detected" >&2
  exit 1
fi
if grep -rnE '(requests\.get|urlopen|fetch\(|curl ).*petfinder\.my' src/ web/ tests/ 2>/dev/null; then
  echo "FAIL: live petfinder.my scraping detected" >&2
  exit 1
fi
if grep -rn '/home/ubuntu' web/models 2>/dev/null; then
  echo "FAIL: /home/ubuntu path leaked into web/models" >&2
  exit 1
fi
DATASET_ARTEFACTS="$(find . -maxdepth 1 \( -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' -o -name '*.csv' -o -name '*.zip' \) -print)"
DATASET_ARTEFACTS+="$(find src web tests \( -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' -o -name '*.csv' -o -name '*.zip' \) -print 2>/dev/null)"
if [ -n "$DATASET_ARTEFACTS" ]; then
  echo "FAIL: dataset/image artefacts in repo root/src/web/tests:" >&2
  echo "$DATASET_ARTEFACTS" >&2
  exit 1
fi
test -f LICENSE
test -f src/shelterboost_pipeline.py

echo "[2/6] Required v2 files (4-tab app, SW, health endpoint, attribution, demo media)"
REQUIRED_V2=(
  web/index.html
  web/styles.css
  web/js/shelterboost-core.js
  web/js/keepsake-canvas.js
  web/js/app.js
  web/sw.js
  web/api/health/index.html
  web/assets/ATTRIBUTION.md
  web/assets/demo/licenses.json
  web/data/demo_listings.json
)
for rel in "${REQUIRED_V2[@]}"; do
  test -f "$rel" || { echo "FAIL: missing required file $rel" >&2; exit 1; }
done
WEBP_COUNT="$(find web/assets/demo -maxdepth 1 -name '*.webp' -type f | wc -l | tr -d ' ')"
test "$WEBP_COUNT" -eq 14 || { echo "FAIL: expected 14 demo .webp portraits, found $WEBP_COUNT" >&2; exit 1; }
echo "required v2 files present; demo portraits: $WEBP_COUNT"

echo "[3/6] Verify web/models inventory matches the metadata gate"
test -f "web/models/shelterboost_meta.json"
test -f "web/models/$ADOPTION_ONNX"
UNEXPECTED="$(ls -1 web/models | grep -vE '^(shelterboost_adoption_int8\.onnx|shelterboost_meta\.json|shelterboost_pawpularity_int8\.onnx)$' || true)"
if [ -n "$UNEXPECTED" ]; then
  echo "FAIL: unexpected files in web/models: $UNEXPECTED" >&2
  exit 1
fi
if grep -q '"pawpularity_onnx_enabled": true' "web/models/shelterboost_meta.json"; then
  test -f "web/models/$PAW_ONNX" || { echo "FAIL: $PAW_ONNX missing while gate is enabled" >&2; exit 1; }
  echo "pawpularity onnx: shipped (gate enabled)"
else
  if [ -e "web/models/$PAW_ONNX" ]; then
    echo "FAIL: $PAW_ONNX present while pawpularity_onnx_enabled is false" >&2
    exit 1
  fi
  echo "pawpularity onnx: gated out of web/models, browser composition heuristic in use"
fi
MODELS_BYTES="$(du -sb web/models | awk '{print $1}')"
test "$MODELS_BYTES" -lt 15728640 || { echo "FAIL: web/models exceeds 15 MB budget ($MODELS_BYTES bytes)" >&2; exit 1; }
echo "web/models bytes: $MODELS_BYTES"

echo "[4/6] JS syntax check & Node unit tests"
if [ -z "$NODE_BIN" ] || [ ! -x "$NODE_BIN" ]; then
  echo "FAIL: node binary not found (set SHELTERBOOST_NODE_BIN)" >&2
  exit 1
fi
for js in web/js/shelterboost-core.js web/js/keepsake-canvas.js web/js/app.js web/sw.js; do
  "$NODE_BIN" --check "$js"
done
"$NODE_BIN" --test tests/core.test.mjs

echo "[5/6] Notebook JSON (nbformat 4.5) + Python AST validation"
python3 - <<'PY'
import ast
import json
import pathlib
import sys

nb_path = pathlib.Path("notebooks/shelterboost_validation_and_onnx.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))
assert nb.get("nbformat") == 4 and nb.get("nbformat_minor") == 5, "notebook must be nbformat 4.5"
cells = nb.get("cells", [])
assert len(cells) == 9, f"expected 9 cells, found {len(cells)}"
code_cells = 0
for idx, cell in enumerate(cells):
    assert cell.get("cell_type") in ("code", "markdown"), f"cell {idx} has invalid type"
    source = "".join(cell.get("source", []))
    assert source.strip(), f"cell {idx} is empty"
    if cell["cell_type"] == "code":
        ast.parse(source, filename=f"notebook_cell_{idx}")
        code_cells += 1
assert code_cells == 7, f"expected 7 code cells, found {code_cells}"
joined = "\n".join("".join(c.get("source", [])) for c in cells)
for marker in ("TODO", "FIXME", "XXX", "NotImplementedError", "PLACEHOLDER"):
    assert marker not in joined, f"stub marker in notebook: {marker}"
assert "Speed==4" in joined and "Speed>=3" in joined, "dual-target columns must be documented"
print(f"notebook OK: {len(cells)} cells ({code_cells} code), nbformat 4.5, all code cells parse")
PY

echo "[6/6] Remote ML pipeline self-test + pytest (optional; skipped with --local)"
if [ "$LOCAL_ONLY" -eq 1 ]; then
  echo "Skipping remote ML step (--local): environment requirement not exercised here."
else
  echo "Syncing code-only workspace to $REMOTE_HOST (NO data/)"
  if ! ssh -o ConnectTimeout=10 -o BatchMode=yes "$REMOTE_HOST" "mkdir -p $REMOTE_DIR/src $REMOTE_DIR/tests $REMOTE_DIR/web/js $REMOTE_DIR/web/models $REMOTE_DIR/models $REMOTE_DIR/artifacts"; then
    echo "ENVIRONMENT GAP: cannot reach remote host '$REMOTE_HOST' over ssh (timeout or unreachable)." >&2
    echo "ENVIRONMENT GAP: remote pytest/pipeline self-test were NOT run. Re-run with --local to verify the local suite only." >&2
    exit 2
  fi
  SYNC_PATHS=(LICENSE README.md src tests web)
  if [ -f "$ROOT/JAN10_SPRINT_PLAN.md" ]; then
    SYNC_PATHS+=(JAN10_SPRINT_PLAN.md)
  fi
  tar -cf - "${SYNC_PATHS[@]}" | ssh -o ConnectTimeout=10 "$REMOTE_HOST" "tar -xf - -C $REMOTE_DIR"
  if ! ssh -o ConnectTimeout=10 "$REMOTE_HOST" "cd $REMOTE_DIR && $REMOTE_PY src/shelterboost_pipeline.py --self-test --models-dir models --artifacts-dir artifacts && $REMOTE_PYTEST -q tests/test_shelterboost.py"; then
    echo "FAIL: remote pipeline self-test or pytest failed on $REMOTE_HOST" >&2
    exit 1
  fi
  REAL_METRICS_SHA="$(sha256sum artifacts/real_baseline_metrics.json 2>/dev/null | awk '{print $1}')"
  ssh -o ConnectTimeout=10 "$REMOTE_HOST" "cd $REMOTE_DIR && tar -cf - models/ artifacts/baseline_metrics.json" | tar -xf - -C "$ROOT"
  if [ -n "$REAL_METRICS_SHA" ]; then
    test "$(sha256sum artifacts/real_baseline_metrics.json | awk '{print $1}')" = "$REAL_METRICS_SHA"
  fi
  mkdir -p "$ROOT/web/models"
  cp -f "$ROOT/models/$ADOPTION_ONNX" "$ROOT/models/shelterboost_meta.json" "$ROOT/web/models/"
  if grep -q '"pawpularity_onnx_enabled": true' "$ROOT/models/shelterboost_meta.json" && [ -f "$ROOT/models/$PAW_ONNX" ]; then
    cp -f "$ROOT/models/$PAW_ONNX" "$ROOT/web/models/"
    echo "pawpularity onnx: shipped (int8 parity and Spearman gate cleared)"
  else
    rm -f "$ROOT/web/models/$PAW_ONNX"
    echo "pawpularity onnx: gated out of web/models, browser composition heuristic in use"
  fi
  SIZE_BYTES="$(du -sb "$ROOT/models" | awk '{print $1}')"
  echo "Total models dir bytes: $SIZE_BYTES"
  test "$SIZE_BYTES" -lt 15728640
  # Re-check the web/models gate after pulling fresh model outputs
  UNEXPECTED="$(ls -1 "$ROOT/web/models" | grep -vE '^(shelterboost_adoption_int8\.onnx|shelterboost_meta\.json|shelterboost_pawpularity_int8\.onnx)$' || true)"
  if [ -n "$UNEXPECTED" ]; then
    echo "FAIL: unexpected files in web/models after sync: $UNEXPECTED" >&2
    exit 1
  fi
  if grep -q '"pawpularity_onnx_enabled": true' "$ROOT/web/models/shelterboost_meta.json"; then
    test -f "$ROOT/web/models/$PAW_ONNX"
  elif [ -e "$ROOT/web/models/$PAW_ONNX" ]; then
    echo "FAIL: $PAW_ONNX present while pawpularity_onnx_enabled is false" >&2
    exit 1
  fi
fi

echo "ALL CHECKS PASSED"
