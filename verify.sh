#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

REMOTE_HOST="petfinder-ai-fur-good"
REMOTE_DIR="/home/ubuntu/work/petfinder-ai-fur-good"
REMOTE_PY="$REMOTE_DIR/.venv/bin/python"
REMOTE_PYTEST="$REMOTE_DIR/.venv/bin/pytest"

ADOPTION_ONNX="shelterboost_adoption_int8.onnx"
PAW_ONNX="shelterboost_pawpularity_int8.onnx"

echo "[1/6] Static hygiene: zero API keys, zero petfinder.my scraping"
if grep -rnE '(KGAT_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})' src/ web/ tests/ 2>/dev/null; then
  echo "FAIL: hardcoded secret pattern detected" >&2
  exit 1
fi
if grep -rnE '(requests\.get|urlopen|fetch\(|curl ).*petfinder\.my' src/ web/ tests/ 2>/dev/null; then
  echo "FAIL: live petfinder.my scraping detected" >&2
  exit 1
fi
test -f LICENSE
test -f src/shelterboost_pipeline.py
test -f web/index.html
test -f web/styles.css
test -f web/js/shelterboost-core.js
test -f web/js/app.js
test -f web/data/demo_listings.json

echo "[2/6] Sync code-only workspace to $REMOTE_HOST (NO data/)"
ssh -o ConnectTimeout=10 "$REMOTE_HOST" "mkdir -p $REMOTE_DIR/src $REMOTE_DIR/tests $REMOTE_DIR/web/js $REMOTE_DIR/web/data $REMOTE_DIR/models $REMOTE_DIR/artifacts"
SYNC_PATHS=(LICENSE README.md src tests web)
if [ -f "$ROOT/JAN10_SPRINT_PLAN.md" ]; then
  SYNC_PATHS+=(JAN10_SPRINT_PLAN.md)
fi
tar -cf - "${SYNC_PATHS[@]}" | ssh -o ConnectTimeout=10 "$REMOTE_HOST" "tar -xf - -C $REMOTE_DIR"

echo "[3/6] Run ML pipeline self-test + int8 ONNX export + pytest on $REMOTE_HOST"
ssh -o ConnectTimeout=10 "$REMOTE_HOST" "cd $REMOTE_DIR && $REMOTE_PY src/shelterboost_pipeline.py --self-test --models-dir models --artifacts-dir artifacts && $REMOTE_PYTEST -q tests/test_shelterboost.py"

echo "[4/6] Pull compact distilled models/artifacts (<15 MB) back to local web/"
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

echo "[5/6] Verify web/models inventory matches the metadata gate"
test -f "$ROOT/web/models/shelterboost_meta.json"
test -f "$ROOT/web/models/$ADOPTION_ONNX"
UNEXPECTED="$(ls -1 "$ROOT/web/models" | grep -vE '^(shelterboost_adoption_int8\.onnx|shelterboost_meta\.json|shelterboost_pawpularity_int8\.onnx)$' || true)"
if [ -n "$UNEXPECTED" ]; then
  echo "FAIL: unexpected files in web/models: $UNEXPECTED" >&2
  exit 1
fi
if grep -q '"pawpularity_onnx_enabled": true' "$ROOT/web/models/shelterboost_meta.json"; then
  test -f "$ROOT/web/models/$PAW_ONNX"
else
  if [ -e "$ROOT/web/models/$PAW_ONNX" ]; then
    echo "FAIL: $PAW_ONNX present while pawpularity_onnx_enabled is false" >&2
    exit 1
  fi
fi

echo "[6/6] JS syntax check & Node unit tests"
NODE_BIN="/home/dell/.nvm/versions/node/v22.23.5/bin/node"
"$NODE_BIN" --check web/js/shelterboost-core.js
"$NODE_BIN" --check web/js/app.js
"$NODE_BIN" --test tests/core.test.mjs

echo "ALL CHECKS PASSED"
