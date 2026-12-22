#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "[1/5] Static hygiene: zero API keys, zero petfinder.my scraping"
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

echo "[2/5] Sync code-only workspace to antigravity (NO data/)"
REMOTE_DIR="/home/dell/work/competitions-2027/petfinder-ai-fur-good"
ssh -o ConnectTimeout=10 antigravity "mkdir -p $REMOTE_DIR/src $REMOTE_DIR/tests $REMOTE_DIR/web/js $REMOTE_DIR/web/data $REMOTE_DIR/models $REMOTE_DIR/artifacts"
tar -cf - LICENSE README.md src/ tests/ web/ | ssh -o ConnectTimeout=10 antigravity "tar -xf - -C $REMOTE_DIR"

echo "[3/5] Run ML pipeline self-test + int8 ONNX export + pytest on antigravity"
ssh -o ConnectTimeout=10 antigravity "cd $REMOTE_DIR && /home/dell/work/competitions-2027/.venv/bin/python src/shelterboost_pipeline.py --self-test --models-dir models --artifacts-dir artifacts && /home/dell/work/competitions-2027/.venv/bin/pytest -q tests/test_shelterboost.py"

echo "[4/5] Pull compact distilled models/artifacts (<15 MB) back to local web/"
ssh -o ConnectTimeout=10 antigravity "cd $REMOTE_DIR && tar -cf - models/ artifacts/baseline_metrics.json" | tar -xf - -C "$ROOT"
mkdir -p "$ROOT/web/models"
cp -f "$ROOT"/models/*.onnx "$ROOT"/models/shelterboost_meta.json "$ROOT/web/models/"
SIZE_BYTES="$(du -sb "$ROOT/models" | awk '{print $1}')"
echo "Total models dir bytes: $SIZE_BYTES"
test "$SIZE_BYTES" -lt 15728640

echo "[5/5] JS syntax check & Node unit tests"
NODE_BIN="/home/dell/.nvm/versions/node/v22.23.5/bin/node"
"$NODE_BIN" --check web/js/shelterboost-core.js
"$NODE_BIN" --check web/js/app.js
"$NODE_BIN" --test tests/core.test.mjs

echo "ALL CHECKS PASSED"
