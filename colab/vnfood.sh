#!/usr/bin/env bash
# Drive Colab from the terminal with the Colab CLI (pip/uv package: google-colab-cli).
# Nothing large is stored locally: data lives on Google Drive, training runs on the Colab VM,
# and outputs are written straight to Drive (MyDrive/CS114-VNFood/runs/<run>).
#
#   ./colab/vnfood.sh up [GPU]           new session (default L4) + mount Drive + upload code + install deps + prepare data
#   ./colab/vnfood.sh sync               re-upload code after local edits
#   ./colab/vnfood.sh smoke CONFIG       1-epoch run on 64 images/split to check the pipeline
#   ./colab/vnfood.sh train CONFIG [..]  full training, e.g. ./colab/vnfood.sh train effnetv2s
#   ./colab/vnfood.sh resize             (re)build the short-side-384 local copy used for training
#   ./colab/vnfood.sh eda                run EDA + duplicate/leakage audit -> writes splits_clean.csv
#   ./colab/vnfood.sh gpu                show GPU status
#   ./colab/vnfood.sh down               stop the session (stop paying compute units)
set -euo pipefail
S="${VNFOOD_SESSION:-vnfood}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRIVE_DIR="/content/drive/MyDrive/CS114-VNFood"

pyexec() {  # run Python code (stdin) on the VM, no output timeout
  colab exec -s "$S" --timeout 0
}

sync_code() {
  local tgz; tgz="$(mktemp --suffix=.tgz)"
  tar czf "$tgz" -C "$ROOT" src configs scripts requirements.txt
  colab upload -s "$S" "$tgz" /content/code.tgz
  rm -f "$tgz"
  pyexec <<'EOF'
import shutil, tarfile, os
shutil.rmtree('/content/code', ignore_errors=True); os.makedirs('/content/code')
tarfile.open('/content/code.tgz').extractall('/content/code'); os.remove('/content/code.tgz')
print('code synced:', os.listdir('/content/code'))
EOF
}

run_streaming() {  # $1 = log name, rest = command run inside /content/code, tee'd to Drive
  local log="$1"; shift
  local cmd; cmd="$(printf '%q ' "$@")"
  pyexec <<EOF
import subprocess, os, sys
os.makedirs('$DRIVE_DIR/logs', exist_ok=True)
with open('$DRIVE_DIR/logs/$log.log', 'a') as f:
    p = subprocess.Popen(['bash', '-lc', '''cd /content/code && $cmd'''],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True); f.write(line); f.flush()
    rc = p.wait()
print('EXIT', rc)
if rc: raise SystemExit(rc)
EOF
}

case "${1:-}" in
  up)
    GPU="${2:-L4}"
    colab new -s "$S" --gpu "$GPU"
    colab drivemount -s "$S"
    sync_code
    colab install -s "$S" -r "$ROOT/requirements.txt"
    run_streaming prepare_data python scripts/prepare_data.py
    run_streaming resize_cache python scripts/resize_cache.py
    ;;
  sync)  sync_code ;;
  prepare) run_streaming prepare_data python scripts/prepare_data.py ;;
  resize) run_streaming resize_cache python scripts/resize_cache.py ;;
  eda) run_streaming eda_and_dedup python scripts/eda_and_dedup.py ;;
  smoke)
    cfg="${2:?config name, e.g. effnetv2s}"
    run_streaming "smoke_$cfg" python -m src.train --config "configs/$cfg.yaml" --epochs 1 --limit 64 --run-name "smoke_$cfg"
    ;;
  train)
    cfg="${2:?config name, e.g. effnetv2s}"; shift 2
    run_streaming "train_$cfg" python -m src.train --config "configs/$cfg.yaml" "$@"
    ;;
  gpu)   echo '!nvidia-smi' | colab exec -s "$S" ;;
  down)  colab stop -s "$S" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
