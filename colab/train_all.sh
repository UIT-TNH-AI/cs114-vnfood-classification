#!/usr/bin/env bash
# Train all three models one after another on the current Colab session, retrying (resume) on failures,
# then stop the VM. Meant to be launched detached:
#   setsid nohup ./colab/train_all.sh > train_all.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS="${MODELS:-effnetv2s vit_b16 cnn_scratch}"

./colab/vnfood.sh sync || exit 1
colab install -s "${VNFOOD_SESSION:-vnfood}" -r requirements.txt || exit 1
./colab/vnfood.sh prepare || exit 1
./colab/vnfood.sh resize || exit 1

for m in $MODELS; do
  for try in 1 2 3; do
    echo "===== $m (try $try) $(date '+%F %T')"
    if ./colab/vnfood.sh train "$m"; then echo "===== $m DONE $(date '+%F %T')"; break; fi
    echo "===== $m FAILED try $try, retrying in 60s (resumes from last.pt)"
    sleep 60
  done
done

echo "===== ALL FINISHED $(date '+%F %T')"
[ "${KEEP_VM:-0}" = "1" ] || ./colab/vnfood.sh down
