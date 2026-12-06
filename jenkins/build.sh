#!/bin/bash
# Jenkins freestyle job "fa23-bcs-085-food101", Execute shell. (Copy of the script pasted in the job.)
# Credentials bound by Jenkins: KAGGLE_API_TOKEN (secret text), DOCKER_USER + DOCKER_PASS (username/password).
set -euo pipefail

KAGGLE_USER=noumanzahid85
BATCH_DS=$KAGGLE_USER/fa23-bcs-085-batch
CKPT_DS=$KAGGLE_USER/fa23-bcs-085-checkpoint
KERNEL=$KAGGLE_USER/fa23-bcs-085-train
IMAGE=noumandockeruser65/fa23-bcs-085-food101
APP_URL=http://localhost:8000

# Wait until the newest version of dataset $1 is processed and holds file $2.
wait_dataset() {
  for i in $(seq 1 60); do
    if [ "$(kaggle datasets status "$1" 2>&1 | tail -1)" = "ready" ] && kaggle datasets files "$1" 2>&1 | grep -q "^$2 "; then
      echo "dataset $1 ready with $2"; return 0
    fi
    sleep 10
  done
  echo "ERROR: dataset $1 not ready with $2 after 10 min"; return 1
}

new_dataset_version() {  # $1 = dataset id, $2 = folder, $3 = message
  printf '{"title": "%s", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "${1#*/}" "$1" > "$2/dataset-metadata.json"
  kaggle datasets version -q -p "$2" -m "$3"
}

echo "== Step 1: new batch in the latest commit?"
BATCHES=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- 'data/*.csv')
if [ -z "$BATCHES" ]; then
  echo "No new or changed data/*.csv in this commit. Nothing to retrain."
  exit 0
fi
BATCH=$(echo "$BATCHES" | sort | tail -n 1)
[ "$(echo "$BATCHES" | wc -l)" -gt 1 ] && echo "WARNING: several batch files in this commit, using $BATCH"
NAME=$(basename "$BATCH" .csv)
echo "Batch file: $BATCH ($(wc -l < "$BATCH") lines incl. header)"
rm -rf batch_ds && mkdir batch_ds && cp "$BATCH" batch_ds/
new_dataset_version "$BATCH_DS" batch_ds "$NAME (Jenkins build $BUILD_NUMBER)"
wait_dataset "$BATCH_DS" "$NAME.csv"

echo "== Step 2: start retraining on Kaggle (GPU T4 x2)"
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

echo "== Step 3: wait for the Kaggle run (timeout 40 min)"
START=$(date +%s); SEEN=0; LAST=""
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 | tail -1)
  M=$(( ($(date +%s) - START) / 60 ))
  case "$S" in *QUEUED*|*RUNNING*) SEEN=1 ;; esac  # until then, status still shows the previous run
  [ $SEEN = 1 ] && [ "$S" != "$LAST" ] && echo "[$M min] $S" && LAST=$S
  case "$S" in
    *COMPLETE*) [ $SEEN = 1 ] && break ;;
    *ERROR*|*CANCEL*) [ $SEEN = 1 ] && { echo "ERROR: Kaggle run failed"; exit 1; } ;;
  esac
  [ $M -ge 40 ] && { echo "ERROR: Kaggle run not finished after 40 min"; exit 1; }
  sleep 30
done
echo "Kaggle run finished after $M min"

echo "== Step 4: download model.pt and metrics.json"
rm -rf out && mkdir out
kaggle kernels output "$KERNEL" -p out/ -q
ls -l out/model.pt out/metrics.json
cat out/metrics.json; echo
GOT=$(python3 -c 'import json; print(json.load(open("out/metrics.json"))["trained_on_batch"])')
[ "$GOT" = "$NAME" ] || { echo "ERROR: Kaggle output was trained on '$GOT', expected '$NAME'"; exit 1; }

echo "== Gate: new model vs served model"
NEW=$(python3 -c 'import json; print(json.load(open("out/metrics.json"))["accuracy"])')
CUR=$(curl -sf --max-time 10 "$APP_URL/accuracy" | python3 -c 'import json,sys; print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
echo "new accuracy: $NEW   served accuracy: $CUR   (app down counts as 0)"

if python3 -c 'import sys; sys.exit(0 if round(float(sys.argv[1]), 4) > round(float(sys.argv[2]), 4) else 1)' "$NEW" "$CUR"; then
  VERSION=build-$BUILD_NUMBER
  python3 - "$VERSION" <<'PY'
import json, sys
m = json.load(open('out/metrics.json'))
m['model_version'] = sys.argv[1]
json.dump(m, open('out/metrics.json', 'w'), indent=2)
PY
  echo "Better: deploying $VERSION"

  echo "-- upload model.pt as new checkpoint version"
  rm -rf ckpt_ds && mkdir ckpt_ds && cp out/model.pt out/metrics.json train.txt test.txt ckpt_ds/
  new_dataset_version "$CKPT_DS" ckpt_ds "$VERSION: $NAME, accuracy $NEW"

  echo "-- docker build and push :latest and :$VERSION"
  docker build -q -t "$IMAGE:latest" -t "$IMAGE:$VERSION" .
  echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin
  docker push -q "$IMAGE:$VERSION"
  docker push -q "$IMAGE:latest"
  docker logout

  echo "-- replace the running container"
  docker rm -f food101 || true
  docker run -d --restart always --name food101 -p 8000:8000 "$IMAGE:$VERSION"
  for i in $(seq 1 60); do curl -sf "$APP_URL/accuracy" | grep -q "\"$VERSION\"" && break; sleep 2; done
  curl -s "$APP_URL/accuracy"; echo
  docker image prune -f > /dev/null
  # shortcut: checks "ready" + model.pt, not the version number; fine for one batch at a time, upgrade if batches come minutes apart.
  wait_dataset "$CKPT_DS" model.pt  # next retrain must start from this model
  echo "model deployed"
else
  echo "Not better: nothing uploaded, built or pushed"
  echo "model rejected"
fi
