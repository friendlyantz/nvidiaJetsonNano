#!/usr/bin/env bash
# Laptop <-> Jetson for the kite model; run through the mise tasks (mise.toml
# at the repo root).
# The Jetson's address goes in mise.local.toml at the repo root (not in git,
# the repo is public):
#
#   [env]
#   KITECAM_HOST = "user@address"
#   KITECAM_SSH_OPTS = ""   # optional extra ssh options
set -euo pipefail
: "${KITECAM_HOST:?Set KITECAM_HOST (user@address of the Jetson) in mise.local.toml at the repo root}"
DATA="${KITECAM_DATA:-$HOME/kitecam-data}"
read -r -a OPTS <<< "${KITECAM_SSH_OPTS:-}"
ssh_jetson() { ssh ${OPTS[@]+"${OPTS[@]}"} "$KITECAM_HOST" "$@"; }
RSYNC_SSH="ssh ${KITECAM_SSH_OPTS:-}"
MODELS=/srv/kitecam/models

case "${1:-}" in
sync)
    # Snapshot the databases while holding off writers for a moment: the
    # Jetson has no sqlite3 tool and its Python 3.6 has no backup().
    ssh_jetson 'python3 -' <<'PY'
import os, shutil, sqlite3
os.makedirs("/tmp/kitecam-sync", exist_ok=True)
for name in ("kitecam.db", "tracks.db", "wind.db"):
    src = "/srv/kitecam/data/" + name
    conn = sqlite3.connect(src, timeout=30, isolation_level=None)
    conn.execute("BEGIN IMMEDIATE")
    shutil.copyfile(src, "/tmp/kitecam-sync/" + name)
    conn.execute("ROLLBACK")
PY
    mkdir -p "$DATA"
    rsync -a -e "$RSYNC_SSH" "$KITECAM_HOST:/tmp/kitecam-sync/" "$DATA/"
    # The crops' loops (*_loop.gif) are for the labelling page only.
    rsync -a -e "$RSYNC_SSH" --exclude '*_loop.gif' "$KITECAM_HOST:/srv/kitecam/data/candidates" \
        "$KITECAM_HOST:/srv/kitecam/data/recordings" "$DATA/"
    ssh_jetson 'rm -r /tmp/kitecam-sync'
    python - "$DATA/kitecam.db" <<'PY'
import sqlite3, sys
rows = sqlite3.connect(sys.argv[1]).execute(
    "SELECT substr(taken, 1, 10), SUM(label = 1), SUM(label = 3), SUM(label = 0), SUM(label IS NULL)"
    " FROM candidates GROUP BY 1 ORDER BY 1").fetchall()
print("%-10s %6s %6s %9s %10s" % ("day", "kites", "riders", "not kite", "unlabelled"))
for r in rows:
    print("%-10s %6d %6d %9d %10d" % r)
PY
    echo "copied to $DATA"
    ;;
deploy)
    model="${2:-$DATA/models/kite.onnx}"
    [ -f "$model" ] || { echo "no model at $model: run mise run train first" >&2; exit 1; }
    # Upload under a temporary name and rename it into place, so the live
    # detector never loads a half-copied file. The old model is kept for
    # mise run rollback.
    scp -q ${OPTS[@]+"${OPTS[@]}"} "$model" "$KITECAM_HOST:$MODELS/kite.onnx.new"
    ssh_jetson "cd $MODELS && if [ -f kite.onnx ]; then cp kite.onnx kite.prev.onnx; fi && mv kite.onnx.new kite.onnx && md5sum kite.onnx"
    md5 -q "$model"
    echo "live: the detector loads it at its next check (daylight only)"
    ;;
live)
    # A copy of the live model, to compare candidates with and to mine with.
    mkdir -p "$DATA/models"
    scp -q ${OPTS[@]+"${OPTS[@]}"} "$KITECAM_HOST:$MODELS/kite.onnx" "$DATA/models/live.onnx"
    md5 -q "$DATA/models/live.onnx" 2>/dev/null || md5sum "$DATA/models/live.onnx"
    ;;
rollback)
    ssh_jetson "cd $MODELS && cp kite.prev.onnx kite.onnx.new && mv kite.onnx.new kite.onnx && echo 'back to the previous model'"
    ;;
video)
    # A day of the all-day video (webcam/app.py VIDEO_DIR), or the files
    # starting in one hour: video YYYY-MM-DD [HH]. A whole day is ~12 GB.
    day="${2:-}" hour="${3:-}"
    [[ "$day" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ && "$hour" =~ ^([0-9]{2})?$ ]] \
        || { echo "usage: $0 video YYYY-MM-DD [HH]" >&2; exit 2; }
    mkdir -p "$DATA/video/$day"
    rsync -a -e "$RSYNC_SSH" --include="${hour}*" --exclude='*' \
        "$KITECAM_HOST:/srv/kitecam/video/$day/" "$DATA/video/$day/"
    ls -lh "$DATA/video/$day"
    ;;
*)
    echo "usage: $0 sync | live | deploy [model.onnx] | rollback | video YYYY-MM-DD [HH]" >&2
    exit 2
    ;;
esac
