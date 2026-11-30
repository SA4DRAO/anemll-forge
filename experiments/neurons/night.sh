#!/bin/bash
# 03:00: the neuron atlas of the Ultimate-Heretic 27B and the first edit experiments, with the Forge server stopped so
# the streamed passes have the memory; then the server is restarted with its usual settings.
cd ~/anemll-forge/experiments/neurons
PY=../../.venv-quant/bin/python
H=$HOME/Models/heretic-forge
at=$(date -j -f "%Y-%m-%d %H:%M:%S" "${AT:-2026-11-29 03:00:00}" +%s)
echo "[$(date +%T)] waiting until $(date -r $at)"
while [ "$(date +%s)" -lt "$at" ]; do sleep 60; done
while pgrep -f "python diff.py" >/dev/null; do echo "[$(date +%T)] waiting for diff.py"; sleep 120; done
# don't cut off a reply in progress
until curl -s -m 5 localhost:8765/health | python3 -c "import json,sys; sys.exit(json.load(sys.stdin).get('decode_live') is not None)" 2>/dev/null; do
  curl -s -m 5 localhost:8765/health >/dev/null || break; sleep 30; done
echo "[$(date +%T)] stopping server"
../../scripts/qwen38_server.sh stop

echo "[$(date +%T)] atlas"
$PY atlas.py > atlas.log 2>&1 || echo "ATLAS FAILED (see atlas.log)"
$PY classify.py > classify.log 2>&1 || echo "CLASSIFY FAILED (see classify.log)"
tail -1 classify.log
if $PY pick_experiments.py > pick.log 2>&1; then
  cat pick.log
  echo "[$(date +%T)] edit experiments"
  SPEC=spec.json OUT=edit_result.json $PY edit.py > edit.log 2>&1 || echo "EDIT FAILED (see edit.log)"
else
  echo "PICK FAILED (see pick.log)"
fi

cp atlas/atlas.json page/atlas.json 2>/dev/null && echo "page data: atlas.json"
cp edit_result.json page/edits.json 2>/dev/null && echo "page data: edits.json"

echo "[$(date +%T)] restarting the Ultimate-Heretic server"
cd ~/anemll-forge
CTX=128K BUILD=$HOME/coreai-builds/ultimate_gptq_kv8 FORGE_BUNDLE=$H DRAFT=$H/drafter/all3/dflash2_lut4_gptq_nohead.aimodel \
  DRAFTER=$H/drafter/all3 PI_SYNC=0 START_WAIT_S=1 scripts/qwen38_server.sh start > /dev/null 2>&1
for i in $(seq 240); do curl -s -m 2 localhost:8765/health >/dev/null && break; sleep 15; done
curl -s -m 2 localhost:8765/health >/dev/null && echo "server up" || echo "SERVER NOT UP"
echo "[$(date +%T)] done"
