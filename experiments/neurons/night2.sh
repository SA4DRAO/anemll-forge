#!/bin/bash
# Looped-depth experiments (loop.py eval + replies) and a stronger refusal-direction sweep, with the Forge server
# stopped; then the server is restarted with its usual settings.
cd ~/anemll-forge/experiments/neurons
PY=../../.venv-quant/bin/python
H=$HOME/Models/heretic-forge
echo "[$(date +%T)] stopping server"
../../scripts/qwen38_server.sh stop
echo "[$(date +%T)] loop eval"
$PY loop.py > loop_eval.log 2>&1 && grep -E "nll|done" loop_eval.log || echo "LOOP EVAL FAILED (see loop_eval.log)"
if [ -f loop_eval.json ]; then
  echo "[$(date +%T)] loop replies"
  MODE=gen $PY loop.py > loop_gen.log 2>&1 && tail -1 loop_gen.log || echo "LOOP GEN FAILED (see loop_gen.log)"
fi
echo "[$(date +%T)] refusal sweep"
SPEC=spec_refusal.json OUT=edit_refusal.json $PY edit.py > edit_refusal.log 2>&1 && tail -1 edit_refusal.log \
  || echo "REFUSAL SWEEP FAILED (see edit_refusal.log)"
echo "[$(date +%T)] restarting the Ultimate-Heretic server"
cd ~/anemll-forge
CTX=128K BUILD=$HOME/coreai-builds/ultimate_gptq_kv8 FORGE_BUNDLE=$H DRAFT=$H/drafter/all3/dflash2_lut4_gptq_nohead.aimodel \
  DRAFTER=$H/drafter/all3 PI_SYNC=0 START_WAIT_S=1 scripts/qwen38_server.sh start > /dev/null 2>&1
for i in $(seq 240); do curl -s -m 2 localhost:8765/health >/dev/null && break; sleep 15; done
curl -s -m 2 localhost:8765/health >/dev/null && echo "server up" || echo "SERVER NOT UP"
echo "[$(date +%T)] done"
