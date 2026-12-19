#!/bin/zsh
# Hand the Muse work to local Qwen when Claude can't continue (usage limit). Runs as a plain background loop:
#   nohup tools/qwen_handoff/watch.sh >> ~/muse-work/qwen-watch.log 2>&1 &
# Every 10 min: if ~/muse-work/HANDOFF exists (Claude creates it when its usage is nearly out; delete it to stop),
# and no Muse ANE job is running, start the Forge Qwen server if needed, then run each task in
# ~/muse-work/qwen-queue/*.md (oldest first) with qwen_task.py inside a git worktree of feat/muse-ane, commit there,
# and move the task to qwen-queue/done/. A task file may start with a line "check: <cmd>" (must pass before done).
# Qwen's commits land on branch qwen/muse-<task> for Claude (or you) to review; nothing is pushed or merged.
set -u
Q=~/muse-work/qwen-queue; mkdir -p $Q/done
REPO=/Users/sa4drao/anemll-forge-muse
HERE=${0:A:h}
while true; do
  if [[ -f ~/muse-work/HANDOFF ]] && ! pgrep -f 'muse_(coreai_build|ane_run)|llama-(bench|server).*Muse' >/dev/null; then
    for t in $(/bin/ls -tr $Q/*.md 2>/dev/null); do
      [[ -f ~/muse-work/HANDOFF ]] || break
      if ! curl -sf -m 5 127.0.0.1:8765/health >/dev/null; then
        echo "$(date '+%F %T') starting Forge Qwen"; ~/anemll-forge-start.sh start
        for i in {1..60}; do curl -sf -m 5 127.0.0.1:8765/health >/dev/null && break; sleep 10; done
      fi
      name=${t:t:r}; wt=~/muse-work/wt-$name
      [[ -d $wt ]] || git -C $REPO worktree add -q -b qwen/muse-$name $wt feat/muse-ane
      for v in .venv .venv-convert; do [[ -e $wt/$v ]] || ln -s /Users/sa4drao/anemll-forge/$v $wt/$v; done
      chk=$(sed -n 's/^check: //p' $t | head -1)
      echo "$(date '+%F %T') qwen task $name (check: ${chk:-none})"
      python3 $HERE/qwen_task.py $wt $t --max-steps 120 ${chk:+--check "$chk"} > $Q/done/$name.log 2>&1
      mv $t $Q/done/; echo "$(date '+%F %T') done $name: $(tail -1 $Q/done/$name.log)"
    done
  fi
  sleep 600
done
