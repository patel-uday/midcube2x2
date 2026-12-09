#!/usr/bin/env bash
# watchdog.sh -- run one midcube2x2 experiment on a Colab GPU from a server, unattended.
#
#   ./watchdog.sh frontier8            # preset (seed 0, T4)
#   SEED=1 GPU=L4 ./watchdog.sh frontier5
#   QUICK=1 ./watchdog.sh frontier8    # ~10-minute test of the whole chain
#   ./watchdog.sh long_d8              # focused distance-8 run from run 3a's model
#                                      # (INIT_CKPT=... to start from another model)
#
# What it does, in a loop until the run finishes:
#   1. makes sure a Colab runtime called mc-<preset>-<seed> exists (creates one if not),
#      mounts Google Drive on it, uploads the code and starts run_experiment.py in the
#      background ON THE RUNTIME (so nothing depends on this server's connection);
#   2. every POLL seconds asks the runtime how the run is going, and copies
#      summary/history/checkpoints back to ~/midcube2x2/runs/<run> on this server;
#   3. if the runtime disappears (preempted, timed out, crashed) it makes a new one and
#      the run resumes from the last checkpoint (from Drive, or from the server copy);
#   4. when the run prints RUN COMPLETE it downloads the results, posts to Slack and
#      STOPS the runtime so it stops using credits.
# Run it inside tmux so it keeps going after you log out.
# Sign-in: run `colab usage` once by hand first; it must NOT ask for a code a second time.
#   It uses the gcloud (ADC) sign-in by default; COLAB_AUTH=oauth2 ./watchdog.sh ... switches.
set -uo pipefail

PRESET="${1:-frontier8}"
SEED="${SEED:-0}"
GPU="${GPU:-T4}"
QUICK="${QUICK:-0}"
POLL="${POLL:-300}"                   # seconds between checks
MAX_RESTARTS="${MAX_RESTARTS:-8}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "$0")" && pwd)}"
# where to send progress messages: a file holding one URL -- an ntfy topic (https://ntfy.sh/<topic>),
# a Slack incoming webhook or a Discord webhook
if [ -z "${WEBHOOK_FILE:-}" ]; then
  WEBHOOK_FILE="$HOME/.midcube_notify_url"; [ -s "$WEBHOOK_FILE" ] || WEBHOOK_FILE="$HOME/.midcube_slack_webhook"
fi

RUN="${PRESET}_seed${SEED}$([ "$QUICK" = 1 ] && echo _quick)"
SESSION="mc-${PRESET//_/-}-${SEED}$([ "$QUICK" = 1 ] && echo -q)"
LOCAL="$HOME/midcube2x2/runs/$RUN"
LOG="$LOCAL/watchdog.log"
mkdir -p "$LOCAL/checkpoints"
FILES=(cube2.py midpoint_data.py midpoint_model.py experiments.py run_experiment.py)

# Every colab call goes through these two helpers so ALL of them use the same sign-in
# (COLAB_AUTH, default adc = the gcloud login) and none can stop to ask for a code: they get
# no keyboard input (except exec, which reads the Python code from stdin), so a sign-in
# problem fails fast instead of hanging.
COLAB_AUTH="${COLAB_AUTH:-adc}"
COLAB_BIN="$(type -P colab || true)"
colab()  { if [ "${1:-}" = exec ]; then "$COLAB_BIN" --auth "$COLAB_AUTH" "$@"
           else "$COLAB_BIN" --auth "$COLAB_AUTH" "$@" </dev/null; fi; }
tcolab() { local t=$1; shift                       # tcolab SECONDS <colab args...>, with a time limit
           if [ "${1:-}" = exec ]; then timeout "$t" "$COLAB_BIN" --auth "$COLAB_AUTH" "$@"
           else timeout "$t" "$COLAB_BIN" --auth "$COLAB_AUTH" "$@" </dev/null; fi; }

log()   { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
slack() {
  log "$*"
  [ -s "$WEBHOOK_FILE" ] || return 0
  local url text; url=$(cat "$WEBHOOK_FILE"); text="[$RUN @ $(hostname -s)] $*"
  case "$url" in
    *hooks.slack.com*)         curl -s -m 15 -H 'Content-Type: application/json' \
                                 -d "$(printf '%s' "$text" | python3 -c 'import json,sys;print(json.dumps({"text":sys.stdin.read()}))')" "$url" ;;
    *discord.com/api/webhooks*) curl -s -m 15 -H 'Content-Type: application/json' \
                                 -d "$(printf '%s' "$text" | python3 -c 'import json,sys;print(json.dumps({"content":sys.stdin.read()}))')" "$url" ;;
    *)                         curl -s -m 15 -H 'Title: midcube2x2' --data-binary "$text" "$url" ;;
  esac >/dev/null 2>&1 || true
}
cx()    { tcolab 600 exec -s "$SESSION" "$@" 2>>"$LOCAL/colab_errors.log"; }   # python on the runtime (stdin or -f FILE)

remote_status() {   # prints STATE=<running|complete|failed|missing> then the last log lines
  cx <<'PY'
import os, subprocess
log, ex = "/content/run.log", "/content/run.exit"
tail = open(log).read().splitlines()[-6:] if os.path.exists(log) else []
done = os.path.exists(log) and "RUN COMPLETE" in open(log).read()
if done: state = "complete"
elif os.path.exists(ex): state = "failed"
elif os.path.exists("/content/run.pid") and os.path.exists(f"/proc/{open('/content/run.pid').read().strip()}"): state = "running"
else: state = "missing"
print("STATE=" + state)
for l in tail: print("  | " + l)
PY
}

remote_work_dir() {   # where results live on the runtime (Drive if mounted)
  cx <<'PY' | grep '^WORK=' | head -1 | cut -d= -f2-
import os
print("WORK=" + ("/content/drive/MyDrive/midcube2x2" if os.path.isdir("/content/drive/MyDrive") else "/content/midcube2x2"))
PY
}

pull_files() {   # copy results back to this server; $1 = also checkpoints (1/0)
  local base; base=$(remote_work_dir); [ -n "$base" ] || return 1
  for f in summary.txt results.json history.json; do
    tcolab 300 download -s "$SESSION" "$base/$RUN/$f" "$LOCAL/$f" >/dev/null 2>&1 || true
  done
  tcolab 300 download -s "$SESSION" "/content/run.log" "$LOCAL/run.log" >/dev/null 2>&1 || true
  if [ "${1:-0}" = 1 ]; then
    for f in last.pt best.pt; do
      tcolab 300 download -s "$SESSION" "$base/$RUN/checkpoints/$f" "$LOCAL/checkpoints/$f.tmp" >/dev/null 2>&1 \
        && mv "$LOCAL/checkpoints/$f.tmp" "$LOCAL/checkpoints/$f"
    done
  fi
}

start_runtime() {
  log "creating runtime $SESSION ($GPU)"
  colab stop -s "$SESSION" >/dev/null 2>&1 || true
  tcolab 900 new -s "$SESSION" --gpu "$GPU" >>"$LOCAL/colab_errors.log" 2>&1 || { slack "could not create a $GPU runtime (no GPU free or no credits?)"; return 1; }
  if tcolab 300 drivemount -s "$SESSION" >>"$LOCAL/colab_errors.log" 2>&1; then log "Drive mounted"; else slack "Drive mount FAILED -- results stay on the runtime and are copied to the server every check"; fi
  echo 'import os; os.makedirs("/content/code", exist_ok=True)' | cx >/dev/null || return 1
  for f in "${FILES[@]}"; do tcolab 600 upload -s "$SESSION" "$CODE_DIR/$f" "/content/code/$f" >/dev/null || { log "upload of $f failed"; return 1; }; done
  [ -s "$WEBHOOK_FILE" ] && tcolab 600 upload -s "$SESSION" "$WEBHOOK_FILE" /content/slack_webhook >/dev/null
  local base; base=$(remote_work_dir)
  # If the runtime has no checkpoint (Drive not mounted, or a new runtime) put back the server copy.
  if [ -s "$LOCAL/checkpoints/last.pt" ]; then
    local has; has=$(echo "import os;print('HAS' if os.path.exists('$base/$RUN/checkpoints/last.pt') else 'NO')" | cx | grep -o 'HAS\|NO')
    if [ "$has" = NO ]; then
      echo "import os;os.makedirs('$base/$RUN/checkpoints',exist_ok=True)" | cx >/dev/null
      for f in last.pt best.pt; do [ -s "$LOCAL/checkpoints/$f" ] && tcolab 600 upload -s "$SESSION" "$LOCAL/checkpoints/$f" "$base/$RUN/checkpoints/$f" >/dev/null; done
      # finished test results too, so a rerun after a crash in testing skips the parts already done
      [ -s "$LOCAL/results.json" ] && tcolab 600 upload -s "$SESSION" "$LOCAL/results.json" "$base/$RUN/results.json" >/dev/null
      log "restored checkpoints from the server copy"
    fi
  fi
  local extra="${EXTRA_ARGS:-}"; [ "$QUICK" = 1 ] && extra="$extra --quick"
  if [[ "$PRESET" == long_d* ]]; then
    # focused runs start from a trained model: put it (and its results, for the comparison) on the runtime
    echo "import os;os.makedirs('$base/init',exist_ok=True)" | cx >/dev/null
    tcolab 600 upload -s "$SESSION" "$INIT_CKPT" "$base/init/frontier8_seed0_best.pt" >/dev/null || { log "upload of the starting model failed"; return 1; }
    [ -s "$INIT_RESULTS" ] && tcolab 600 upload -s "$SESSION" "$INIT_RESULTS" "$base/init/frontier8_seed0_results.json" >/dev/null
    extra="$extra --init-ckpt $base/init/frontier8_seed0_best.pt"
    [ -s "$INIT_RESULTS" ] && extra="$extra --prev-results $base/init/frontier8_seed0_results.json"
  fi
  cx <<PY
import subprocess, os
for f in ("/content/run.exit",):
    if os.path.exists(f): os.remove(f)
cmd = "cd /content/code && python -u run_experiment.py --preset $PRESET --seed $SEED --base $base --slack-webhook-file /content/slack_webhook $extra >> /content/run.log 2>&1; echo \$? > /content/run.exit"
p = subprocess.Popen(["bash", "-c", cmd], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open("/content/run.pid", "w").write(str(p.pid))
print("launched pid", p.pid)
PY
}

# ---------------------------------------------------------------------------
type -P colab >/dev/null || { echo "colab CLI not found (pipx install google-colab-cli)"; exit 1; }
signin_ok=0
for i in 1 2 3; do tcolab 120 usage >/dev/null 2>&1 && { signin_ok=1; break; }; sleep 20; done
if [ $signin_ok -eq 0 ]; then
  echo "Colab sign-in is not working without a code (auth: $COLAB_AUTH)."
  echo "Run:  colab --auth $COLAB_AUTH usage   by hand and fix the sign-in first (see SETUP_VPS.md)."
  exit 1
fi
for f in "${FILES[@]}"; do [ -f "$CODE_DIR/$f" ] || { echo "missing $CODE_DIR/$f"; exit 1; }; done
if [[ "$PRESET" == long_d* ]]; then
  INIT_CKPT="${INIT_CKPT:-$HOME/midcube2x2/runs/frontier8_seed0/checkpoints/best.pt}"
  INIT_RESULTS="${INIT_RESULTS:-$HOME/midcube2x2/runs/frontier8_seed0/results.json}"
  [ -s "$INIT_CKPT" ] || { echo "starting model not found: $INIT_CKPT (set INIT_CKPT=...)"; exit 1; }
  echo "starting model: $INIT_CKPT"
fi
slack "watchdog started: preset $PRESET seed $SEED on $GPU (quick=$QUICK). Credits: $(colab usage 2>/dev/null | tr '\n' ' ' | cut -c1-120)"

restarts=0; checks=0; fails=0
while true; do
  out=$(remote_status 2>&1); rc=$?
  state=$(echo "$out" | grep -o 'STATE=[a-z]*' | head -1 | cut -d= -f2)
  if [ $rc -ne 0 ] || [ -z "$state" ]; then
    # Could not reach the runtime. A short network drop (common: the GPU may be on another
    # continent) must NOT kill a healthy run, so look before restarting anything.
    fails=$((fails + 1))
    sess=$(tcolab 90 sessions 2>&1); src=$?
    if [ $src -ne 0 ]; then where="unknown (could not list sessions)"
    elif echo "$sess" | grep -q -- "$SESSION"; then where="listed"
    else where="gone"; fi
    if [ $checks -eq 0 ] && [ $restarts -eq 0 ] && [ "$where" = gone ]; then
      state="noruntime"                                   # first start: nothing exists yet
    elif [ "$where" != gone ] && [ $fails -lt 8 ]; then
      log "could not reach the runtime (try $fails of 8; runtime $where) -- leaving the run alone, retrying in 60 s"
      [ $fails -eq 3 ] && slack "can't reach the runtime for a few minutes (network); training continues on Colab, still retrying"
      sleep 60; continue
    elif [ "$where" = gone ] && [ $fails -lt 2 ]; then
      log "runtime not in the session list -- double-checking in 60 s"; sleep 60; continue
    else
      state="noruntime"
    fi
  else
    [ $fails -ge 3 ] && slack "runtime reachable again; run continues"
    fails=0
  fi
  case "$state" in
    running)
      checks=$((checks + 1))
      newest=$(echo "$out" | sed -n '2,$p' | tail -1)
      [ "$newest" != "${last_logged:-}" ] && log "$newest"; last_logged="$newest"
      pull_files $(( checks % 3 == 0 ? 1 : 0 ))          # checkpoints every ~15 min
      ;;
    complete)
      pull_files 1
      slack "RUN COMPLETE. Files on the server in $LOCAL (and in Drive under midcube2x2/$RUN). Stopping the runtime."
      [ -s "$LOCAL/summary.txt" ] && { cat "$LOCAL/summary.txt"; echo; } | tee -a "$LOG"
      colab stop -s "$SESSION" >/dev/null 2>&1 || true
      slack "runtime stopped. Credits: $(colab usage 2>/dev/null | tr '\n' ' ' | cut -c1-120)"
      exit 0 ;;
    failed|missing|noruntime)
      if [ "$state" = failed ]; then
        pull_files 0
        slack "run stopped with an error on the runtime; last lines: $(tail -3 "$LOCAL/run.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
      elif [ $restarts -eq 0 ] && [ $checks -eq 0 ]; then :   # first pass: nothing launched yet
      else
        slack "runtime lost or run not running (state: $state, unreachable $fails times) -- starting a new one, the run resumes from its last checkpoint"
      fi
      restarts=$((restarts + 1))
      if [ $restarts -gt $MAX_RESTARTS ]; then
        slack "GIVING UP after $MAX_RESTARTS restarts. Stopping the runtime. Check $LOG"
        colab stop -s "$SESSION" >/dev/null 2>&1 || true; exit 1
      fi
      if [ "$state" = failed ] && [ $restarts -ge 3 ]; then
        # the same error three times is a bug, not bad luck: stop paying for it
        slack "same run failed $restarts times -- stopping so credits are not wasted. See $LOCAL/run.log"
        colab stop -s "$SESSION" >/dev/null 2>&1 || true; exit 1
      fi
      fails=0
      start_runtime || { log "start failed, retrying in $POLL s"; }
      ;;
  esac
  sleep "$POLL"
done
