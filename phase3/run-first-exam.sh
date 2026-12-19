#!/usr/bin/env bash
# ============================================================================
# PLE Phase 3 - FIRST PRACTICE EXAM (one command, inside the founder's
# GitHub Codespace "crispy cod", repo jhaiortega-alt/house-harness).
#
#   bash phase3/run-first-exam.sh
#
# What it does, in plain words:
#   STEP 1/5 checks the room (memory, disk, the two sealed keys, Docker).
#   STEP 2/5 makes sure the kit's tools (uv + Harbor) are present.
#   STEP 3/5 fetches the public PLE kit into ~/ple-exam (OUTSIDE this repo).
#   STEP 4/5 starts the model translator (LiteLLM) with the practice brain
#            and proves the brain answers before anything long begins.
#   STEP 5/5 launches the exam in the background and returns control.
#            The exam logs to phase3-results/first-exam.log; when it ends,
#            phase3-results/SCORE.txt holds the official score.
#
# Law of the house, enforced here: the gated exam tasks are downloaded by
# the kit itself into ~/ple-exam / ~/.cache/plebench - both OUTSIDE this
# repository's workspace - and are never committed, pushed, or copied into
# the repo. The Hugging Face token is read from the environment (a
# Codespaces secret the founder seated himself) and is only ever sent to
# huggingface.co by the kit. No secret value is ever printed.
# ============================================================================
set -u

TASK_ID="data-hall-mep-routing"
KIT_REPO="https://github.com/google-research/ple.git"

ENTRY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="$ENTRY/phase3-results"
LOG="$RESULTS_DIR/first-exam.log"
SCORE_FILE="$RESULTS_DIR/SCORE.txt"
SCRATCH="$HOME/ple-exam"
KIT_DIR="$SCRATCH/ple-kit"
RUN_OUT="$SCRATCH/runs/first-exam"
ENV_FILE="$SCRATCH/local.env"
PROXY_LOG="$SCRATCH/litellm.log"
PROXY_CFG="$SCRATCH/litellm-config.yaml"
PROXY_PID_FILE="$SCRATCH/litellm.pid"

export PATH="$HOME/.local/bin:$PATH"

say() { printf '%s\n' "$*"; }
banner() {
  say ""
  say "================================================================"
  say "$*"
  say "================================================================"
}
die() {
  say ""
  say "STOPPED: $*"
  say "(Nothing is broken beyond repair. Screenshot this message for Jhayric.)"
  exit 1
}

mkdir -p "$RESULTS_DIR" "$SCRATCH"

# If an exam is already running, do not start a second one - just say how
# to watch the one that is alive.
if pgrep -f "eval/run.py" >/dev/null 2>&1; then
  banner "AN EXAM IS ALREADY RUNNING IN THIS ROOM"
  say "Watch it live with:"
  say "    tail -f phase3-results/first-exam.log"
  say "When it finishes, the score lands in:"
  say "    phase3-results/SCORE.txt"
  exit 0
fi

# ---------------------------------------------------------------- STEP 1/5
banner "STEP 1/5 - Checking the room (memory, disk, keys, Docker)"
say "House (this repo):  $ENTRY"
say "Exam scratch space: $SCRATCH  (outside the repo - the exam papers live there only)"
say ""
df -h "$HOME" | tail -1 | awk '{print "Disk:  " $4 " free of " $2 " on the room filesystem"}'
free -h | awk '/^Mem:/ {print "Memory: " $2 " total, " $7 " available"}'

MEM_GB=$(awk '/^MemTotal:/ {printf "%d", $2/1024/1024}' /proc/meminfo)
if [ "${MEM_GB:-0}" -lt 12 ]; then
  die "This room has only about ${MEM_GB} GB of memory - too small for even the smallest exam (needs the 4-core / 16 GB machine). Delete this codespace at https://github.com/codespaces and create a new one with the 4-core machine, then paste the command again."
fi
DISK_FREE_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')
if [ "${DISK_FREE_GB:-0}" -lt 15 ]; then
  die "Only ${DISK_FREE_GB} GB of disk free (need about 15 GB for the exam machinery). If an old codespace is cluttering this account, delete it at https://github.com/codespaces - or screenshot this for Jhayric."
fi

KEYS_OK=1
if [ -n "${HF_TOKEN:-}" ]; then
  say "Key check: HF_TOKEN is in the room (value never shown)."
else
  say "Key check: HF_TOKEN is MISSING."
  KEYS_OK=0
fi
if [ -n "${GEMINI_API_KEY:-}" ]; then
  say "Key check: GEMINI_API_KEY is in the room (value never shown)."
else
  say "Key check: GEMINI_API_KEY is MISSING."
  KEYS_OK=0
fi
if [ "$KEYS_OK" != "1" ]; then
  die "A sealed key is missing. The two Codespaces secrets (HF_TOKEN and GEMINI_API_KEY) must be seated for THIS repo at https://github.com/jhaiortega-alt/house-harness/settings/secrets/codespaces - after seating or changing a secret, RESTART this codespace (github.com/codespaces, the ... menu, Stop, then reopen) so it picks the secrets up, then paste the command again."
fi

if docker info >/dev/null 2>&1; then
  say "Docker: running."
else
  say "Docker: installed but the engine is asleep - trying to wake it..."
  sudo service docker start >/dev/null 2>&1 || true
  sleep 3
  if ! docker info >/dev/null 2>&1; then
    (sudo dockerd >"$SCRATCH/dockerd.log" 2>&1 &) || true
    for _ in 1 2 3 4 5 6; do
      sleep 5
      docker info >/dev/null 2>&1 && break
    done
  fi
  if docker info >/dev/null 2>&1; then
    say "Docker: awake now."
  else
    die "Docker is not available inside this codespace, and the exam machinery cannot run without it. The remedy: this repo needs a .devcontainer with the docker-in-docker feature, then the codespace must be rebuilt (Command Palette: 'Codespaces: Rebuild Container'). Tell Jhayric - the crew will add the .devcontainer; do not wrestle with it yourself."
  fi
fi

# ---------------------------------------------------------------- STEP 2/5
banner "STEP 2/5 - The kit's tools (uv and Harbor 0.20.0)"
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv (the kit's tool manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || die "uv would not install - check the room's internet, then paste the command again."
fi
say "uv: $(uv --version 2>/dev/null | head -1)"
if harbor --version 2>/dev/null | grep -q "0.20.0"; then
  say "Harbor: 0.20.0 already present (the exam-hall usher)."
else
  say "Installing Harbor 0.20.0 (the exam-hall usher the kit requires)..."
  uv tool install harbor==0.20.0 --with websockets >/dev/null 2>&1 \
    || uv tool install --force harbor==0.20.0 --with websockets >/dev/null 2>&1 \
    || die "Harbor would not install - screenshot this for Jhayric."
  say "Harbor: $(harbor --version 2>/dev/null | head -1)"
fi

# ---------------------------------------------------------------- STEP 3/5
banner "STEP 3/5 - Fetching the public PLE kit (into ~/ple-exam, outside the repo)"
if [ -d "$KIT_DIR/.git" ]; then
  git -C "$KIT_DIR" pull --ff-only >/dev/null 2>&1 || true
  say "Kit: already here, refreshed."
else
  git clone --depth 1 "$KIT_REPO" "$KIT_DIR" >/dev/null 2>&1 \
    || die "The kit (github.com/google-research/ple) would not download - check the room's internet, then paste the command again."
  say "Kit: downloaded."
fi

# ---------------------------------------------------------------- STEP 4/5
banner "STEP 4/5 - Waking the translator and the practice brain"
# The exact LiteLLM recipe the kit-check workflow proved in run 3:
# the kit asks for model name "gemini-3.8-flash"; the translator serves it
# from Google AI Studio's gemini-3.5-flash-lite (the founder's free key).
# Declared Stage 2 model in submission.yaml is untouched.
cat > "$PROXY_CFG" <<'EOF'
model_list:
  - model_name: gemini-3.8-flash
    litellm_params:
      model: gemini/gemini-3.5-flash-lite
      api_key: os.environ/GEMINI_API_KEY
litellm_settings:
  drop_params: true
  num_retries: 3
  request_timeout: 1800
general_settings:
  master_key: os.environ/MODEL_PROXY_KEY
EOF

MODEL_PROXY_KEY="$(openssl rand -hex 24 2>/dev/null || head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export MODEL_PROXY_KEY
export MODEL_PROXY_URL="http://127.0.0.1:4000"

# The kit reads its settings from an env file that lives OUTSIDE the repo
# (the kit's own documented pattern). It holds the keys; it is never
# committed anywhere. Permissions locked to the owner.
{
  printf 'MODEL_PROXY_URL=%s\n' "$MODEL_PROXY_URL"
  printf 'MODEL_PROXY_KEY=%s\n' "$MODEL_PROXY_KEY"
  printf 'HF_TOKEN=%s\n' "$HF_TOKEN"
} > "$ENV_FILE"
chmod 600 "$ENV_FILE"

if [ -f "$PROXY_PID_FILE" ]; then
  OLD_PID="$(cat "$PROXY_PID_FILE" 2>/dev/null || true)"
  if [ -n "${OLD_PID:-}" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill "$OLD_PID" 2>/dev/null || true
    sleep 2
  fi
fi

(
  cd "$KIT_DIR" || exit 1
  nohup uv run --no-project --python 3.11 --with 'litellm[proxy,google]==1.90.0' litellm \
    --config "$PROXY_CFG" --host 0.0.0.0 --port 4000 \
    > "$PROXY_LOG" 2>&1 &
  echo $! > "$PROXY_PID_FILE"
)
say "Translator starting (its diary is at ~/ple-exam/litellm.log)..."
HEALTHY=0
for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:4000/health/liveliness >/dev/null 2>&1; then
    HEALTHY=1
    say "Translator: healthy after about $((i * 5)) seconds."
    break
  fi
  sleep 5
done
if [ "$HEALTHY" != "1" ]; then
  tail -20 "$PROXY_LOG" || true
  die "The translator did not wake up in 5 minutes. Its last diary lines are printed just above - screenshot them for Jhayric."
fi

say "Asking the practice brain one test question..."
PROBE="$(curl -s -X POST http://127.0.0.1:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $MODEL_PROXY_KEY" \
  -d '{"model": "gemini-3.8-flash", "messages": [{"role": "user", "content": "Reply with the word OK."}], "max_tokens": 16}')"
if printf '%s' "$PROBE" | grep -qiE '"OK[.!]?"'; then
  say "Practice brain: answered OK. The line is live, door to door."
else
  say "The brain's test answer was not the expected OK. What came back:"
  printf '%s\n' "$PROBE" | head -c 600
  say ""
  die "If that text mentions a quota or a 429, the free brain is rate-limited - wait a while and paste the command again. Otherwise screenshot it for Jhayric."
fi

# ---------------------------------------------------------------- STEP 5/5
banner "STEP 5/5 - Launching the exam: $TASK_ID"
say "The exam now runs ON ITS OWN in the background of this room."
say "This terminal is free again in a few seconds - the exam does not need it."

cat > "$SCRATCH/run-exam-inner.sh" <<'INNER'
#!/usr/bin/env bash
# Inner runner: launched detached by run-first-exam.sh. All of its output
# lands in phase3-results/first-exam.log. It runs the kit's official
# grader on ONE dev task and writes phase3-results/SCORE.txt at the end.
set -u
START_TS=$(date +%s)
echo ""
echo "================================================================"
echo "EXAM RUNNING: $PLE_TASK_ID"
echo "house-harness is working inside the exam room. A task may take"
echo "a long while - the official limit is 6 hours. Lines will keep"
echo "appearing here as things happen. Nothing more is needed from you."
echo "================================================================"
cd "$PLE_KIT_DIR" || { echo "kit folder vanished - tell Jhayric"; exit 1; }
uv run python eval/run.py "$PLE_ENTRY" \
  --tasks "$PLE_TASK_ID" \
  --trials 1 \
  --no-export \
  --env-file "$PLE_ENV_FILE" \
  --out "$PLE_RUN_OUT"
RC=$?
END_TS=$(date +%s)
WALL=$((END_TS - START_TS))
python3 - "$PLE_RUN_OUT/results.json" "$PLE_SCORE_FILE" "$PLE_TASK_ID" "$WALL" "$RC" <<'PYEOF'
import json
import sys
import time

results_path, score_path, task_id = sys.argv[1], sys.argv[2], sys.argv[3]
wall, rc = int(sys.argv[4]), sys.argv[5]


def fmt_dur(sec):
    sec = int(sec)
    return "%dh %02dm %02ds" % (sec // 3600, (sec % 3600) // 60, sec % 60)


lines = []
lines.append("PLE FIRST PRACTICE EXAM - OFFICIAL RESULT")
lines.append("=" * 60)
try:
    with open(results_path, encoding="utf-8") as fh:
        data = json.load(fh)
except Exception:
    lines.append("The exam did NOT produce a result (eval exit code %s)." % rc)
    lines.append("Nothing is hidden: read the last lines of")
    lines.append("phase3-results/first-exam.log and send Jhayric a screenshot.")
    with open(score_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0)

rows = {t.get("id"): t for t in data.get("tasks", [])}
row = rows.get(task_id, {})
score = row.get("score", data.get("score", 0))
lines.append("Task:         %s" % task_id)
lines.append("              (Mechanical engineering - route a data hall's")
lines.append("               cable tray, busway and chilled-water piping,")
lines.append("               clash-free, as an IFC model)")
lines.append("SCORE:        %s   (0 to 1 - the leaderboard's own scale)" % score)
lines.append("Status:       %s (measured: %s)"
             % (row.get("status", "?"), "yes" if row.get("measured") else "no"))
if row.get("seconds") is not None:
    lines.append("Harness time: %s on the task itself" % fmt_dur(row["seconds"]))
lines.append("Whole run:    %s wall-clock, door to door" % fmt_dur(wall))
tokens = row.get("tokens") or {}
bits = []
for key in ("input", "cache", "output"):
    if key in tokens:
        bits.append("%s %s" % (key, tokens[key]))
if bits:
    lines.append("Brain tokens: " + " - ".join(bits))
lines.append("Full record:  ~/ple-exam/runs/first-exam/results.json")
lines.append("              (inside this Codespace only - it never travels)")
lines.append("Finished:     %s" % time.strftime("%Y-%m-%d %H:%M %Z"))
with open(score_path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
PYEOF
echo ""
echo "================================================================"
echo "EXAM FINISHED - the score is written in phase3-results/SCORE.txt"
echo "================================================================"
INNER
chmod +x "$SCRATCH/run-exam-inner.sh"

rm -f "$SCORE_FILE"
rm -rf "$RUN_OUT"

{
  say "First practice exam - log started $(date '+%Y-%m-%d %H:%M %Z')"
  say "Task: $TASK_ID - House-harness, practice brain gemini-3.5-flash-lite"
  say "=================================================================="
} > "$LOG"

export PLE_KIT_DIR="$KIT_DIR"
export PLE_ENTRY="$ENTRY"
export PLE_ENV_FILE="$ENV_FILE"
export PLE_RUN_OUT="$RUN_OUT"
export PLE_SCORE_FILE="$SCORE_FILE"
export PLE_TASK_ID="$TASK_ID"

nohup bash "$SCRATCH/run-exam-inner.sh" >> "$LOG" 2>&1 &
disown 2>/dev/null || true

sleep 15
say ""
say "--- The first lines from the exam log ---"
head -30 "$LOG" 2>/dev/null || true
say "--- (end of preview) ---"

banner "YOUR TURN IS DONE - THE EXAM IS RUNNING"
say "To WATCH it live, paste this one line:"
say ""
say "    tail -f phase3-results/first-exam.log"
say ""
say "(Press Ctrl-C to stop watching - the exam keeps running.)"
say ""
say "When you see EXAM FINISHED in that stream, the score is in:"
say "    phase3-results/SCORE.txt"
say ""
say "Keep this browser tab OPEN while it runs - if the room falls"
say "asleep, the exam stops with it. Full watch guide: phase3/README.md"
exit 0
