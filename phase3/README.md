# Phase 3 — Your First Practice Exam: The Watch Guide

Boss, this is the page for the night the driver takes his first real exam.
Everything is one command. Your only jobs: paste it, keep the tab open,
and read the score when it lands.

---

## The one command

In the Codespace window (the code editor in your browser), open the
**Terminal** at the bottom (menu: **Terminal → New Terminal** if it is not
showing), click into it, and paste this one line, then press Enter:

```
cd /workspaces/house-harness && git pull && bash phase3/run-first-exam.sh
```

`git pull` fetches the crew's latest work first, so the room always runs
the newest driver. After that the script drives itself — five steps, each
announced with a big banner so you can follow without knowing code.

## What the five steps mean

- **STEP 1/5 — Checking the room.** The script measures the room's memory
  and disk, confirms both of your sealed keys are present (it checks only
  that they exist — **their values are never shown, not even to you on
  this screen**), and makes sure Docker, the exam machinery, is awake.
- **STEP 2/5 — The kit's tools.** Two helpers are installed if missing:
  `uv` (a tool manager) and Harbor 0.20.0 (think of Harbor as the exam
  hall's usher — it seats the driver, watches the clock, and collects the
  paper). First time only, this can take a few minutes of downloading.
  That is normal.
- **STEP 3/5 — Fetching the kit.** Google's public exam kit is downloaded
  into `~/ple-exam`, a scratch corner **outside** our repository. The
  gated exam papers themselves are later pulled by the kit into that same
  private corner — they never enter the repo, never get committed, never
  travel. That is the promise you ticked, kept by design.
- **STEP 4/5 — Waking the translator.** Our driver speaks to the practice
  brain (Gemini 3.5 Flash Lite, your free AI Studio key) through a small
  translator program — the same recipe that passed the full inspection.
  The step ends with a test question: the brain must answer **OK** before
  anything long begins. If it doesn't, the script stops here, cheaply,
  and tells you why.
- **STEP 5/5 — Launching the exam.** The exam starts in the background and
  this terminal is handed back to you. The script prints the watch line
  (below) and your turn is done.

The exam itself: **data-hall-mep-routing** — route a data hall's cable
tray, busway, and chilled-water piping without clashes, delivered as an
IFC model. It is graded by a program (exact checks, no judge's opinion),
its room is small (2 CPUs / 4 GB — the lightest full exam in the set),
and its folder is tiny, so the machinery around it stays light too.
The whole stack peaks near 8 GB of this room's 16 GB.

## Watching it run

After STEP 5, paste this to watch the exam think, live:

```
tail -f phase3-results/first-exam.log
```

You will see the usher's log lines and, as the hours pass, the driver's
work being seated, run, and finally collected for grading. Long quiet
stretches are normal — the driver is thinking inside the exam room, and
the official limit for one task is **6 hours** (most finish far sooner,
but nobody can promise this one's time tonight).

Press **Ctrl-C** whenever you want to stop *watching* — the exam keeps
running without the audience.

## ⚠️ The one warning that matters: keep the room awake

Codespaces puts an idle room to sleep, and **a sleeping room stops the
exam cold**. Two defenses:

1. **Keep this browser tab open** for the whole run, and click into the
   window or tap a key in it now and then.
2. Before a long run, set the idle timeout to its maximum: open
   <https://github.com/settings/codespaces> → **Default idle timeout** →
   240 minutes (the most it allows). Even then, defense 1 still applies
   for a 6-hour task.

If the room does fall asleep mid-exam, nothing is corrupted and no rule
is broken — the exam simply stops. Reopen the codespace and paste the
one command again; it starts the exam fresh.

## The score

When the log stream shows **EXAM FINISHED**, read:

```
cat phase3-results/SCORE.txt
```

One line in it matters most: **SCORE**, a number from 0 to 1 — the same
scale the real leaderboard uses (the best model in the world scores
about 0.5 on this exam; a first practice run is about learning, not
winning). The file also records how long the driver worked and how much
brain it used.

**Getting the score to Jhayric:** just read the SCORE line in the chat,
or screenshot the SCORE.txt. That is all that needs to travel. The full
log (`phase3-results/first-exam.log`) can be downloaded from the editor's
file explorer (right-click → Download) if the crew ever needs the deep
record. The exam papers and the run's working files stay in the room —
**never** commit, push, or upload anything out of `~/ple-exam` or the
run folders. If a screen ever asks you to, stop and screenshot it first.

## If something stops: the known messages

The script refuses to improvise. Each stop prints a line beginning
**STOPPED:** — screenshot it and send it to Jhayric. The ones we already
know by name:

- *"too small for even the smallest exam"* — the room was created with
  the 2-core machine. Delete it at <https://github.com/codespaces> and
  create a new one with the **4-core** machine, then paste the command.
- *"A sealed key is missing"* — a Codespaces secret did not reach the
  room. The secrets live at the repo's Settings → Secrets and variables →
  Codespaces; after any change there, the codespace must be stopped and
  reopened before it sees them.
- *"Docker is not available inside this codespace"* — the exam machinery
  needs a room feature (docker-in-docker) the crew must add. Not your
  repair — screenshot it and the crew will add a `.devcontainer` and ask
  you to rebuild the room.
- *"The translator did not wake up"* — the last lines of its diary are
  printed right above the message; the screenshot should include them.
- *"mentions a quota or a 429"* — the free practice brain is
  rate-limited. Wait a while (an hour is kind) and paste the command
  again. No harm done; the exam had not started.
- *"AN EXAM IS ALREADY RUNNING"* — not an error: you (or an earlier
  paste) already launched it. Just use the watch line.

## After the exam

When the session is over, delete the codespace at
<https://github.com/codespaces> (the **…** menu beside it → **Delete**).
A stopped room still eats the month's free storage allowance; a deleted
one costs nothing, and everything that matters — the score — will
already be in your hands.
