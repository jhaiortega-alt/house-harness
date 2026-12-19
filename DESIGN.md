# house-harness — design note (v1)

Status: M1 scaffold, Dec 18, 2026. Copied from the kit's `minimal` sample;
`model_api: google-cloud/gemini-3.8-flash` (minimal's documented default —
cheap iteration while the loop is young; a dev-time declaration that can
change before any submission, as long as `artifacts/` are regenerated with
the final choice).

## What stays from `minimal`

- The whole foundation: `taskbridge.py` implements the WebSocket serve
  protocol; our code is one `solve(session)` loop in `serve.py`.
- The single tool-calling loop with three core tools — `bash`, `read_file`,
  `write_file` — executed inside the task container via the session.
- Deadline discipline: every tool result returns the remaining task time;
  `WRAP_UP_SEC` (240 s) before the limit, any in-flight call is cancelled
  and the model is asked for its final summary with tools off.
- Retry discipline: `RETRY_WAITS` backoff (5 s → 2 min) on 429 / 5xx /
  dropped connections, never polluting the conversation with failed
  partials; truncated or empty replies nudged to continue (`MAX_NUDGES`).
- Bookkeeping: `session.usage` reported after each call; every non-empty
  reply updates `session.final_message` so a cancel still ships the latest
  summary; assistant messages round-tripped via `model_dump()` so
  provider fields (e.g. Gemini thought signatures) survive.

## What we adopt from `custom-openai` (the full-featured reference)

In rough priority order:

1. **MCP handling** — `minimal` ignores task MCP servers entirely (kit
   check warns at the `mcp` stage, and many dev tasks ship MCP apps:
   documents, spreadsheets, email, CAD). Adopt custom-openai's two-tier
   scheme: small catalogs (≤128 tools, <40,000 chars of schema) exposed
   directly as function tools; larger ones behind `mcp_find` / `mcp_call`
   so the prompt stays lean. Built on `taskbridge.MCPClient`.
2. **`edit_file` tool** — exact string replacement alongside
   `write_file`'s append mode; much safer for revising large deliverables
   (specs, memos, IFC/XML text) than rewriting whole files.
3. **Context compaction, two-stage** — tool outputs head/tail-clipped on
   arrival (`TOOL_RESULT_CHARS`); at `COMPACT_AT_TOKENS` the harness first
   trims older tool outputs the model has already seen, then — if still
   too large — asks the model to summarize older turns into notes
   (`SUMMARY_PROMPT`), preserving Claude signed thinking blocks on recent
   turns. The threshold is per-model (gpt-oss's 131k window compacts at
   90k; default 150k) and goes in `submission.yaml` `env:`.
4. **Streaming + deadline-aware execution** — every model call streamed;
   each `bash` timeout capped to end before the wrap-up window; 3 minutes
   before the deadline (`FINISH_MARGIN_SEC`) any in-flight stream is
   interrupted and whatever text has streamed becomes the final summary if
   the summary call doesn't finish.
5. **Hardened retries** — up to five retries covering timeouts, mid-stream
   errors, and streams ending without a finish reason; automatic fallback
   when an endpoint rejects `max_completion_tokens`; context-length errors
   trigger compaction and a retry instead of a trim-only rescue.
6. **Provider fidelity** — preserve provider-specific message fields
   across turns; Claude `cache_control` breakpoints on the system prompt
   and newest message for prompt caching. (The GPT-6 Responses-API path
   is noted but deferred — it only matters for local `openai/` runs.)

## Deliberately not in v1

- The `plan-verify` planner/worker/verifier role split — worth it only
  once single-loop failure modes are visible in real dev-task
  trajectories (target: M5 in the inventory's build order).
- Wrapping an external agent (Hermes / Pi / Antigravity adapters) — we
  own our loop; adapters are a fallback, not the plan.
- Any reading of our own `artifacts/` at build or run time (fair-play
  rule, and it would poison the manifest digest match).

## Next three build steps after M1

1. **Port the feature ladder into `serve.py` in stages** — MCP client +
   `edit_file` first, then streaming, then two-stage compaction — keeping
   minimal's loop shape and re-running `kit validate` after each stage;
   set `COMPACT_AT_TOKENS` for the declared model in `submission.yaml`.
2. **Add a pre-`done` verification pass** — before finishing, the loop
   re-reads the task's declared deliverable paths, checks each exists and
   is non-trivial, and gives the model one bounded repair turn for
   anything missing (a light borrow from `plan-verify`, inside one loop);
   confirm cancel-handling still lands a best-so-far `done`.
3. **Stand ready for the M2 run host** — nothing in the entry blocks it:
   once Docker + uv + the founder's HF token exist on the chosen host,
   run `kit check` through the `listen` stage, then the smoke task and
   the MCP task against this unmodified-in-spirit harness.
