# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A minimal harness: one model, one loop, the task's tools.

The model gets the task and four tools that act in the task container, plus
the task's own MCP tools: a small MCP catalog is offered directly as
functions, a larger one through `mcp_find` / `mcp_call`. Each tool call runs
in the task container and its result goes back to the model, until the model
answers without calling a tool. That answer is the final message.
"""

import asyncio
import base64
import json
import os
import random
import re
import shlex
import time
import types

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
FINISH_MARGIN_SEC = 180  # time kept back at the end for the final summary
# The finish gate (CASE2-DIAGNOSIS.md): the model may not finish on its own
# summary. It first writes a contract file (deliverables + the task's
# mechanically checkable requirements), and when it signals done — or the
# deadline approaches — the harness makes it verify every contract item
# with measured evidence and refuses to finish while an item is FAIL or
# UNCHECKED and time remains beyond the finish margin. HARNESS_FINISH_GATE
# set to 0/false/no/off disables the gate.
FINISH_GATE = os.environ.get(
    "HARNESS_FINISH_GATE", "1"
).strip().lower() not in ("0", "false", "no", "off")
MAX_GATE_LOOPS = 2  # verification loop-backs one run tolerates
# seconds left at which a run that has not verified yet is sent to verify
GATE_TRIGGER_SEC = int(os.environ.get("HARNESS_GATE_TRIGGER_SEC", "900"))
# per-script timeout of the harness-side deliverable smoke test
SMOKE_TIMEOUT_SEC = int(os.environ.get("HARNESS_SMOKE_TIMEOUT_SEC", "30"))
CONTRACT_NAME = "harness_contract.md"  # written by the model in the workdir
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# A quota refusal (a rate limit) is not fatal: the endpoint is asking the
# driver to slow down, so the driver waits it out. Free-tier lanes cap
# input tokens per minute (Google's free tier: 250k/min for the dev model);
# the pacing governor in pace_input() keeps dispatched input under
# INPUT_TPM_CAP so the refusal rarely happens, and complete() rides out
# the ones that still slip through. Set HARNESS_INPUT_TPM_CAP to 0 to
# disable pacing on a lane with no per-minute input cap.
INPUT_TPM_CAP = int(os.environ.get("HARNESS_INPUT_TPM_CAP", "200000"))
QUOTA_MAX_PAUSES = 30  # quota pauses one call tolerates before giving up
QUOTA_WAIT_CAP = 300  # the longest single quota pause, seconds
# How endpoints word a quota / rate-limit refusal, as opposed to a refusal
# of the request itself (a bad key's 403 names no quota and stays fatal).
QUOTA_ERROR = re.compile(
    r"quota|rate.?limit|resource.?exhausted|too many requests", re.I
)
# Google's RetryInfo delay inside a quota error body: "retryDelay": "50s"
RETRY_DELAY = re.compile(r"retryDelay\"?\s*:\s*\"?(\d+(?:\.\d+)?)s?")
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
# How endpoints word an error refusing a parameter or value outright, unlike
# one that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# consecutive empty replies (no text, no tool calls) that get a "continue"
# before the run stops
MAX_NUDGES = 2
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Prompt tokens at which the conversation is compacted (see compact()); the
# declared model's value goes in submission.yaml `env:`.
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
KEEP_RECENT_RESULTS = 12  # newest tool results compaction never trims
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
UNREAD_KEEP = 600  # characters an unread tool result keeps, however full
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()
# The standard fields of a streamed tool call, of its function, and of a
# reply's delta. Any other field an endpoint sends goes back with the
# message: Gemini refuses a tool call without its thought signature, which
# comes in the call's extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; complete() handles longer backoffs. Calls are
# streamed, and the timeout matches the egress proxy's 30-minute idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}.{mcp} Read the task and the files it points to before you start. Compute with \
code, not by hand. Write each deliverable exactly where and in the format the task asks, then open it again to check \
it. When you are done, reply without calling a tool: a short summary of each deliverable, where it is, and the key \
results."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""

GATE_CONTRACT = """

FINISH GATE (harness-enforced): before you start the real work, write a contract file at {contract_path} in \
exactly this line format:
DELIVERABLE: <the path of one deliverable, exactly as the task names it>
CHECK: <short-id> :: <one mechanically checkable requirement, quoted from the task instruction>
One DELIVERABLE line per deliverable and one CHECK line per requirement that can be checked mechanically \
(connectivity, coverage, counts, limits, formats, locations). Quote the requirement; do not paraphrase away \
its numbers. Keep the file current if your plan changes.
You will not be allowed to finish on your summary alone. When you signal done, the harness will make you \
verify: run a real check (code, not eyeballing) against the output you actually produced for EVERY check, \
then report one line per check:
GATE-RESULT: <short-id> :: PASS :: <the measured evidence: numbers or command output>
Use FAIL when the measurement fails the requirement, UNCHECKED when you did not measure it. A check you did \
not actually run is UNCHECKED, never PASS. If any check is FAIL or UNCHECKED and time remains, the harness \
sends you back to fix it."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash command in the task container and return its"
                " exit code and output. Each call starts a new shell in the"
                " working directory: only files persist between calls."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {
                        "type": "integer",
                        "description": (
                            "Stop the command after this many seconds"
                            " (default 120)."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
    },
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exact text in a file. old_text must occur exactly"
                " once unless replace_all is true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]

# The discovery pair offered instead of the task's MCP tools themselves when
# their catalog is too large to offer directly (see connect_mcp).
MCP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "mcp_find",
            "description": (
                "Show the description and parameters of the task's own tools"
                " that match a query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A tool name, or words describing what you need."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Run one of the task's own tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "description": "The tool's name as listed.",
                    },
                    "arguments": {"type": "object"},
                },
                "required": ["tool", "arguments"],
            },
        },
    },
]


def clip(text, limit=RESULT_CHARS):
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: Tool output string to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  half = limit // 2
  return (
      f"{text[:half]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-half:]}"
  )


def parse_arguments(call):
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid)
  because endpoints reject conversations containing malformed tool-call
  arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send"
        " the call again"
    )


def visible(text):
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part, known):
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old, new, key=""):
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(blocks, new):
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes
  it; redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block):
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(block.get("signature") or block.get("data"))


def drop_thinking(message, unless=lambda block: False):
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(fields.get("thinking_blocks"), list):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def unique_name(name, taken):
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session, spec):
    super().__init__(session, spec["url"], client="house-harness")
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name, arguments):
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


async def connect_mcp(session, tools):
  """Connects to the task's MCP servers and registers their tools.

  Exposes a small set of MCP tools directly as OpenAI functions, appended to
  `tools`; for larger tool sets, lists their names in the system prompt and
  appends `mcp_find` and `mcp_call` instead.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    tools: The run's tool list, extended in place with the MCP offering.

  Returns:
    A pair of the system-prompt section describing the available MCP tools
    (empty when the task has none) and the registry mapping each offered
    function name to its `(server, tool)` pair.
  """
  mcp = {}
  for spec in session.mcp_servers:
    server = MCPServer(session, spec)
    try:
      await server.start()
    except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
      await session.log(f"MCP server {server.name} unavailable: {exc}")
      continue
    for t in server.tools:
      name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
      mcp[unique_name(name, mcp)] = (server, t)
    await session.log(f"MCP server {server.name}: {len(server.tools)} tools")
  if not mcp:
    return "", mcp
  functions = [
      {
          "type": "function",
          "function": {
              "name": name,
              "description": (t.get("description") or t["name"])[:1024],
              "parameters": (
                  {
                      k: v
                      for k, v in (t.get("inputSchema") or {}).items()
                      if k != "$schema"
                  }
                  or {"type": "object", "properties": {}}
              ),
          },
      }
      for name, (_, t) in mcp.items()
  ]
  if (
      len(json.dumps(functions)) <= DIRECT_MCP_CHARS
      and len(tools) + len(functions) <= MAX_TOOLS
  ):
    tools += functions
    return MCP_DIRECT, mcp
  tools += MCP_TOOLS
  servers = {}
  for name, (server, _) in mcp.items():
    servers.setdefault(server.name, []).append(name)
  return MCP_CATALOG.format(
      catalog="\n".join(
          f"{s}: {', '.join(names)}" for s, names in servers.items()
      )
  ), mcp


def find_mcp(mcp, query):
  """Finds MCP tools matching `query` and formats their schemas.

  Returns as many matching tool schemas as fit within `RESULT_CHARS` (always
  at least one, without truncating any individual schema).

  Args:
    mcp: The registry built by `connect_mcp`.
    query: Tool name or search keywords.

  Returns:
    Formatted descriptions and JSON parameter schemas of matching tools.
  """
  words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

  def score(item):
    name, (_, t) = item
    text = f"{name} {t.get('description') or ''}".lower()
    return (
        (query == name) * 100
        + sum(w in name.lower() for w in words) * 3
        + sum(w in text for w in words)
    )

  best = [
      item
      for item in sorted(mcp.items(), key=score, reverse=True)[:8]
      if score(item) > 0
  ]
  if not best:
    return (
        f"no tool matches {query!r}; the names are listed in the system"
        " prompt"
    )
  found = [
      f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
      f" {json.dumps(t.get('inputSchema') or {})}"
      for name, (_, t) in best
  ]
  while len(found) > 1 and len("\n\n".join(found)) > RESULT_CHARS:
    found.pop()
  return "\n\n".join(found)


async def edit_file(session, path, old_text, new_text, replace_all=False):
  """Replaces `old_text` with `new_text` in `path` in the task container.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    path: Target file path inside the task container.
    old_text: Substring to search for.
    new_text: Replacement string.
    replace_all: Whether to replace all occurrences instead of requiring one.

  Returns:
    Confirmation string, or an error message if `old_text` is missing or
    ambiguous.
  """
  text = (await session.read_file(path)).decode("utf-8")
  count = text.count(old_text) if old_text else 0
  if count == 0:
    return f"error: old_text was not found in {path}"
  if count > 1 and not replace_all:
    return (
        f"error: old_text occurs {count} times in {path}; add context to"
        " make it unique, or set replace_all"
    )
  await session.write_file(
      path, text.replace(old_text, new_text, -1 if replace_all else 1)
  )
  return f"replaced {count if replace_all else 1} occurrence(s) in {path}"


async def run_tool(session, fn, mcp, state):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.
    mcp: The MCP registry built by `connect_mcp`.
    state: The run state (its finish margin caps `bash` runtimes).

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "mcp_call":
      name, args = str(args.get("tool", "")), args.get("arguments") or {}
      args = json.loads(args) if isinstance(args, str) else args
      if name not in mcp:
        return f"error: no tool named {name!r}; use mcp_find"
    if name in mcp:
      server, t = mcp[name]
      return clip(await server.call(t["name"], args))
    if name == "mcp_find":
      return find_mcp(mcp, str(args.get("query", "")))
    if name == "bash":
      cap = int(session.limits.get("exec_timeout_sec") or 600)
      left = session.time_left()
      if left is not None:
        # the command must end before the time kept for the final summary
        cap = min(cap, max(1, int(left - state.finish_margin)))
      result = await session.exec(
          args["command"],
          taskbridge.positive_int(args.get("timeout_sec"), 120, cap),
      )
      note = " (timed out)" if result.get("timed_out") else ""
      return clip(
          f"exit code {result['exit_code']}{note}"
          f"\n{result['output'] or '(no output)'}"
      )
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "edit_file":
      return await edit_file(
          session,
          args["path"],
          args["old_text"],
          args["new_text"],
          bool(args.get("replace_all")),
      )
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate; RuntimeError: an MCP
  # server failure (taskbridge.MCPError)
  except (taskbridge.TaskError, KeyError, ValueError, RuntimeError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


def learn_context(state, error):
  """Extracts context window and prompt token counts from `error`.

  Args:
    state: The run state, updated in place.
    error: Error message string from a context-length error.

  Returns:
    `True` if both `context_window` and `prompt_tokens` are now known.
  """
  window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
  if window:
    state.context_window = int(next(g for g in window.groups() if g))
  if prompt:
    state.prompt_tokens = int(next(g for g in prompt.groups() if g))
  return bool(prompt and state.context_window)


def room(state):
  """Returns remaining output token capacity in the known context window.

  Args:
    state: The run state.

  Returns:
    Available tokens beside the prompt, or `None` if the window size is
    unknown.
  """
  return (
      state.context_window - state.prompt_tokens - CONTEXT_MARGIN
      if state.context_window
      else None
  )


def output_limit(state):
  """Computes the max output tokens to request on the next completion call.

  Args:
    state: The run state.

  Returns:
    `output_ceiling`, clamped down to `room()` when known (never below
    `MIN_OUTPUT`).
  """
  room_left = room(state)
  return (
      state.output_ceiling
      if room_left is None
      else max(MIN_OUTPUT, min(state.output_ceiling, room_left))
  )


def use_max_tokens(state, error):
  """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

  Args:
    state: The run state, updated in place.
    error: Error message string from a 400 response.

  Returns:
    `True` if the token limit parameter was switched to `max_tokens`.
  """
  if (
      state.token_limit != "max_completion_tokens"
      or "max_completion_tokens" not in error
      or not UNSUPPORTED.search(error)
  ):
    return False
  state.token_limit = "max_tokens"
  return True


def drop_effort(state, error):
  """Stops sending `reasoning_effort` once an endpoint refuses it.

  A model without reasoning, or a server that does not know the parameter,
  answers `400` naming it (`reasoning.effort` on the Responses API).

  Args:
    state: The run state, updated in place.
    error: Error message string from a 400 response.

  Returns:
    `True` if `reasoning_effort` was being sent and is now dropped.
  """
  if not state.effort or not re.search(r"reasoning[._]effort", error):
    return False
  state.effort = {}
  return True


def shrink_output(state, error):
  """Lowers `output_ceiling` when `error` indicates a smaller output limit.

  Args:
    state: The run state, updated in place.
    error: Error message string from a 400 response.

  Returns:
    `True` if `output_ceiling` was reduced, else `False`.
  """
  if UNSUPPORTED.search(error):
    return False
  limit = re.search(r"(\d+)\s*\(exclusive\)", error)
  stated = re.search(
      r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
      r" )?(?:number of )?(?:output|"
      r"completion) tokens (?:is |of )?(\d+)",
      error,
      re.I,
  )
  if limit:
    new = int(limit.group(1)) - 1
  elif stated:
    new = int(next(g for g in stated.groups() if g))
  elif re.search(
      r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
  ):
    new = state.max_output // 2
  else:
    return False
  if new >= state.max_output or new < MIN_OUTPUT:
    return False
  state.output_ceiling = new
  return True


async def remedy(session, state, messages, error):
  """Adjusts request parameters for the next call after a bad request.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state, updated in place.
    messages: The conversation, compacted in place when it no longer fits.
    error: The error message returned by a 400 response or stream failure.

  Returns:
    True if the request parameters were adjusted and the call can be
    retried.
  """
  if CONTEXT_FULL.search(error):
    # The conversation does not fit. Try in this order:
    # 1. fewer output tokens, when the error shows that alone makes room
    #    (restored as the prompt shrinks);
    # 2. compact() what the model has already read;
    # 3. fewer output tokens anyway, when the error did not give the
    #    prompt's size;
    # 4. cut_unread(), the tool results the model has not read yet.
    sent, measured = state.max_output, learn_context(state, error)
    if (
        measured
        and room(state) >= MIN_OUTPUT
        and output_limit(state) < sent
    ):
      return True
    return bool(
        await compact(session, state, messages, force=True)
        or (not measured and output_limit(state) < sent)
        or cut_unread(state, messages)
    )
  return (
      use_max_tokens(state, error)
      or drop_effort(state, error)
      or shrink_output(state, error)
  )


def cut_unread(state, messages):
  """Truncates unread tool results as a last resort when context is full.

  Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal
  share of the remaining context window (or halves it when the window size
  is unknown).

  Args:
    state: The run state, updated in place.
    messages: The conversation, modified in place.

  Returns:
    `True` if at least one unread tool result was shortened, else `False`.
  """
  unread_results = [
      m for m in unread(messages) if len(m["content"]) > 2 * UNREAD_KEEP
  ]
  if not unread_results:
    return False
  share = None
  if state.context_window:
    rest = estimate_prompt_tokens(messages) - sum(
        len(m["content"]) for m in unread_results
    ) // 4
    share = (compact_at(state) - rest) * 4 // len(unread_results)
  for m in unread_results:
    size = len(m["content"])
    # a share within 100 characters of the size would barely shrink it
    keep = size // 2 if share is None or share >= size - 100 else share
    m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
  state.prompt_tokens = estimate_prompt_tokens(messages)
  return True


def compact_at(state):
  """Returns the prompt token threshold at which to trigger compaction.

  Args:
    state: The run state (`context_window`, `output_ceiling`).

  Returns:
    `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
    requires more room for output.
  """
  if not state.context_window:
    return COMPACT_AT_TOKENS
  room = min(state.output_ceiling, state.context_window // 2)
  return max(
      state.context_window // 4,
      min(COMPACT_AT_TOKENS, state.context_window - room - CONTEXT_MARGIN),
  )


def estimate_prompt_tokens(messages):
  """Estimates prompt token count at four JSON characters per token.

  Skips `output_items`, which repeat a Responses API turn's text and calls
  plus encrypted reasoning whose length does not track its token count.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    Estimated number of tokens in `messages`.
  """
  return (
      sum(
          len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
          for m in messages
      )
      // 4
  )


def unread(messages):
  """Returns tool result messages appended after the last assistant turn.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    List of unread `"tool"` role message dictionaries.
  """
  last = max(
      (n for n, m in enumerate(messages) if m["role"] == "assistant"),
      default=0,
  )
  return [m for m in messages[last:] if m["role"] == "tool"]


async def notes_for(session, state, convo):
  """Asks the model to summarize `convo` into continuation notes.

  The call is streamed with the run's finish margin held back, and its
  usage is recorded like any other call's.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state.
    convo: The turns to summarize, ending with `SUMMARY_PROMPT`.

  Returns:
    A pair of the notes text and the reply's finish reason.
  """
  reply = await stream(session, state, convo, "none", state.finish_margin)
  await record(session, state, convo, reply)
  return visible(reply.text), reply.finish


async def compact(session, state, messages, force=False):
  """Compacts conversation history without modifying unread tool results.

  First truncates older tool results (keeping `KEEP_RECENT_RESULTS` unless
  `force` is true). If that is insufficient, summarizes older turns via a
  model call and replaces them, in place, with the notes.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state (`prompt_tokens`, `context_window`, `output_ceiling`).
    messages: The conversation, compacted in place.
    force: Whether compaction was triggered by a context-full error.

  Returns:
    `True` if any tool results were truncated or turns were summarized.
  """
  unread_ids = {id(m) for m in unread(messages)}
  results = [(n, m) for n, m in enumerate(messages) if m["role"] == "tool"]
  # with `force`, the endpoint's own count of the prompt wins when it is
  # larger: the estimate can run low
  cuts, size = [], max(
      estimate_prompt_tokens(messages), state.prompt_tokens if force else 0
  )
  for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
    if force and state.context_window and size <= compact_at(state):
      break
    if len(m["content"]) > 600 and id(m) not in unread_ids:
      size -= (len(m["content"]) - 400) // 4
      m["content"] = (
          m["content"][:400]
          + "\n[... removed to save context; run the tool again if needed"
          " ...]"
      )
      cuts.append(n)
  if cuts:
    await session.log(f"context: cut {len(cuts)} old tool results")
    state.prompt_tokens = estimate_prompt_tokens(messages)
    if (
        not force
        or not state.context_window
        or state.prompt_tokens <= compact_at(state)
    ):
      return True
  cut = len(messages) - 6
  # the kept turns must not start with tool results whose call was replaced
  # by the notes
  while cut > 3 and messages[cut]["role"] == "tool":
    cut -= 1
  if cut < 10:  # too few turns to be worth a notes call
    return bool(cuts)
  try:
    text, finish = await notes_for(
        session,
        state,
        messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
    )
  except (openai.OpenAIError, asyncio.TimeoutError) as exc:
    await session.log(
        f"context: notes failed ({str(exc)[:200] or 'out of time'})"
    )
    return bool(cuts)
  if finish is None:
    await session.log("context: the notes were cut short, so the turns are kept")
    return bool(cuts)
  if not text:
    await session.log(
        "context: the notes came back empty, so the turns are kept"
    )
    return bool(cuts)
  if finish == "length":
    text += "\n[the notes were cut off at the output limit]"
  messages[:] = (
      messages[:2]
      + [{
          "role": "user",
          "content": (
              "Your notes on the work so far (earlier turns were removed"
              " to save context):\n"
              + text
          ),
      }]
      + messages[cut:]
  )
  await session.log(f"context: replaced {cut - 2} messages with notes")
  state.prompt_tokens = estimate_prompt_tokens(messages)
  return True


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part):
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call, name):
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self):
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking
    blocks that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP
  400 status. Treating them as 400-equivalent allows the retry machinery
  to adjust the request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error):
  """Classifies an in-stream error object as a bad request or a cut stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an
    invalid request or context overflow; otherwise `StreamCut` so the call
    is retried.
  """

  def field(name):
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream
  error. The partial response is discarded and the call is retried.
  """


async def record(session, state, messages, reply):
  """Updates `state.prompt_tokens` from `reply` and reports token usage.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state.
    messages: The conversation (used to estimate tokens when the endpoint
      reported no usage).
    reply: Completed `Reply` from `stream()`.
  """
  if reply.usage is None:
    state.prompt_tokens = estimate_prompt_tokens(messages)
    return
  state.prompt_tokens = reply.usage.prompt_tokens or 0
  usage = reply.usage
  cached = (
      getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0)
      or 0
  )
  await session.usage(
      MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
  )


async def stream(session, state, messages, tool_choice, reserve, head=None):
  """Streams a single chat completion call.

  The call is cut off `reserve` seconds before the task deadline; if `head`
  is provided, whatever has streamed by then updates
  `session.final_message`.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state (its `tools` are offered on the call).
    messages: Conversation message list to send.
    tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
    reserve: Seconds to hold back before the session deadline.
    head: Prefix text from an earlier truncated response, or `None`.

  Returns:
    The accumulated `Reply` instance.

  Raises:
    CutOff: If the stream times out at `left - reserve`.
    asyncio.CancelledError: If the task is cancelled during streaming.
  """
  left = session.time_left()
  state.max_output = output_limit(state)
  reply = Reply()

  async def read():
    chunks = await client.chat.completions.create(
        model=MODEL,
        messages=marked(messages),
        tools=state.tools,
        tool_choice=tool_choice,
        stream=True,
        stream_options={"include_usage": True},
        **state.effort,
        **{state.token_limit: state.max_output},
    )
    async for chunk in chunks:
      reply.usage = chunk.usage or reply.usage
      if not chunk.choices:
        continue
      delta = chunk.choices[0].delta
      reply.finish = chunk.choices[0].finish_reason or reply.finish
      reply.text += delta.content or ""
      reply.reasoning += (
          getattr(delta, "reasoning_content", None)
          or getattr(delta, "reasoning", None)
          or ""
      )
      reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
      for part in delta.tool_calls or []:
        reply.add_call(part)

  try:
    await asyncio.wait_for(read(), None if left is None else left - reserve)
  except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
    if head is not None:
      session.final_message = (
          visible(head + reply.text) or session.final_message
      )
    if isinstance(exc, asyncio.CancelledError):
      raise
    raise CutOff() from None
  except openai.APIError as exc:
    # the SDK raises an error sent inside a chat stream as an APIError
    said = {
        "message": getattr(exc, "message", None) or str(exc),
        "type": getattr(exc, "type", None),
        "code": getattr(exc, "code", None),
    }
    if isinstance(exc, openai.APIStatusError) or isinstance(
        stream_error(said), StreamCut
    ):
      raise
    raise StreamBadRequest(said["message"]) from exc
  for n, call in reply.calls.items():
    call["id"] = call["id"] or f"call_{n}_{len(messages)}"
    # some open models leak chat-template tokens into it
    call["name"] = call["name"].split("<|")[0].strip()
  return reply


def is_quota_error(exc):
  """Returns `True` when `exc` is a rate-limit refusal, not a fatal error.

  A 429 always qualifies. A 403 qualifies only when its payload names a
  quota (the free tier answers an over-quota call with 403 and a
  QuotaFailure body); a 403 without quota wording — a bad key, a
  forbidden model — stays fatal.

  Args:
    exc: The `openai.APIStatusError` a model call failed with.

  Returns:
    Whether the call should be retried after a quota pause.
  """
  if exc.status_code == 429:
    return True
  if exc.status_code != 403:
    return False
  payload = " ".join(
      str(part)
      for part in (exc, getattr(exc, "message", ""), getattr(exc, "body", ""))
  )
  return bool(QUOTA_ERROR.search(payload))


def quota_delay(exc):
  """Returns the wait the endpoint asked for in a quota error, or `None`.

  Reads Google's RetryInfo `retryDelay` from the error payload, then an
  HTTP `Retry-After` header when the SDK kept the response.

  Args:
    exc: The `openai.APIStatusError` a model call failed with.

  Returns:
    The requested delay in seconds, or `None` when none was given.
  """
  match = RETRY_DELAY.search(str(exc))
  if match:
    return float(match.group(1))
  headers = getattr(getattr(exc, "response", None), "headers", None) or {}
  try:
    return float(headers.get("retry-after"))
  except (TypeError, ValueError):
    return None


async def pace_input(session, state, messages):
  """Waits until dispatching `messages` fits the per-minute input budget.

  A rolling 60-second window of estimated dispatched input tokens is
  kept on `state` (`estimate_prompt_tokens`, the count the rest of the
  harness uses; cache hits are charged in full, since a lane may count
  them too). When the next call would breach INPUT_TPM_CAP the driver
  sleeps until the oldest charge ages out of the window. A single call
  larger than the cap, or a wait that would eat into the finish margin,
  is dispatched anyway: the quota retry in complete() is the backstop
  and the deadline is the law.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state.
    messages: The conversation about to be dispatched.
  """
  if INPUT_TPM_CAP <= 0:
    return
  charges = getattr(state, "tpm_charges", None)
  if charges is None:
    charges = state.tpm_charges = []
  want = estimate_prompt_tokens(messages)
  while True:
    now = time.monotonic()
    charges[:] = [(t, n) for t, n in charges if now - t < 60]
    if want >= INPUT_TPM_CAP or (
        sum(n for _, n in charges) + want <= INPUT_TPM_CAP
    ):
      charges.append((now, want))
      return
    wait = 60 - (now - charges[0][0]) + 0.1
    left = session.time_left()
    if left is not None and left - wait < state.finish_margin:
      charges.append((now, want))
      return
    await session.log(
        f"pacing: {want} input tokens would breach the"
        f" {INPUT_TPM_CAP}/min budget; waiting {wait:.0f}s"
    )
    await asyncio.sleep(wait)


async def complete(
    session, state, messages, tool_choice="auto", reserve=None, head=None
):
  """Streams one model completion with retries and context-limit recovery.

  Before each dispatch, pace_input() holds the call until the rolling
  per-minute input budget allows it. A rate-limit refusal (a 429, or a
  403 whose payload names a quota) is waited out with the delay the
  endpoint named, or a growing backoff, instead of failing the call.

  Stops streaming `reserve` seconds before the task deadline (the run's
  finish margin by default). Automatically adapts token limit parameters,
  shrinks output ceilings, or compacts the conversation when the endpoint
  reports a context-length error.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state.
    messages: The conversation so far, in OpenAI chat format.
    tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
    reserve: Seconds before the task deadline at which to cut off the call.
    head: Prefix text from a prior length-truncated reply, if continuing.

  Returns:
    The completed `Reply` object.

  Raises:
    OutOfTime: If a transient error occurs and there is not enough time
      left to wait and retry.
    CutOff: If the response is still streaming when `reserve` is reached.
    openai.APIError: If a non-retryable API error occurs or retries are
      exhausted.
    StreamCut: If every stream, retries included, ends without a finish
      reason.
  """
  reserve = state.finish_margin if reserve is None else reserve
  waits = iter(RETRY_WAITS)
  quota_pauses = 0
  while True:
    await pace_input(session, state, messages)
    quota = False
    try:
      reply = await stream(session, state, messages, tool_choice, reserve, head)
      if reply.finish is None:
        raise StreamCut("the stream ended without a finish reason")
      await record(session, state, messages, reply)
      return reply
    except openai.APIStatusError as exc:
      if exc.status_code == 400 and await remedy(
          session, state, messages, str(exc)
      ):
        continue
      quota = is_quota_error(exc)
      if not (
          quota or exc.status_code in (408, 409, 429) or exc.status_code >= 500
      ):
        raise
      failure = exc
    except StreamBadRequest as exc:
      if await remedy(session, state, messages, str(exc)):
        continue
      raise
    # a connection error, a timeout, or a stream that errored or ended early
    except (openai.APIError, StreamCut) as exc:
      failure = exc
    if quota:
      # a rate limit is the endpoint asking for patience, not reporting a
      # failure: wait out the delay it named (or a growing backoff),
      # bounded by the same deadline discipline as any other wait
      if quota_pauses >= QUOTA_MAX_PAUSES:
        raise failure
      quota_pauses += 1
      wait = min(
          max(quota_delay(failure) or 0, 30 * 2 ** min(quota_pauses, 4)),
          QUOTA_WAIT_CAP,
      ) + random.uniform(0, 5)
    else:
      wait = next(waits, None)
      if wait is None:
        raise failure
    left = session.time_left()
    if left is not None and left - wait < reserve:
      await session.log(
          f"model call failed ({str(failure)[:300]}); no time left to wait"
          f" {wait}s"
      )
      raise OutOfTime(str(failure)[:300]) from failure
    if quota:
      await session.log(
          f"quota pause: waiting {wait:.0f}s (rate limit;"
          f" pause {quota_pauses} for this call)"
      )
    else:
      await session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
    await asyncio.sleep(wait)


async def finish(session, state, messages, why):
  """Prompts the model for a final summary without tools when time is up.

  Args:
    session: Active `taskbridge.Session` for the task.
    state: The run state.
    messages: The conversation, with the wrap-up prompt appended.
    why: Reason string prepended to the wrap-up prompt.

  Returns:
    The final summary text, falling back to `session.final_message`.
  """
  messages.append({
      "role": "user",
      "content": (
          f"{why} Stop working now and answer with your final summary:"
          " what you delivered, where, and the key results."
      ),
  })
  left = session.time_left()
  # the summary call gets taskbridge.time_share(left, 30) seconds, and at
  # least 5
  reserve = 0 if left is None else left - max(5, taskbridge.time_share(left, 30))
  try:
    text = visible(
        (
            await complete(
                session, state, messages, tool_choice="none", reserve=reserve,
                head="",
            )
        ).text
    )
  except (CutOff, openai.OpenAIError, OutOfTime):
    text = ""
  return text or session.final_message


# A verification report line: GATE-RESULT: <id> :: PASS :: <evidence>
GATE_RESULT = re.compile(
    r"GATE-RESULT:\s*([^:\s]+)\s*::\s*(PASS|FAIL|UNCHECKED)", re.I
)


def parse_contract(text):
  """Parses the model's contract file into deliverables and checks.

  Line format (see GATE_CONTRACT): `DELIVERABLE: <path>` and
  `CHECK: <id> :: <requirement>`. A CHECK line without `::` takes its
  first word as the id.

  Args:
    text: The contract file's contents.

  Returns:
    {"deliverables": [path, ...], "checks": [{"id", "text"}, ...]}.
  """
  deliverables, checks = [], []
  for line in text.splitlines():
    line = line.strip()
    if line.startswith("DELIVERABLE:"):
      path = line[len("DELIVERABLE:") :].strip()
      if path:
        deliverables.append(path)
    elif line.startswith("CHECK:"):
      rest = line[len("CHECK:") :].strip()
      if "::" in rest:
        cid, req = (part.strip() for part in rest.split("::", 1))
      else:
        words = rest.split(None, 1)
        cid, req = (words[0] if words else "?"), rest
      if cid:
        checks.append({"id": cid, "text": req})
  return {"deliverables": deliverables, "checks": checks}


def parse_gate_results(text, check_ids):
  """Scores a verification report against the contract's check ids.

  A check the report does not mention counts as UNCHECKED: silence is
  not evidence (Case #2's lesson).

  Args:
    text: The model's verification reply.
    check_ids: The contract's check ids, in order.

  Returns:
    A mapping of each check id to PASS, FAIL, or UNCHECKED.
  """
  found = {}
  for match in GATE_RESULT.finditer(text or ""):
    found[match.group(1).lower()] = match.group(2).upper()
  return {cid: found.get(cid.lower(), "UNCHECKED") for cid in check_ids}


def gate_decision(statuses, extra_gaps, loops_used, time_left, finish_margin):
  """The finish gate's verdict, as a pure function.

  Args:
    statuses: Mapping of contract check id to PASS / FAIL / UNCHECKED.
    extra_gaps: Gap strings not tied to a check id (smoke-test failures,
      a missing contract).
    loops_used: Verification loop-backs already spent.
    time_left: Seconds before the task deadline, or `None` if unlimited.
    finish_margin: Seconds kept back for the final summary.

  Returns:
    A pair `(allow_finish, gaps)`: finishing is refused only while some
    item lacks passing evidence, loop-backs remain, and time remains
    beyond the finish margin — the deadline always wins.
  """
  gaps = [cid for cid, s in statuses.items() if s != "PASS"] + list(extra_gaps)
  if not gaps:
    return True, []
  if loops_used >= MAX_GATE_LOOPS:
    return True, gaps
  if time_left is not None and time_left <= finish_margin:
    return True, gaps
  return False, gaps


# The harness's own deliverable checker, run inside the task container by
# smoke_test(). For each path it prints one JSON row: whether the file
# exists, and for a Python script (unless --no-exec) whether a plain
# subprocess run of it exits 0 within --timeout seconds.
SMOKE_CHECK_PY = """
import json
import os
import subprocess
import sys


def main(argv):
  timeout, execute, paths = 30.0, True, []
  i = 0
  while i < len(argv):
    if argv[i] == "--timeout" and i + 1 < len(argv):
      timeout = float(argv[i + 1])
      i += 2
    elif argv[i] == "--no-exec":
      execute = False
      i += 1
    else:
      paths.append(argv[i])
      i += 1
  for path in paths:
    row = {"path": path, "exists": os.path.isfile(path), "ran": None,
           "ok": False, "detail": ""}
    if not row["exists"]:
      row["detail"] = "missing"
    elif not path.endswith(".py") or not execute:
      row["ok"] = True
      row["detail"] = "exists"
    else:
      try:
        done = subprocess.run(
            [sys.executable, path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        row["ran"] = True
        row["ok"] = done.returncode == 0
        if done.returncode == 0:
          row["detail"] = "exit 0"
        else:
          tail = done.stderr.decode("utf-8", "replace").strip()[-300:]
          row["detail"] = f"exit {done.returncode}: {tail}"
      except subprocess.TimeoutExpired:
        row["ran"] = True
        row["detail"] = f"timed out after {timeout:g}s"
      except Exception as exc:
        row["detail"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(row), flush=True)


main(sys.argv[1:])
"""


async def smoke_test(session, deliverables, execute=True):
  """Runs the harness's own deliverable check inside the task container.

  SMOKE_CHECK_PY is harness code, dispatched through `session.exec`
  directly — not through the model — so its verdicts are independent of
  the model's claims.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    deliverables: The contract's deliverable paths.
    execute: Whether to run Python deliverables (False: existence only).

  Returns:
    One row per deliverable: {"path", "exists", "ran", "ok", "detail"}.
  """
  if not deliverables:
    return []
  encoded = base64.b64encode(SMOKE_CHECK_PY.encode()).decode()
  flags = f"--timeout {SMOKE_TIMEOUT_SEC}" + ("" if execute else " --no-exec")
  paths = " ".join(shlex.quote(p) for p in deliverables)
  command = (
      f"printf %s {shlex.quote(encoded)} | base64 -d"
      " > /tmp/.harness_smoke.py"
      f" && python3 /tmp/.harness_smoke.py {flags} {paths}"
      "; rm -f /tmp/.harness_smoke.py"
  )
  budget = 60 + ((SMOKE_TIMEOUT_SEC + 5) * len(deliverables) if execute else 0)
  result = await session.exec(command, timeout_sec=min(600, budget))
  rows = []
  for line in (result.get("output") or "").splitlines():
    try:
      row = json.loads(line)
    except ValueError:
      continue
    if isinstance(row, dict) and "path" in row:
      rows.append(row)
  return rows


def smoke_failures(rows):
  """Formats the failing rows of a smoke test as gap strings.

  Args:
    rows: Rows returned by `smoke_test`.

  Returns:
    One gap string per deliverable that is missing or ran with an error.
  """
  return [
      f"deliverable {row['path']}:"
      f" {row.get('detail') or 'failed the smoke test'}"
      for row in rows
      if not row.get("ok")
  ]


async def gate_contract(session, state):
  """Loads and caches the model's contract file from the task container.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    state: The run state (`gate_contract`, `gate_contract_path`).

  Returns:
    The parsed contract, or `None` when the file is missing or holds
    neither DELIVERABLE nor CHECK lines.
  """
  if state.gate_contract is not None:
    return state.gate_contract
  try:
    raw = await session.read_file(state.gate_contract_path)
  except taskbridge.TaskError:
    return None
  parsed = parse_contract(raw.decode("utf-8", "replace"))
  if parsed["deliverables"] or parsed["checks"]:
    state.gate_contract = parsed
    return parsed
  return None


async def gate_begin(session, state, messages, why):
  """Appends the verification demand; the next answer is scored as a report.

  Used when the model signals done and when the deadline trigger fires:
  either way the model must run real checks against its own output and
  answer with GATE-RESULT lines.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    state: The run state, updated in place (`gate_expecting`).
    messages: The conversation, with the demand appended.
    why: Short reason phrase for the demand ("you signalled done", ...).
  """
  state.gate_expecting = True
  contract = await gate_contract(session, state)
  left = session.time_left()
  when = "" if left is None else f" About {int(left // 60)} minutes remain."
  if contract and contract["checks"]:
    listing = "\n".join(
        f"- {c['id']}: {c['text']}" for c in contract["checks"]
    )
    body = f"Contract checks:\n{listing}\n"
  elif contract:
    body = (
        "Your contract lists deliverables but no CHECK lines; add one"
        " CHECK line per mechanically checkable requirement first, then"
        " verify against it.\n"
    )
  else:
    body = (
        f"No contract file was found at {state.gate_contract_path}. Write"
        " it first (DELIVERABLE: and CHECK: lines, the requirements"
        " quoted from the task), then verify against it.\n"
    )
  messages.append({
      "role": "user",
      "content": (
          f"FINISH GATE ({why}): you may not finish on a summary"
          f" alone.{when}\n"
          + body
          + "For EACH check, run a real check now against the output you"
          " actually produced — write and run a checker script where a"
          " requirement is measurable — then reply WITHOUT tool calls,"
          " one line per check:\n"
          "GATE-RESULT: <id> :: PASS :: <measured evidence: numbers or"
          " command output>\n"
          "Use FAIL when the measurement fails the requirement and"
          " UNCHECKED when you did not measure it. Evidence is numbers or"
          " output, not adjectives: that a file exists, runs, or"
          " validates is not evidence that a requirement holds."
      ),
  })
  await session.log("finish gate: verification demanded")


async def gate_may_finish(session, state, messages, reply_text):
  """Decides whether a no-tool-call answer may end the run.

  The first done signal earns a verification demand; the answer to that
  demand is scored as a verification report against the contract plus
  the harness's own smoke test, and `gate_decision` rules. When the run
  must go on, the specific gaps are appended to `messages`.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    state: The run state, updated in place.
    messages: The conversation, extended when the run must continue.
    reply_text: The model's answer text (a report, if one was demanded).

  Returns:
    `True` if the run may finish now, else `False`.
  """
  if not state.gate_enabled or state.gate_verified:
    return True
  left = session.time_left()
  time_remains = left is None or left > state.finish_margin
  if not state.gate_expecting:
    if not time_remains or state.gate_loops >= MAX_GATE_LOOPS:
      await session.log(
          "finish gate: finishing unverified (deadline or loop cap)"
      )
      return True
    await gate_begin(session, state, messages, "you signalled done")
    return False
  # This answer is a verification report: score it against the contract.
  contract = await gate_contract(session, state)
  extra_gaps = []
  if contract is None:
    statuses = {}
    extra_gaps.append(
        f"the contract file {state.gate_contract_path} is missing or"
        " holds no DELIVERABLE or CHECK lines"
    )
  else:
    statuses = parse_gate_results(
        reply_text, [c["id"] for c in contract["checks"]]
    )
    try:
      extra_gaps = smoke_failures(
          await smoke_test(session, contract["deliverables"])
      )
    except (taskbridge.TaskError, RuntimeError) as exc:
      # a broken smoke test must not wedge the run; the model's own
      # measured checks still gate it
      await session.log(f"finish gate: smoke test unavailable ({exc})")
  allow, gaps = gate_decision(
      statuses, extra_gaps, state.gate_loops, left, state.finish_margin
  )
  if allow:
    state.gate_verified = not gaps
    if gaps:
      await session.log(
          "finish gate: finishing with unproven items (deadline or loop"
          f" cap): {gaps}"
      )
    else:
      await session.log("finish gate: all contract items verified")
    return True
  state.gate_loops += 1
  texts = {c["id"]: c["text"] for c in contract["checks"]} if contract else {}
  lines = [
      f"- {g} ({statuses[g]}): {texts[g]}" if g in texts else f"- {g}"
      for g in gaps
  ]
  messages.append({
      "role": "user",
      "content": (
          "FINISH GATE — not finished yet. These items have no passing"
          " measured evidence:\n"
          + "\n".join(lines)
          + "\nFix the work, then re-verify EVERY check (not only these)"
          " and reply without tool calls with fresh GATE-RESULT lines"
          " for all of them."
      ),
  })
  await session.log(
      f"finish gate: loop-back {state.gate_loops}/{MAX_GATE_LOOPS}: {gaps}"
  )
  return False


async def gate_finish_smoke(session, state):
  """Logs an existence-only smoke test on the hard finish paths.

  Runs when time has run out (the `finish()` paths): too late to loop
  back, but the harness still records — independently of the model —
  whether the declared deliverables exist. Never raises.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    state: The run state.
  """
  if not state.gate_enabled:
    return
  try:
    contract = await gate_contract(session, state)
    if not contract:
      await session.log("finish gate: no contract file at finish")
      return
    rows = await smoke_test(session, contract["deliverables"], execute=False)
    for row in rows:
      await session.log(
          f"finish gate smoke: {row['path']}: {row.get('detail')}"
      )
  except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
    await session.log(f"finish gate: final smoke test unavailable ({exc})")


async def solve(session):
  """Runs the tool-calling loop on `session` until completion.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the model.
  """
  tools = list(TOOLS)
  mcp_text, mcp = await connect_mcp(session, tools)
  left = session.time_left()
  state = types.SimpleNamespace(
      prompt_tokens=0,
      context_window=None,
      output_ceiling=MAX_OUTPUT_TOKENS,
      max_output=MAX_OUTPUT_TOKENS,
      # max_tokens once an endpoint refuses max_completion_tokens
      token_limit="max_completion_tokens",
      # empty once an endpoint refuses reasoning_effort
      effort={"reasoning_effort": EFFORT},
      # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of
      # a short task's time
      finish_margin=(
          FINISH_MARGIN_SEC
          if left is None
          else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
      ),
      tools=tools,
      # finish gate state (see gate_may_finish)
      gate_enabled=FINISH_GATE,
      gate_contract=None,
      gate_contract_path=(
          session.workdir.rstrip("/") + "/" + CONTRACT_NAME
      ),
      gate_expecting=False,
      gate_verified=False,
      gate_forced=False,
      gate_loops=0,
      gate_trigger=GATE_TRIGGER_SEC,
  )
  if left is not None:
    # on a short task the trigger must still leave room beyond the
    # finish margin for a verification round
    state.gate_trigger = min(
        GATE_TRIGGER_SEC,
        state.finish_margin + max(60.0, left / 6),
    )
  system = SYSTEM.format(workdir=session.workdir, mcp=mcp_text)
  if state.gate_enabled:
    system += GATE_CONTRACT.format(contract_path=state.gate_contract_path)
  messages = [
      {"role": "system", "content": system},
      {"role": "user", "content": session.instruction},
  ]
  # head: the text of an answer cut off at the output limit
  nudges, head = 0, ""
  while True:
    left = session.time_left()
    if left is not None and left < state.finish_margin:
      await gate_finish_smoke(session, state)
      return await finish(session, state, messages, "Time is almost up.")
    if (
        state.gate_enabled
        and not state.gate_verified
        and not state.gate_expecting
        and not state.gate_forced
        and left is not None
        and left < state.gate_trigger
    ):
      # the deadline approaches and nothing has been verified yet: send
      # the model to verify now, while a loop-back is still possible
      state.gate_forced = True
      await gate_begin(session, state, messages, "time is running short")
    try:
      reply = await complete(session, state, messages, head=head)
    except CutOff:
      await gate_finish_smoke(session, state)
      return await finish(session, state, messages, "Time is almost up.")
    arguments = [parse_arguments(call) for call in reply.calls.values()]
    if reply.text or reply.calls:
      # A turn with neither (its output went to hidden reasoning, or a
      # content filter stopped it) is not sent back: endpoints refuse an
      # assistant message with null content and no tool calls.
      messages.append(reply.message())
    text = visible(head + reply.text)
    if text:
      # what taskbridge sends if the time runs out first
      session.final_message = text
    if not reply.calls:
      if visible(reply.text) and reply.finish == "length":
        # cut off at the output limit: ask for the rest, and reset the
        # empty-turn count
        nudges, head = 0, head + reply.text
        messages.append({
            "role": "user",
            "content": (
                f"Your reply was cut off at the {state.max_output}-token"
                " output limit. Continue where it stopped, and put long"
                " content in files with write_file rather than in a reply."
            ),
        })
        continue
      if visible(reply.text) or nudges >= MAX_NUDGES:
        if await gate_may_finish(session, state, messages, text):
          return text or session.final_message
        nudges = 0  # the gate sent the model back to work
        continue
      nudges += 1  # only consecutive empty turns end the run
      messages.append({
          "role": "user",
          "content": (
              "Continue the task; when it is done, answer with your"
              " summary of the deliverables."
          ),
      })
      continue
    nudges, head = 0, ""
    for call, args in zip(reply.calls.values(), arguments):
      await session.log(f"{call['name']} {call['arguments'][:200]}")
      result = (
          await run_tool(
              session,
              {"name": call["name"], "arguments": call["arguments"]},
              mcp,
              state,
          )
          if isinstance(args, dict)
          else args
      )
      if reply.finish == "length" and isinstance(args, str):
        result += (
            f" Your reply hit the {state.max_output}-token output limit;"
            " write large files in parts."
        )
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": result}
      )
    if left is not None:
      messages[-1][
          "content"
      ] += f"\n[{int(session.time_left() // 60)} minutes left]"
    if state.prompt_tokens > compact_at(state):
      await compact(session, state, messages)


if __name__ == "__main__":
  taskbridge.run(solve)
