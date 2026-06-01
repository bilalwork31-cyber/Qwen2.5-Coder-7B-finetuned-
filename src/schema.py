"""Canonical agent harness: tool catalog + chat formatting + reasoning-trace format.

This is the contract the WHOLE pipeline mirrors:
  - the Opus distillation loop emits trajectories in this exact tool format,
  - the open-dataset normalizer maps SWE-agent/OpenHands tools onto these 8 tools,
  - training masks loss to assistant turns (incl. <think> and tool_calls),
  - OpenCode at inference exposes the same tool names so behavior transfers.

Tool names/semantics are deliberately aligned with OpenCode / Claude-Code so a
model trained here drops into those harnesses. Keep this file the single source
of truth; do not redefine tool schemas elsewhere.
"""
from __future__ import annotations

import json
from typing import Any

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

# --------------------------------------------------------------------------- #
# 1. Canonical tool catalog (8 tools). JSON-schema, OpenAI/Qwen "tools" shape.
# --------------------------------------------------------------------------- #
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the repository. Returns the file contents with 1-based line numbers. Use before editing so line targets are accurate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repo-relative file path."},
                    "offset": {"type": "integer", "description": "1-based start line (optional)."},
                    "limit": {"type": "integer", "description": "Max lines to read (optional)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents by regex (ripgrep). Use to locate symbols, callers, definitions, and config across the repo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression."},
                    "path": {"type": "string", "description": "Dir/file to search (default: repo root)."},
                    "glob": {"type": "string", "description": "Filter, e.g. '*.py' (optional)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files by glob pattern (e.g. 'src/**/*.ts'). Use for fast file discovery / navigation.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ls",
            "description": "List directory contents to understand project structure.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Dir (default: repo root)."}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact string in a file with a new string (search/replace). old_string must be unique and match verbatim (including whitespace). This is the primary multi-file editing tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string", "description": "Exact text to replace (must be unique in file)."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create a new file or overwrite an existing one with full contents. Prefer `edit` for partial changes.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command from the repo root. Use to run tests, reproduce bugs, inspect git, install deps, and check edits compile/pass.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "Seconds (optional)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal the task is complete. Provide a short summary of the change and how it was verified (tests run). Call only after the relevant tests pass.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]

# --------------------------------------------------------------------------- #
# 2. System prompt — agentic SWE persona + tool-use discipline.
#    Mirrors Claude-Code/OpenCode style so trained behavior transfers.
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are an autonomous software engineering agent working inside a real code repository.

Operating loop:
1. EXPLORE before editing. Use `ls`, `glob`, `grep`, and `read` to locate the relevant files and understand how the code fits together. Never edit a file you have not read.
2. REPRODUCE the problem. Use `bash` to run the failing test(s) or reproduce the bug before changing anything.
3. PLAN, then make the smallest correct change. Prefer `edit` (search/replace) for partial edits; touch multiple files when the fix requires it.
4. VERIFY. Re-run the tests with `bash`. If they fail, read the output, form a new hypothesis, and iterate. Do not guess.
5. FINISH. Call `finish` only once the relevant tests pass, summarizing what changed and how you verified it.

Think step by step inside <think>...</think> before each action: state what you know, what you need to find out, and why the next tool call is the right one. Keep the reasoning concrete and tied to evidence from tool results. Make exactly one tool call per step."""


# --------------------------------------------------------------------------- #
# 3. Trajectory <-> training-message helpers.
# --------------------------------------------------------------------------- #
def assistant_text(think: str | None, content: str = "") -> str:
    """Compose an assistant message body: optional <think> block then content."""
    parts = []
    if think:
        parts.append(f"{THINK_OPEN}\n{think.strip()}\n{THINK_CLOSE}")
    if content:
        parts.append(content.strip())
    return "\n".join(parts).strip()


def make_tool_call(name: str, arguments: dict) -> dict:
    """One tool_call entry in OpenAI/Qwen assistant-message format."""
    return {
        "id": f"call_{abs(hash(name + json.dumps(arguments, sort_keys=True))) % 10**8:08d}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def assistant_msg(think: str | None = None, content: str = "",
                  tool_calls: list[dict] | None = None) -> dict:
    msg: dict[str, Any] = {"role": "assistant", "content": assistant_text(think, content)}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def tool_result_msg(call_id: str, name: str, output: str, max_chars: int = 4000) -> dict:
    """A tool-role message carrying a (possibly truncated) tool result."""
    out = output if len(output) <= max_chars else output[:max_chars] + "\n...[truncated]"
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": out}


def new_trajectory(task: str) -> list[dict]:
    """Start a conversation: system (with tools implied) + the user task."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]


# --------------------------------------------------------------------------- #
# 4. Rendering for training. We rely on the Qwen2.5 chat template (which
#    natively supports `tools` + tool_calls + tool role). `render_for_sft`
#    returns the messages list; the trainer applies the tokenizer template
#    with tools=TOOLS and masks loss to assistant spans.
# --------------------------------------------------------------------------- #
def to_training_example(messages: list[dict], meta: dict | None = None) -> dict:
    """Final on-disk SFT record."""
    rec = {"messages": messages, "tools": TOOLS}
    if meta:
        rec["meta"] = meta
    return rec


def validate_messages(messages: list[dict]) -> bool:
    """Cheap structural sanity check before writing a sample to disk."""
    if not messages or messages[0]["role"] != "system":
        return False
    roles = [m["role"] for m in messages]
    if "user" not in roles or "assistant" not in roles:
        return False
    # Every tool_call must be answered by a matching tool message — EXCEPT the
    # terminal `finish` call, which ends the episode and is never answered.
    pending = []
    for m in messages:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls", []):
                if tc.get("function", {}).get("name") == "finish":
                    continue
                pending.append(tc["id"])
        elif m["role"] == "tool":
            if m.get("tool_call_id") in pending:
                pending.remove(m["tool_call_id"])
    return len(pending) == 0


# --------------------------------------------------------------------------- #
# 5. Synthetic-trajectory format (shared by the Claude-Code and API distillers).
#    A "trajectory" is the compact JSON a generator emits; we convert it to the
#    canonical training messages and score it with a heuristic quality filter.
# --------------------------------------------------------------------------- #
TRAJECTORY_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "task": {"type": "string"},
        "language": {"type": "string"},
        "kind": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "think": {"type": "string"},
                    "tool": {"type": "string", "enum": TOOL_NAMES},
                    "args": {"type": "object"},
                    "observation": {"type": "string"},
                },
                "required": ["think", "tool", "args", "observation"],
            },
        },
    },
    "required": ["task", "language", "kind", "steps"],
}

_EXPLORE = {"read", "grep", "glob", "ls"}
_TEST_HINT = ("test", "pass", "fail", "pytest", "error", "assert", "ok", "==")


def trajectory_to_messages(traj: dict) -> list[dict] | None:
    """Convert generator JSON -> canonical training messages (ends on `finish`).

    Tolerant of a common generator quirk: an "observation-only" step (a fragment
    with no `tool`/`args`). Such a fragment is a continuation of the previous
    tool's output, so we merge it into the prior tool result. This is safe for
    training because tool results are masked from the loss — only assistant turns
    are learned — so it changes (masked) context, never trained tokens.
    """
    steps = traj.get("steps") or []
    if not steps or steps[-1].get("tool") != "finish":
        return None
    msgs = new_trajectory(traj["task"])
    last_tool_msg = None
    for st in steps:
        tool = st.get("tool")
        if tool not in TOOL_NAMES:
            obs = st.get("observation")
            if obs and last_tool_msg is not None:        # merge orphan observation
                last_tool_msg["content"] = (last_tool_msg["content"] + "\n" + obs)[:4000]
                continue
            return None                                   # genuinely unrecoverable
        tc = make_tool_call(tool, st.get("args", {}))
        msgs.append(assistant_msg(think=st.get("think", ""), tool_calls=[tc]))
        if tool != "finish":
            last_tool_msg = tool_result_msg(tc["id"], tool, st.get("observation", ""))
            msgs.append(last_tool_msg)
        else:
            last_tool_msg = None
    return msgs if validate_messages(msgs) else None


def heuristic_quality(traj: dict) -> tuple[bool, int, list[str]]:
    """Cheap, model-free quality gate for a trajectory. Returns (ok, score, reasons).

    Enforces the discipline we actually want to teach: explore-before-edit,
    reproduce-and-verify with a test run, a real edit, finish at the end,
    consistent (non-empty) observations, and concrete reasoning.
    """
    reasons, score = [], 0
    steps = traj.get("steps") or []
    tools = [s.get("tool") for s in steps]

    if not (6 <= len(steps) <= 30):
        return False, 0, ["bad length"]
    if tools[-1] != "finish":
        return False, 0, ["does not end with finish"]

    first_edit = next((i for i, t in enumerate(tools) if t in ("edit", "write")), None)
    if first_edit is None:
        return False, 0, ["no edit/write"]
    score += 1
    if any(t in _EXPLORE for t in tools[:first_edit]):
        score += 1
    else:
        reasons.append("edits before exploring")
    # a bash step whose observation looks like a test run (reproduce/verify)
    bash_tests = [s for s in steps if s.get("tool") == "bash"
                  and any(h in (s.get("observation") or "").lower() for h in _TEST_HINT)]
    if len(bash_tests) >= 2:
        score += 2          # reproduced AND verified
    elif len(bash_tests) == 1:
        score += 1
        reasons.append("only one test run")
    else:
        reasons.append("no test run")
    # observations non-empty (except finish)
    if all((s.get("observation") or s.get("tool") == "finish") for s in steps):
        score += 1
    else:
        reasons.append("empty observation(s)")
    # concrete reasoning
    avg_think = sum(len(s.get("think", "")) for s in steps) / max(1, len(steps))
    if avg_think >= 60:
        score += 1
    else:
        reasons.append("thin reasoning")

    ok = score >= 4 and "edits before exploring" not in reasons and "no test run" not in reasons
    return ok, score, reasons


if __name__ == "__main__":
    # tiny smoke test / example trajectory
    msgs = new_trajectory("Fix the off-by-one in utils.slice_window so tests pass.")
    tc = make_tool_call("bash", {"command": "python -m pytest tests/test_utils.py -x"})
    msgs.append(assistant_msg(think="First reproduce the failure to see the exact error.",
                              tool_calls=[tc]))
    msgs.append(tool_result_msg(tc["id"], "bash", "FAILED tests/test_utils.py::test_window - IndexError"))
    assert validate_messages(msgs)
    print(json.dumps(to_training_example(msgs), indent=2)[:800])
    print("\nTOOLS:", TOOL_NAMES)
