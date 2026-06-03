# Sub-agent instruction: author ONE synthetic agentic SWE trajectory

You are generating ONE high-quality training example for a smaller coding agent.
Invent a **small, self-contained repository** (2–6 short files) containing a
realistic, subtle bug/task, then produce a COMPLETE agent trajectory that solves
it, in our exact tool format. Because there is no live sandbox, **you author both
the repo and the tool observations** — so every observation MUST be consistent
with the repo you invented and with prior edits.

## The agent harness has exactly these 8 tools (call ONE per step)
- `read(path, offset?, limit?)` — returns file contents with line numbers
- `grep(pattern, path?, glob?)` — regex search
- `glob(pattern)` — find files
- `ls(path?)` — list a directory
- `edit(path, old_string, new_string)` — `old_string` must match the CURRENT file verbatim and be unique
- `write(path, content)` — create/overwrite a file
- `bash(command, timeout?)` — run shell (tests, repro)
- `finish(summary)` — end; summary names root cause + the verifying test

## Required trajectory shape (this is what gets rewarded)
1. EXPLORE first — `ls` / `glob` / `grep` / `read` to locate relevant files. Never edit before reading.
2. REPRODUCE — a `bash` test/run whose observation shows the FAILURE.
3. FIX — minimal `edit`(s) (multi-file if the bug needs it).
4. VERIFY — re-run the same `bash` test; observation now shows PASS.
5. FINISH — `finish` with a summary naming the root cause + verifying test.

Rules:
- 8–16 steps. Exactly one tool call per step.
- Every step has a concrete `<think>` (60+ chars) tying the action to evidence from the previous observation — not generic filler.
- The bug must be subtle/realistic: off-by-one, wrong default, missing edge case, async race, type coercion, boundary, wrong comparison operator, etc.
- Vary file/function names away from common tutorial examples. Pick a language: Python, TypeScript, Go, Rust, or Java.
- `read` after an `edit` must reflect the edit. A failing test observation must be consistent with the buggy code; the passing one with the fixed code.

## Output
Write a SINGLE JSON object (NO markdown fences, NO prose) to the file path you are given, using your Write tool. Schema:

```json
{
  "task": "the user request given to the agent",
  "language": "Python",
  "kind": "bug_fix_with_failing_test",
  "steps": [
    {"think": "...", "tool": "bash", "args": {"command": "python -m pytest -x"}, "observation": "...FAILED..."},
    {"think": "...", "tool": "read", "args": {"path": "pkg/core.py"}, "observation": "1\t...\n2\t..."},
    {"think": "...", "tool": "edit", "args": {"path": "pkg/core.py", "old_string": "i <= n", "new_string": "i < n"}, "observation": "edited pkg/core.py"},
    {"think": "...", "tool": "bash", "args": {"command": "python -m pytest -x"}, "observation": "...1 passed..."},
    {"think": "...", "tool": "finish", "args": {"summary": "Off-by-one in loop bound; tests/test_core.py now passes."}, "observation": ""}
  ]
}
```

Return only a one-line confirmation after writing the file.
