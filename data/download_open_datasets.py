"""Download + filter + normalize open datasets into our canonical SFT records.

Each open dataset has its own schema. We normalize everything to:
    {"messages": [...], "tools": TOOLS, "meta": {...}}
matching src/schema.py. Trajectory sets are filtered to *resolved* rows only.

Run:  python data/download_open_datasets.py            # all buckets
      python data/download_open_datasets.py --only swe_smith opencodereasoning

Notes
-----
* Dataset schemas drift over time. Each loader is defensive: it tries the known
  column names, falls back to common alternatives, and skips rows it cannot map
  (counting skips) instead of crashing the whole run.
* We cap each bucket at its target (config) to keep the mix balanced and the
  total ~22k. Quality > quantity.
* Output: one shard per bucket under data_dir/raw/<bucket>.jsonl
"""
from __future__ import annotations

import argparse
import os
import sys

import orjson

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import schema as S  # noqa: E402
from config import Config  # noqa: E402

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("pip install datasets")


# --------------------------------------------------------------------------- #
# Bucket targets (rows kept after filtering). Sum ≈ 22k SFT target.
# --------------------------------------------------------------------------- #
BUCKETS = {
    "swe_smith":         ("SWE-bench/SWE-smith-trajectories",            5000),
    "swe_rebench":       ("nebius/SWE-rebench-openhands-trajectories",   6000),
    "swe_hero":          ("nvidia/SWE-Hero-openhands-trajectories",      3000),
    "swe_gym":           ("SWE-Gym/OpenHands-SFT-Trajectories",           491),
    "opencodereasoning": ("nvidia/OpenCodeReasoning",                    3000),
    "xlam":              ("Salesforce/xlam-function-calling-60k",        1500),
    "hermes_fc":         ("NousResearch/hermes-function-calling-v1",     1000),
    "editpackft":        ("nuprl/EditPackFT",                            1000),
    "code_feedback":     ("m-a-p/Code-Feedback",                         1000),
}


def _write(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        for r in records:
            f.write(orjson.dumps(r))
            f.write(b"\n")
    print(f"  wrote {len(records):>5} -> {path}")


def _norm_role(r: str) -> str:
    r = (r or "").lower()
    return {"human": "user", "gpt": "assistant", "model": "assistant",
            "function": "tool", "observation": "tool"}.get(r, r)


def _coerce_messages(raw_msgs: list[dict]) -> list[dict] | None:
    """Map a ShareGPT/OpenAI-ish message list into our message shape.

    Trajectory sets already carry system/user/assistant/tool turns with
    tool_calls; we keep those structurally and only normalize role names and
    ensure a system prompt is present.
    """
    out: list[dict] = []
    for m in raw_msgs:
        role = _norm_role(m.get("role") or m.get("from"))
        content = m.get("content") or m.get("value") or ""
        if isinstance(content, list):  # content blocks -> flatten text
            content = "\n".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in content
            )
        msg = {"role": role, "content": content}
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        if role == "tool":
            if m.get("tool_call_id"):
                msg["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                msg["name"] = m["name"]
        out.append(msg)
    if not out:
        return None
    if out[0]["role"] != "system":
        out.insert(0, {"role": "system", "content": S.SYSTEM_PROMPT})
    else:
        # Replace upstream system prompt with ours so the harness is consistent.
        out[0]["content"] = S.SYSTEM_PROMPT
    return out


def _first(d: dict, *keys):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


# --------------------------------------------------------------------------- #
# Per-bucket loaders. Return list of canonical records.
# --------------------------------------------------------------------------- #
def load_trajectory_bucket(repo: str, cap: int, bucket: str,
                           resolved_keys=("resolved", "is_resolved", "success")) -> list[dict]:
    """SWE-* trajectory sets: keep resolved rows, normalize messages."""
    ds = load_dataset(repo, split="train", streaming=True)
    out, skipped = [], 0
    for ex in ds:
        if len(out) >= cap:
            break
        # resolved filter (if the column exists)
        rk = next((k for k in resolved_keys if k in ex), None)
        if rk is not None and not bool(ex[rk]):
            continue
        raw = _first(ex, "messages", "conversations", "conversation", "trajectory")
        if not isinstance(raw, list):
            skipped += 1
            continue
        msgs = _coerce_messages(raw)
        if not msgs or not S.validate_messages(msgs):
            skipped += 1
            continue
        out.append(S.to_training_example(msgs, {"src": bucket, "repo": repo}))
    if skipped:
        print(f"  [{bucket}] skipped {skipped} unmappable rows")
    return out


def load_opencodereasoning(repo: str, cap: int, bucket: str) -> list[dict]:
    """Long-CoT coding: build user(problem) -> assistant(<think>reasoning</think> code)."""
    ds = load_dataset(repo, "split_0", split="train", streaming=True)
    out = []
    for ex in ds:
        if len(out) >= cap:
            break
        problem = _first(ex, "input", "question", "problem", "prompt")
        reasoning = _first(ex, "output", "reasoning", "cot")
        solution = _first(ex, "solution", "code", "answer") or ""
        if not problem or not reasoning:
            continue
        # reasoning column often already contains <think>..</think> + answer.
        if S.THINK_OPEN in str(reasoning):
            assistant = str(reasoning)
        else:
            assistant = S.assistant_text(think=str(reasoning), content=str(solution))
        msgs = [
            {"role": "system", "content": "You are an expert competitive programmer. Reason carefully, then give correct, efficient code."},
            {"role": "user", "content": str(problem)},
            {"role": "assistant", "content": assistant},
        ]
        out.append(S.to_training_example(msgs, {"src": bucket}))
    return out


def load_function_calling(repo: str, cap: int, bucket: str, config=None) -> list[dict]:
    """Tool/function-calling sets -> keep as tool-use conversations."""
    kwargs = {"split": "train", "streaming": True}
    if config:
        kwargs = {"name": config, **kwargs}
    try:
        ds = load_dataset(repo, **kwargs)
    except Exception:
        ds = load_dataset(repo, split="train", streaming=True)
    out = []
    for ex in ds:
        if len(out) >= cap:
            break
        raw = _first(ex, "messages", "conversations")
        if isinstance(raw, list):
            msgs = _coerce_messages(raw)
        else:  # xLAM single-turn: query + tools + answer
            query = _first(ex, "query")
            answer = _first(ex, "answers", "answer")
            if not query:
                continue
            msgs = [
                {"role": "system", "content": "You are a function-calling assistant. Select and call the correct tool(s) with valid JSON arguments."},
                {"role": "user", "content": str(query)},
                {"role": "assistant", "content": str(answer)},
            ]
        if msgs:
            out.append(S.to_training_example(msgs, {"src": bucket}))
    return out


def load_editpackft(repo: str, cap: int, bucket: str) -> list[dict]:
    """Instructional code editing -> user(instruction+old) -> assistant(new)."""
    ds = load_dataset(repo, split="train", streaming=True)
    out = []
    for ex in ds:
        if len(out) >= cap:
            break
        instr = _first(ex, "instruction", "message", "commit_message")
        old = _first(ex, "old_contents", "old_code", "input")
        new = _first(ex, "new_contents", "new_code", "output")
        if not (instr and new):
            continue
        user = f"{instr}\n\n```\n{old}\n```" if old else str(instr)
        msgs = [
            {"role": "system", "content": "You are a precise code-editing assistant. Apply the requested change and return the full updated file."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": f"```\n{new}\n```"},
        ]
        out.append(S.to_training_example(msgs, {"src": bucket}))
    return out


def load_code_feedback(repo: str, cap: int, bucket: str) -> list[dict]:
    """Multi-turn execution-feedback debugging conversations."""
    ds = load_dataset(repo, split="train", streaming=True)
    out = []
    for ex in ds:
        if len(out) >= cap:
            break
        raw = _first(ex, "messages", "conversations")
        if not isinstance(raw, list):
            continue
        msgs = _coerce_messages(raw)
        if msgs:
            msgs[0]["content"] = "You are a debugging assistant. Iterate using execution feedback until the code is correct."
            out.append(S.to_training_example(msgs, {"src": bucket}))
    return out


LOADERS = {
    "swe_smith":         lambda r, c, b, cfg: load_trajectory_bucket(r, c, b),
    "swe_rebench":       lambda r, c, b, cfg: load_trajectory_bucket(r, c, b),
    "swe_hero":          lambda r, c, b, cfg: load_trajectory_bucket(r, c, b),
    "swe_gym":           lambda r, c, b, cfg: load_trajectory_bucket(r, c, b),
    "opencodereasoning": lambda r, c, b, cfg: load_opencodereasoning(r, c, b),
    "xlam":              lambda r, c, b, cfg: load_function_calling(r, c, b),
    "hermes_fc":         lambda r, c, b, cfg: load_function_calling(r, c, b),
    "editpackft":        lambda r, c, b, cfg: load_editpackft(r, c, b),
    "code_feedback":     lambda r, c, b, cfg: load_code_feedback(r, c, b),
}


def probe(keys):
    """Cheap schema check: stream a couple raw rows per dataset, print the
    columns, and confirm the loader yields. Run this BEFORE the full pull so
    column drift is caught for ~free instead of mid-training."""
    print("=== schema probe (2 rows/dataset) ===\n")
    for k in keys:
        repo, _ = BUCKETS[k]
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            row = next(iter(ds))
            cols = list(row.keys())
            yielded = LOADERS[k](repo, 2, k, None)
            status = "OK" if yielded else "!! LOADER YIELDED 0 — needs column fix"
            print(f"[{k}] {repo}\n   columns: {cols}\n   loader: {status} ({len(yielded)} rows)\n")
        except Exception as e:
            print(f"[{k}] {repo}\n   !! {type(e).__name__}: {str(e)[:160]}\n"
                  f"   (gated? -> `huggingface-cli login` + accept terms on the dataset page)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="subset of bucket keys to fetch")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all caps (e.g. 0.25 for a smoke run)")
    ap.add_argument("--probe", action="store_true", help="schema-check only: print columns + loader yield, no writes")
    args = ap.parse_args()

    cfg = Config.from_env()
    raw_dir = os.path.join(cfg.data_dir, "raw")
    keys = args.only or list(BUCKETS)

    if args.probe:
        probe(keys)
        return

    for k in keys:
        repo, cap = BUCKETS[k]
        cap = max(1, int(cap * args.scale))
        print(f"[{k}] loading {repo} (cap {cap}) ...")
        try:
            records = LOADERS[k](repo, cap, k, cfg)
            _write(os.path.join(raw_dir, f"{k}.jsonl"), records)
        except Exception as e:  # one bad dataset shouldn't kill the run
            print(f"  !! {k} failed: {type(e).__name__}: {e}")

    print("\nDone. Next: python data/build_sft_dataset.py")


if __name__ == "__main__":
    main()
