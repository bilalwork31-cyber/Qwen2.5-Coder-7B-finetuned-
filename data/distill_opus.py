"""Targeted Claude distillation: generate -> critique -> improve -> filter.

WHY this exists (and what it is NOT):
  The open trajectory sets (SWE-smith, SWE-rebench, SWE-Hero) already give us
  grounded, real-repo agent rollouts. We do NOT re-create those. This loop spends
  teacher budget only on the gaps those sets miss:
    - trajectories in OUR exact 8-tool harness (src/schema.py) so behavior transfers
      cleanly to OpenCode,
    - explicit repo-EXPLORATION strategy (ls/glob/grep/read before editing),
    - dense, evidence-tied <think> reasoning,
    - TDD loops (write/RUN failing test -> fix -> RE-RUN) and clean multi-file edits.

  Because we have no execution sandbox here, the teacher AUTHORS a small,
  self-contained repo for each task and produces CONSISTENT tool observations for
  it (it knows the file contents it invented). This teaches format + reasoning +
  tool discipline; grounded correctness comes from the open sets. The two are
  complementary by design.

Cost control:
  - bulk GENERATE on claude-sonnet-4-6 ($3/$15), hard CRITIQUE/IMPROVE on
    claude-opus-4-8 ($5/$25).
  - prompt caching on the big shared instruction prefix (~0.1x on cache reads).
  - optional Batch API (--batch) for 50% off on the generate step.

Requires: pip install anthropic ; export ANTHROPIC_API_KEY=...

Run:
  python data/distill_opus.py --n 400                 # sync, fast to start
  python data/distill_opus.py --n 4000 --batch        # cheap, ~<1h via Batch API
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import orjson

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import schema as S  # noqa: E402
from config import Config  # noqa: E402

try:
    import anthropic
except ImportError:
    raise SystemExit("pip install anthropic ; export ANTHROPIC_API_KEY=...")

client = anthropic.Anthropic()

# --------------------------------------------------------------------------- #
# Task taxonomy — bias toward the capabilities that move agentic benchmarks.
# --------------------------------------------------------------------------- #
TASK_KINDS = [
    "bug_fix_with_failing_test",        # reproduce -> locate -> fix -> re-run (TDD)
    "multi_file_refactor",              # coordinated edits across 2-4 files
    "feature_add_with_tests",           # implement + add/adjust tests
    "debug_stack_trace",                # diagnose from a traceback, fix root cause
    "repo_exploration_then_change",     # navigate unfamiliar repo, then targeted edit
    "regression_from_bad_commit",       # bisect-style reasoning, revert/repair
]
LANGS = ["Python", "TypeScript", "Go", "Rust", "Java"]

# Shared instruction prefix is large + stable -> cache it.
GEN_SYSTEM = f"""You author HIGH-QUALITY synthetic agentic software-engineering trajectories for training a smaller coding agent.

The agent harness has exactly these tools (call one per step):
{orjson.dumps(S.TOOL_NAMES).decode()}
Tool semantics:
  read(path, offset?, limit?) | grep(pattern, path?, glob?) | glob(pattern) | ls(path?)
  edit(path, old_string, new_string)  -- old_string must match the CURRENT file verbatim & be unique
  write(path, content) | bash(command, timeout?) | finish(summary)

You will invent a SMALL self-contained repository (2-6 short files) that contains a realistic problem,
then produce a COMPLETE agent trajectory that solves it. Critical rules:
- Observations MUST be consistent with the repo you invented and with prior edits (a `read` after an
  `edit` shows the edited file; a `bash` test run shows output consistent with the current code).
- The trajectory MUST follow good practice: explore (ls/glob/grep/read) -> reproduce (bash test, sees
  FAILURE) -> minimal edit(s) -> re-run (bash test, sees PASS) -> finish.
- Every assistant step has a concrete <think> tying the action to evidence from previous observations.
- Make the bug subtle and realistic (off-by-one, wrong default, missing edge case, async race, type bug).
- 6-14 steps. End with a `finish` whose summary names the root cause and the verifying test."""

# JSON schema the teacher must emit (guarantees parseable trajectories).
GEN_FORMAT = {"type": "json_schema", "schema": S.TRAJECTORY_JSON_SCHEMA}

CRITIQUE_SYSTEM = """You are a strict reviewer of synthetic agentic coding trajectories used to train a coding agent.
Score the trajectory 1-5 on each axis and give a one-line reason. Be harsh; most samples should NOT score 5.
Axes:
  consistency  - are tool observations consistent with the invented repo and prior edits?
  tool_use     - is the explore->reproduce->edit->verify discipline followed? one tool/step? valid args?
  reasoning    - is each <think> concrete, evidence-tied, non-generic?
  correctness  - does the final fix plausibly resolve the stated problem and pass the verifying test?
  realism      - is the bug/task realistic and non-trivial?"""

CRITIQUE_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "consistency": {"type": "integer"},
            "tool_use": {"type": "integer"},
            "reasoning": {"type": "integer"},
            "correctness": {"type": "integer"},
            "realism": {"type": "integer"},
            "verdict": {"type": "string", "enum": ["keep", "improve", "reject"]},
            "reason": {"type": "string"},
        },
        "required": ["consistency", "tool_use", "reasoning", "correctness", "realism", "verdict", "reason"],
    },
}


def _gen_user(kind: str, lang: str, i: int) -> str:
    return (f"Author trajectory #{i}. kind={kind}. language={lang}. "
            f"Invent a fresh, distinct repository and a subtle realistic problem. "
            f"Vary file/function names from any common examples.")


def _cached_system(text: str) -> list[dict]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


# trajectory_to_messages now lives in src/schema.py (shared with the Claude-Code
# distiller). Use S.trajectory_to_messages.


# --------------------------------------------------------------------------- #
# Sync path
# --------------------------------------------------------------------------- #
def generate_one(cfg: Config, kind: str, lang: str, i: int) -> dict | None:
    try:
        r = client.messages.create(
            model=cfg.teacher_bulk,
            max_tokens=8000,
            system=_cached_system(GEN_SYSTEM),
            output_config={"format": GEN_FORMAT},
            messages=[{"role": "user", "content": _gen_user(kind, lang, i)}],
        )
        if r.stop_reason == "refusal":
            return None
        text = next((b.text for b in r.content if b.type == "text"), "")
        return orjson.loads(text)
    except Exception as e:
        print(f"  gen #{i} failed: {type(e).__name__}: {e}")
        return None


def critique_one(cfg: Config, traj: dict) -> dict | None:
    try:
        r = client.messages.create(
            model=cfg.teacher_strong,
            max_tokens=1200,
            thinking={"type": "adaptive"},
            system=_cached_system(CRITIQUE_SYSTEM),
            output_config={"format": CRITIQUE_FORMAT},
            messages=[{"role": "user", "content": "Trajectory:\n" + orjson.dumps(traj).decode()}],
        )
        text = next((b.text for b in r.content if b.type == "text"), "")
        return orjson.loads(text)
    except Exception as e:
        print(f"  critique failed: {type(e).__name__}: {e}")
        return None


def improve_one(cfg: Config, traj: dict, critique: dict) -> dict | None:
    try:
        r = client.messages.create(
            model=cfg.teacher_strong,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=_cached_system(GEN_SYSTEM),
            output_config={"format": GEN_FORMAT},
            messages=[{"role": "user",
                       "content": ("Improve this trajectory. Fix the reviewer's complaints; keep what is good.\n"
                                   f"Reviewer: {critique['reason']}\n\nTrajectory:\n" + orjson.dumps(traj).decode())}],
        )
        text = next((b.text for b in r.content if b.type == "text"), "")
        return orjson.loads(text)
    except Exception as e:
        print(f"  improve failed: {type(e).__name__}: {e}")
        return None


def score_total(c: dict) -> int:
    return c["consistency"] + c["tool_use"] + c["reasoning"] + c["correctness"] + c["realism"]


def run_sync(cfg: Config, n: int, keep_threshold: int = 20):
    out_path = os.path.join(cfg.data_dir, "raw", "distill_opus.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    kept = []
    for i in range(n):
        kind = TASK_KINDS[i % len(TASK_KINDS)]
        lang = LANGS[i % len(LANGS)]
        traj = generate_one(cfg, kind, lang, i)
        if not traj:
            continue
        crit = critique_one(cfg, traj)
        if not crit or crit["verdict"] == "reject":
            continue
        if crit["verdict"] == "improve":
            improved = improve_one(cfg, traj, crit)
            if improved:
                traj = improved
                crit = critique_one(cfg, traj) or crit
        if score_total(crit) < keep_threshold:
            continue
        msgs = S.trajectory_to_messages(traj)
        if not msgs:
            continue
        kept.append(S.to_training_example(
            msgs, {"src": "distill_opus", "kind": kind, "lang": lang, "score": score_total(crit)}))
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{n}] kept={len(kept)}")
        if len(kept) >= cfg.distill_target:
            break
    with open(out_path, "wb") as f:
        for r in kept:
            f.write(orjson.dumps(r)); f.write(b"\n")
    print(f"kept {len(kept)} -> {out_path}")


# --------------------------------------------------------------------------- #
# Batch path (50% cheaper). Generate in one batch, then critique/improve sync.
# --------------------------------------------------------------------------- #
def run_batch(cfg: Config, n: int, keep_threshold: int = 20):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    reqs = []
    for i in range(n):
        kind, lang = TASK_KINDS[i % len(TASK_KINDS)], LANGS[i % len(LANGS)]
        reqs.append(Request(
            custom_id=f"gen-{i}-{kind}-{lang}",
            params=MessageCreateParamsNonStreaming(
                model=cfg.teacher_bulk, max_tokens=8000,
                system=_cached_system(GEN_SYSTEM),
                output_config={"format": GEN_FORMAT},
                messages=[{"role": "user", "content": _gen_user(kind, lang, i)}],
            ),
        ))
    batch = client.messages.batches.create(requests=reqs)
    print(f"batch {batch.id} submitted ({n} gen requests). polling...")
    while True:
        b = client.messages.batches.retrieve(batch.id)
        if b.processing_status == "ended":
            break
        print(f"  status={b.processing_status} done={b.request_counts.succeeded}")
        time.sleep(30)

    out_path = os.path.join(cfg.data_dir, "raw", "distill_opus.jsonl")
    kept = []
    for res in client.messages.batches.results(batch.id):
        if res.result.type != "succeeded":
            continue
        msg = res.result.message
        if msg.stop_reason == "refusal":
            continue
        try:
            traj = orjson.loads(next(b.text for b in msg.content if b.type == "text"))
        except Exception:
            continue
        cid = res.custom_id
        kind = cid.split("-")[2] if len(cid.split("-")) > 2 else "unknown"
        crit = critique_one(cfg, traj)
        if not crit or crit["verdict"] == "reject":
            continue
        if crit["verdict"] == "improve":
            improved = improve_one(cfg, traj, crit)
            if improved:
                traj, crit = improved, (critique_one(cfg, improved) or crit)
        if score_total(crit) < keep_threshold:
            continue
        msgs = S.trajectory_to_messages(traj)
        if msgs:
            kept.append(S.to_training_example(msgs, {"src": "distill_opus", "kind": kind, "score": score_total(crit)}))
        if len(kept) >= cfg.distill_target:
            break
    with open(out_path, "wb") as f:
        for r in kept:
            f.write(orjson.dumps(r)); f.write(b"\n")
    print(f"kept {len(kept)} -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="number of seed tasks to generate")
    ap.add_argument("--batch", action="store_true", help="use Batch API (-50%) for generation")
    ap.add_argument("--threshold", type=int, default=20, help="min total score (5 axes x1-5) to keep")
    args = ap.parse_args()
    cfg = Config.from_env()
    if cfg.distill_target == 0:
        print("QCA_NO_DISTILL set; skipping."); return
    (run_batch if args.batch else run_sync)(cfg, args.n, args.threshold)


if __name__ == "__main__":
    main()
